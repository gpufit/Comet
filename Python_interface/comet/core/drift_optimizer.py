import warnings
from dataclasses import dataclass, field

import h5py
import matplotlib.pyplot as plt
import numpy as np
from numba import cuda
from scipy.ndimage import convolve
from scipy.optimize import minimize
from comet.core._dialogs import ask_save_filename
from comet.core.backends import best_backend
from comet.core.beads import thin_beads
from comet.core.cuda_wrapper import cuda_wrapper_chunked
from comet.core.cuda_wrapper.cuda_wrapper_qc import cuda_wrapper_chunked_qc
from comet.core.pair_indices import pair_indices_kdtree

from comet.core.pair_indices import estimate_pairs
# qc_utils only needs numpy/matplotlib, so it must not sit behind the torch guard:
# the cuda_qc backend needs it whether or not torch is installed.
from comet.core.qc_utils import flag_flawed_segments, plot_q_with_baseline

# torch is imported only when the torch backend runs: importing it takes seconds,
# costs memory a CPU or CUDA run never uses, and a broken install would otherwise
# break `import comet` itself.
from comet.core.segmenter import segmentation_wrapper
from comet.core.cpu_wrapper import cpu_wrapper_chunked
from comet.core.interpolation import interpolate_drift
import time

from comet.core.io_utils import save_dataset_as_ms_h5, save_drift_correction_details


#: Transient memory one torch chunk may use, and what one pair costs in it.
TORCH_CHUNK_BYTES = 1 << 30
TORCH_BYTES_PER_PAIR = 160


def _log(enabled, message):
    """Print progress only when the caller asked for it.

    COMET is used as a library as well as from the CLI, so per-iteration
    progress must stay opt-in rather than being written to stdout regardless.
    """
    if enabled:
        print(message)


def _report(progress, stage, **info):
    """Tell the caller's progress callback what the run is doing, if there is one.

    The callback is how an application shows progress and cancels a run: it is
    called synchronously from the thread running COMET, and whatever it raises
    propagates out of the run unchanged. Nothing is written to the caller's
    dataset before the ``apply`` stage, so a run stopped earlier leaves it
    exactly as it was.
    """
    if progress is not None:
        progress(stage, info)


@dataclass
class RunDetails:
    """What a COMET run did: returned by ``comet_run_kd(..., return_details=True)``.

    Attributes
    ----------
    segmentation : SegmentationResult
        The time windows: the window and validity of every localization, the
        centre frame of every window, and the segmentation parameters.
    knot_frames : ndarray of shape (S,)
        Centre frame of every window, where the drift was estimated.
    knot_drift_nm : ndarray of shape (S, 3)
        The estimated drift of every window, before interpolation. NaN where a
        quality-control backend flagged the window.
    sigma_initial_nm, sigma_target_nm : float
        The kernel widths the run started from and aimed for.
    sigma_accepted_nm : float or None
        Kernel width of the optimizer step whose estimate was returned. The
        optimizer keeps refining below the target while its updates shrink and
        returns the estimate of the step before the last, so this lies between
        about 1 nm and 1.5 times the target. None if no step was accepted.
    sigma_last_nm : float or None
        Kernel width of the last optimizer step that ran.
    n_runs, n_evaluations, n_failures : int
        L-BFGS-B runs, cost-function evaluations over all of them, and runs
        that did not converge.
    n_pairs : int
        Neighbour pairs the cost function was evaluated over.
    auto_downsampled : bool
        True if the pair search ran out of memory and the run lowered
        ``max_locs_per_segment`` until it fitted.
    max_locs_per_segment : int or None
        The cap per window that was finally used.
    backend : str
        The compute backend that ran.
    frame_range : tuple of int
        First and last supported fit frame within the requested interval; frames
        outside it take the drift at the nearer end.
    timings_s : dict
        Wall-clock seconds per stage.
    beads : BeadReport or None
        With ``remove_beads=True``, the beads found and the localizations
        removed from them (see :func:`comet.thin_beads`); None otherwise.
        `segmentation` and `n_pairs` then describe the localizations the drift
        was estimated from, without the removed ones.
    """

    segmentation: object = None
    knot_frames: object = None
    knot_drift_nm: object = None
    sigma_initial_nm: object = None
    sigma_target_nm: object = None
    sigma_accepted_nm: object = None
    sigma_last_nm: object = None
    n_runs: int = 0
    n_evaluations: int = 0
    n_failures: int = 0
    n_pairs: int = 0
    auto_downsampled: bool = False
    max_locs_per_segment: object = None
    backend: object = None
    frame_range: object = None
    timings_s: dict = field(default_factory=dict)
    beads: object = None


def comet_run_kd(dataset, segmentation_mode, segmentation_var, max_locs_per_segment=None,
                 initial_sigma_nm=None, gt_drift=None, display=False, return_corrected_locs=False,
                 max_drift_nm=300, target_sigma_nm=1, boxcar_width=1, drift_max_bound_factor=2,
                 save_corrected_locs=False, save_filepath=None, save_intermediate_results=False,
                 save_correction_details=False, pixelsize_nm=160.0, pixelsize_z_nm=None,
                 interpolation_method='cubic', mode=None, min_max_frames=None,
                 pair_indices_safety_check=False, interactive=False,
                 progress=None, return_details=False, random_state=None, remove_beads=False):
    """
        Run COMET drift correction end-to-end.

        Pipeline: temporal segmentation -> KD-tree neighbor pairs -> cost optimization (L-BFGS-B)
        -> optional temporal smoothing -> spline interpolation to per-frame drift -> (optional) subtract drift.

        Parameters
        ----------
        dataset : ndarray of shape (N, 4)
            Localization array with columns [x_nm, y_nm, z_nm, frame]. Units in nm; frame is int.
            For 2D CSVs, insert a zero z column to get (N, 4).
        segmentation_mode : {0, 1, 2, -1}
            Temporal segmentation mode:
            0 = number of windows (choose S directly),
            1 = localizations per window (accumulate frames until >= X locs),
            2 = fixed frame window size (default),
            -1 = pre-segmented: the last column of `dataset` already holds a
            window id per localization (non-negative integers) instead of a
            frame. One drift vector is estimated per window id, and the
            returned drift and the correction are indexed by window id.
        segmentation_var : int
            Mode-dependent value (S, locs per window, or frames per window).
            Ignored for mode -1.
        initial_sigma_nm : float, default=100
            Initial Gaussian length scale for the overlap kernel (coarse scale).
        target_sigma_nm : float, default=1
            Target (final) Gaussian length scale for fine refinement.
        max_drift_nm : float or None, default=None
            Pair radius in nm used for neighbor search. If None, uses 3 * initial_sigma_nm.
        drift_max_bound_factor : float, default=1.0
            Multiplicative factor for L-BFGS-B box bounds around +-max_drift.
        boxcar_width : int, default=1
            Temporal smoothing width (segments) applied to the estimated drift between optimizer steps.
        interpolation_method : {"cubic", "catmull-rom"}, default="cubic"
            Spline used to convert per-segment drift to per-frame drift.
        max_locs_per_segment : int or None, default=None
            Optional downsampling cap per segment (to control memory/time).
        mode : str or None, default=None, options={"cuda", "cuda_qc", "torch", "torch_qc", "cpu"}
            Compute backend. When None, the fastest backend available on this
            machine is selected: numba-cuda if an NVIDIA GPU is present, then
            PyTorch if it has a GPU (CUDA or Apple MPS), otherwise the NumPy
            backend. See :func:`comet.core.backends.best_backend`.
        return_corrected_locs : bool, default=False
            If True, also return drift-corrected localizations.
        pixelsize_nm : float, default=160.0
            Camera pixel size in nm, recorded in the molecule-set file when
            save_corrected_locs=True. Molecule sets store positions in pixel
            units, so this must match the acquisition for the saved coordinates
            to be meaningful outside COMET.
        pixelsize_z_nm : float or None, default=None
            Axial pixel size in nm for the saved molecule set. Defaults to
            pixelsize_nm.
        min_max_frames : (int, int) or None, default=None
            First and last frame of the acquisition; None takes them from
            `dataset`. The returned drift has a row for every frame from 0 to the
            last. Outside the fitted frame range, rows take the nearest supported
            endpoint value, including when bead removal or sampling omits an endpoint.
        progress : callable or None, default=None
            Called as ``progress(stage, info)`` while the run proceeds, for an
            application to show progress and to cancel: whatever it raises
            propagates out of this function, and `dataset` is not modified
            before the ``"apply"`` stage, so a run stopped earlier leaves it
            untouched. ``info`` is a dict. The stages, in order:

            ``"beads"``
                n_beads, n_locs_removed, n_bead_locs -- only with
                ``remove_beads=True``.
            ``"segmentation"``
                n_segments, n_locs_valid, median_locs_per_segment.
            ``"pairs_start"``
                n_locs_valid, radius_nm.
            ``"pairs_done"``
                n_pairs, auto_downsampled, max_locs_per_segment. If the pair
                search runs out of memory the run lowers the cap per window and
                starts again from ``"segmentation"``.
            ``"run_start"``
                run, sigma_nm, n_failures -- one L-BFGS-B run per kernel width.
            ``"evaluation"``
                run, sigma_nm, n_evaluations, cost -- after every evaluation of
                the cost function, which is where a long run spends its time.
            ``"run_end"``
                run, sigma_nm, success, nit, nfev, accepted.
            ``"interpolation"``
                n_valid_segments.
            ``"apply"``
                n_locs.
            ``"done"``
                details, the :class:`RunDetails` of the run.
        return_details : bool, default=False
            If True, also return a :class:`RunDetails` as the last element.
        random_state : int, numpy Generator or None, default=None
            Seeds the random choice of localizations when `max_locs_per_segment`
            caps a window, so that a capped run is reproducible. None keeps
            using NumPy's global random state, as before.
        remove_beads : bool, default=False
            Thin out fiducial beads before the drift is estimated, so that they
            cannot blow up the number of pairs. Bins of a histogram at
            `max_drift_nm` that hold more than 4x the localizations of the
            busiest ordinary bins are taken to be beads, and each bead keeps
            that many localizations, chosen evenly in time: a bead that moves
            with the sample still helps the estimate, and one that moves on its
            own cannot steer it. Turn it on for data with beads; on bead-free
            data it removes nothing or next to nothing. Every localization,
            beads included, is still corrected and returned.
            ``details.beads`` reports what was found; see
            :func:`comet.thin_beads`.

        Returns
        -------
        drift_interp_with_frames : ndarray of shape (F, 4)
            Per-frame drift with columns [dx_nm, dy_nm, dz_nm, frame].
        corrected_locs : ndarray of shape (N, 4), optional
            Only if return_corrected_locs=True. Columns are [x_nm, y_nm, z_nm, frame],
            matching the input layout. This is the same array object as `dataset`,
            which is corrected in place.
        details : RunDetails, optional
            Only if return_details=True.
        """

    if mode is None:
        mode = best_backend()
        _log(display, f"Using '{mode}' backend.")

    details = RunDetails(backend=mode, sigma_target_nm=target_sigma_nm)

    loc_frames = dataset[:, -1]
    if min_max_frames is None:
        min_max_frames = (int(loc_frames.min()), int(loc_frames.max()))

    # Beads: thin them out of the localizations the drift is estimated from.
    # The correction below still applies to every localization in `dataset`.
    estimation_set = dataset
    if remove_beads:
        t0 = time.time()
        keep, details.beads = thin_beads(dataset, max_drift_nm)
        details.timings_s["beads"] = time.time() - t0
        beads = details.beads
        _log(display, f"Bead removal: {beads.n_beads} bead(s), {beads.n_locs_removed:,} of their "
                      f"{beads.n_bead_locs:,} localizations removed.")
        _report(progress, "beads", n_beads=beads.n_beads, n_locs_removed=beads.n_locs_removed,
                n_bead_locs=beads.n_bead_locs)
        if beads.n_locs_removed:
            estimation_set = dataset[keep]

    # Segment the dataset based on frame numbers into time windows

    result, sorted_dataset, idx_i, idx_j, pair_info = segmentation_and_pair_indices_wrapper(
        estimation_set, segmentation_var, segmentation_mode, max_drift_nm, max_locs_per_segment,
        pair_indices_safety_check=pair_indices_safety_check, interactive=interactive, verbose=display,
        progress=progress, random_state=random_state, return_info=True)
    details.segmentation = result
    details.n_pairs = int(len(idx_i))
    details.auto_downsampled = pair_info["auto_downsampled"]
    details.max_locs_per_segment = pair_info["max_locs_per_segment"]
    details.timings_s.update(pair_info["timings_s"])

    # Set default initial sigma if not provided
    if initial_sigma_nm is None:
        initial_sigma_nm = max_drift_nm // 3
    details.sigma_initial_nm = initial_sigma_nm

    # Run drift optimization
    t0 = time.time()
    drift_est, run_info = _optimize_drift(
        result.n_segments, sorted_dataset,
        idx_i, idx_j,
        sigma_nm=initial_sigma_nm,
        target_sigma_nm=target_sigma_nm,
        drift_max_nm=max_drift_nm,
        drift_max_bound_factor=drift_max_bound_factor,
        display_steps=display,
        boxcar_width=boxcar_width,
        segmentation_result=result,
        save_intermdiate_results=save_intermediate_results,
        mode=mode,
        progress=progress,
    )
    elapsed = time.time() - t0
    details.timings_s["optimization"] = elapsed
    for key in ("n_runs", "n_evaluations", "n_failures", "sigma_accepted_nm", "sigma_last_nm"):
        setattr(details, key, run_info[key])

    # Reshape and interpolate drift across all frames
    drift_est = drift_est.reshape((result.n_segments, 3))
    details.knot_frames = np.array(result.center_frames, dtype=float)
    details.knot_drift_nm = drift_est.copy()
    vld_tp = np.where(~np.isnan(drift_est[:, 0]))

    # Interpolation needs at least two knots. Hitting this usually means the
    # segmentation parameter is too coarse for the dataset (e.g. more frames per
    # window than the movie has frames), which otherwise surfaces as an opaque
    # error from deep inside SciPy.
    n_valid_segments = len(vld_tp[0])
    if n_valid_segments < 2:
        raise ValueError(
            f"Segmentation produced {n_valid_segments} usable time window(s), but drift "
            f"interpolation needs at least 2. The segmentation parameter is likely too "
            f"coarse for this dataset: segmentation_mode={segmentation_mode} with "
            f"segmentation_var={segmentation_var} over "
            f"{int(min_max_frames[1]) - int(min_max_frames[0]) + 1} frames. "
            f"Reduce segmentation_var to create more windows."
        )

    _report(progress, "interpolation", n_valid_segments=n_valid_segments)
    t0 = time.time()
    frame_interp = np.arange(0, min_max_frames[1] + 1, dtype=int)
    # Frames before the first and after the last localization are not
    # extrapolated: a cubic spline grows without bound there, and nothing is
    # measured to say what the drift was. They take the drift at the nearer end.
    fit_frames = estimation_set[result.loc_valid, -1]
    fit_range = (max(min_max_frames[0], int(fit_frames.min())),
                 min(min_max_frames[1], int(fit_frames.max())))
    drift_interp = interpolate_drift(result.center_frames[vld_tp], drift_est[vld_tp], frame_interp,
                                     method=interpolation_method, clamp_range=fit_range)
    details.frame_range = fit_range
    drift_interp_with_frames = np.hstack((drift_interp, frame_interp[:, np.newaxis]))
    details.timings_s["interpolation"] = time.time() - t0

    # Apply drift correction to original localizations
    _report(progress, "apply", n_locs=int(len(dataset)))
    for i in range(3):
        dataset[:, i] = dataset[:, i] - drift_interp[dataset[:, -1].astype(int), i]

    # Optionally show estimated drift curve
    if display:
        print(f"Drift estimation completed in {elapsed:.2f} seconds.")
        plt.figure()
        plt.plot(frame_interp, drift_interp)
        plt.title("Estimated Drift")
        plt.xlabel("Frames")
        plt.ylabel("Drift (nm)")
        plt.legend(['X', 'Y', 'Z'])
        plt.show()


    # Optional GT comparison plot
    if display and gt_drift is not None:
        fig, ax = plt.subplots(3, 1)
        ax[0].plot(gt_drift[:, 3], gt_drift[:, 0], label='GT Drift X')
        ax[1].plot(gt_drift[:, 3], gt_drift[:, 1], label='GT Drift Y')
        ax[2].plot(gt_drift[:, 3], gt_drift[:, 2], label='GT Drift Z')
        ax[0].plot(frame_interp, drift_interp[:, 0], label='Estimated Drift X', linestyle='--')
        ax[1].plot(frame_interp, drift_interp[:, 1], label='Estimated Drift Y', linestyle='--')
        ax[2].plot(frame_interp, drift_interp[:, 2], label='Estimated Drift Z', linestyle='--')
        ax[1].set_title("Ground Truth vs Estimated Drift")
        ax[1].set_xlabel("Frames")
        ax[0].set_ylabel("Drift (nm)")
        plt.legend()
        plt.show()

    # Optional: Save corrected localizations
    if save_corrected_locs:
        if save_filepath is None:
            save_filepath = ask_save_filename(title="Save drift corrected localizations as molecule set",
                                              defaultextension='h5')
        # `dataset` is the full input with the drift subtracted just above, and its
        # last column is the frame number. `sorted_dataset` must not be used here:
        # it is the segmented, possibly downsampled copy taken *before* correction,
        # and its last column holds segment ids rather than frames.
        save_dataset_as_ms_h5(dataset[:, :3], dataset[:, -1], pixelsize_nm,
                              pixelsize_z_nm=pixelsize_z_nm, filename=save_filepath)

    if save_correction_details:
        if save_filepath is None:
            save_filepath = ask_save_filename(title="Save drift correction details in h5 file",
                                              defaultextension='h5')
        else:
            save_filepath = save_filepath.replace(".h5", "_details.h5")

        save_drift_correction_details(save_filepath, drift_est, drift_interp, frame_interp,
                                      result, elapsed, initial_sigma_nm, target_sigma_nm, gt_drift=gt_drift)

    _report(progress, "done", details=details)

    # Return drift, then the corrected locs and the run details when asked for
    returned = (drift_interp_with_frames,)
    if return_corrected_locs:
        returned += (dataset,)
    if return_details:
        returned += (details,)
    return returned[0] if len(returned) == 1 else returned


def optimize_3d_chunked_better_moving_avg_kd(n_segments, locs_nm, idx_i, idx_j, sigma_nm=30, drift_max_nm=300,
                                             target_sigma_nm=30, display_steps=False,
                                             save_intermdiate_results=False,
                                             boxcar_width=3, drift_max_bound_factor=2,
                                             segmentation_result=None,
                                             mode=None, return_calc_time=False, progress=None):
    """
    Estimate per-segment drift (mu) by minimizing the negative Gaussian-overlap cost
    with an L-BFGS-B optimizer and a coarse-to-fine schedule on sigma.

    The routine operates on temporally segmented localizations and reuses a static
    neighbor graph (pairs within drift_max_nm). Between optimizer steps, a moving
    average (boxcar) can be applied to mu as temporal regularization. Sigma is
    reduced iteratively from `sigma_nm` toward `target_sigma_nm` for robust
    convergence.

    Parameters
    ----------
    n_segments : int
        Number of temporal segments S (0..S-1). One 3D drift vector is estimated per segment.
    locs_nm : ndarray of shape (M, 3)
        Kept localizations in nanometers, columns [x, y, z]; typically already masked/downsampled.
    sigma_nm : float, default=30
        Initial Gaussian width (coarse scale) for the overlap kernel.
    drift_max_nm : float, default=300
        Maximum expected drift (nm). Also used as the radius for neighbor pairs and
        as the L-BFGS-B bound scale (see `drift_max_bound_factor`).
    target_sigma_nm : float, default=30
        Target / final Gaussian width (fine scale). The optimizer reduces sigma toward
        this value over iterations.
    display_steps : bool, default=False
        If True, print or log intermediate progress per iteration/scale.
    save_intermdiate_results : bool, default=False
        If True, save intermediate states (e.g., mu after iterations/scales) for inspection.
        (Name kept as in code.)
    boxcar_width : int, default=3
        Temporal smoothing width (in segments) for a moving average applied to mu between steps.
        Use 0 or 1 to disable smoothing.
    drift_max_bound_factor : float, default=2
        Multiplier for L-BFGS-B bounds around +- drift_max_nm to keep updates physically reasonable.
    segmentation_result : object or None, default=None
        Segmentation info and metadata. Expected to provide, at minimum:
        - segment IDs per localization
        - center frames per segment
        - any additional structures required by backend (e.g., pair indices)
        If None, pairs/ids may be built internally depending on implementation.
    mode : str, default=cuda
        If True, use the CPU backend; otherwise try GPU (CUDA) and fall back to CPU if unavailable.
    return_calc_time : bool, default=False
        If True, also return the total computation time in seconds and the
        number of L-BFGS-B runs.
    progress : callable or None, default=None
        Called as ``progress(stage, info)`` with the ``"run_start"``,
        ``"evaluation"`` and ``"run_end"`` stages described in
        :func:`comet_run_kd`; whatever it raises propagates.

    Returns
    -------
    mu : ndarray of shape (S, 3)
        Estimated per-segment drift (dx, dy, dz) in nanometers.
    calc_time_s : float, optional
        Only when `return_calc_time=True`. Wall-clock time for the optimization.
    n_runs : int, optional
        Only when `return_calc_time=True`. Number of L-BFGS-B runs.
        """
    drift_est, info = _optimize_drift(
        n_segments, locs_nm, idx_i, idx_j, sigma_nm=sigma_nm, drift_max_nm=drift_max_nm,
        target_sigma_nm=target_sigma_nm, display_steps=display_steps,
        save_intermdiate_results=save_intermdiate_results, boxcar_width=boxcar_width,
        drift_max_bound_factor=drift_max_bound_factor, segmentation_result=segmentation_result,
        mode=mode, progress=progress)
    if return_calc_time:
        return drift_est, info["elapsed_s"], info["n_runs"]
    return drift_est


def _optimize_drift(n_segments, locs_nm, idx_i, idx_j, sigma_nm=30, drift_max_nm=300,
                    target_sigma_nm=30, display_steps=False, save_intermdiate_results=False,
                    boxcar_width=3, drift_max_bound_factor=2, segmentation_result=None,
                    mode=None, progress=None):
    """The optimizer behind :func:`optimize_3d_chunked_better_moving_avg_kd`.

    Returns the estimate and a dict describing the run: ``n_runs``,
    ``n_evaluations``, ``n_failures``, ``sigma_accepted_nm`` (the kernel width
    of the step whose estimate is returned), ``sigma_last_nm`` and
    ``elapsed_s``.
    """
    if segmentation_result is None:
        segmentation_result = {}
    if mode is None:
        mode = best_backend()
    intermediate_results_filehandle = None
    sigma_factor = 1.0

    # Extract coordinate + time arrays, convert to device if CUDA
    coords = locs_nm[:, :3].astype(np.float32)
    times = locs_nm[:, 3].astype(np.int32)

    chunk_size = int(1E8)  # 1E7

    quality_control = mode == "torch_qc" or mode == "cuda_qc"

    if mode == "cuda" or mode == "cuda_qc":
        d_coords = cuda.to_device(coords)
        d_times = cuda.to_device(times)
        if len(idx_i) * 4 > 2e9:
            # Use mapped memory if index arrays are large
            _log(display_steps, "Large index arrays - using mapped memory.")
            d_idx_i = cuda.mapped_array_like(idx_i.astype(np.int32), wc=True)
            d_idx_j = cuda.mapped_array_like(idx_j.astype(np.int32), wc=True)
            d_idx_i[:] = idx_i
            d_idx_j[:] = idx_j
        else:
            d_idx_i = cuda.to_device(np.ascontiguousarray(idx_i, dtype=np.int32))
            d_idx_j = cuda.to_device(np.ascontiguousarray(idx_j, dtype=np.int32))
        # Preallocate device arrays. The kernel only ever writes d_val, so it is
        # neither initialised nor larger than one chunk of the pairs there are:
        # it used to be 800 MB of zeros built on the host and copied over.
        d_sigma = np.float64(sigma_nm)
        d_val = cuda.device_array(max(1, min(chunk_size, len(idx_i))), dtype=np.float64)
        d_deri = cuda.to_device(np.zeros((n_segments, 3), dtype=np.float64))
        wrapper = cuda_wrapper_chunked
        if quality_control:
            qc_wrapper = cuda_wrapper_chunked_qc
    elif mode == "torch" or mode == "torch_qc":
        try:
            import torch
            from comet.core.pytorch_wrapper.pytorch_util import device_available
            from comet.core.pytorch_wrapper.pytorch_wrapper import torch_wrapper_chunked
            from comet.core.pytorch_wrapper.pytorch_wrapper_qc import torch_wrapper_chunked_qc
            device = device_available()
        except ImportError:
            raise ImportError("Torch is not installed or no suitable device found for torch mode.")
        d_coords = torch.as_tensor(coords, dtype=torch.float32, device=device)
        d_times = torch.as_tensor(times, dtype=torch.int64, device=device)
        # Pair indices stay int32 on the device (8 B per pair rather than 16);
        # each chunk is widened to the int64 torch indexes with as it is used.
        d_idx_i = torch.as_tensor(np.ascontiguousarray(idx_i, dtype=np.int32), device=device)
        d_idx_j = torch.as_tensor(np.ascontiguousarray(idx_j, dtype=np.int32), device=device)
        d_sigma = torch.as_tensor(sigma_nm, dtype=torch.float32, device=device)
        # Eager torch materialises about a dozen (P, 3) float32 temporaries per
        # chunk, ~150 B per pair: chunks are sized so that stays within budget.
        chunk_size = max(1, min(chunk_size, TORCH_CHUNK_BYTES // TORCH_BYTES_PER_PAIR))
        d_val = device  # not used for torch implementation, for now abused to pass device
        d_deri = None  # not needed for torch implementation
        wrapper = torch_wrapper_chunked
        if quality_control:
            qc_wrapper = torch_wrapper_chunked_qc
    else:
        # Fallback: CPU arrays, converted once to what the kernel takes rather
        # than on every evaluation
        _log(display_steps, "Using CPU backend (no GPU acceleration).")
        d_coords = coords.astype(np.float64)
        d_times = times
        d_sigma = sigma_nm
        d_idx_i, d_idx_j = idx_i, idx_j
        # The compiled CPU kernel allocates its own accumulator and needs no
        # per-pair scratch; a (n_pairs,) float64 buffer would be 800 MB at 100 M
        # pairs, for nothing.
        d_val = None
        d_deri = None
        wrapper = cpu_wrapper_chunked
        if quality_control:
            qc_wrapper = None
            raise RuntimeError("Quality control mode not implemented for CPU backend.")

    # Initial drift estimate + bounds
    drift_est = np.zeros(n_segments * 3)
    bounds = [(-drift_max_nm * drift_max_bound_factor, drift_max_nm * drift_max_bound_factor)] * (3 * n_segments)

    drift_est_gradient = np.inf
    fails = 0
    done = False
    itr_counter = 0
    n_evaluations = 0
    sigma_accepted = None
    sigma_last = None
    start_time = time.time()

    def objective(x, *args):
        # The optimizer's view of the cost function, counted and reported: an
        # evaluation is the unit a long run is made of, so it is where a caller
        # can see progress and where a cancel takes effect.
        nonlocal n_evaluations
        value, gradient = wrapper(x, *args)
        n_evaluations += 1
        _report(progress, "evaluation", run=itr_counter + 1,
                sigma_nm=float(sigma_nm * sigma_factor),
                n_evaluations=n_evaluations, cost=float(value))
        return value, gradient

    while not done:
        # Apply boxcar smoothing to current estimate
        tmp = drift_est.reshape((-1, 3))
        for i in range(3):
            tmp[:, i] = convolve(tmp[:, i], np.ones(boxcar_width) / boxcar_width)
        drift_est = tmp.flatten()

        # Run L-BFGS-B optimization step
        sigma_last = float(sigma_nm * sigma_factor)
        _report(progress, "run_start", run=itr_counter + 1, sigma_nm=sigma_last, n_failures=fails)
        result = minimize(objective, drift_est, method='L-BFGS-B',
                          args=(
                              d_coords, d_times, d_idx_i, d_idx_j, d_sigma, sigma_factor, d_val, d_deri, chunk_size),
                          jac=True, bounds=bounds,
                          # 'disp' was dropped from the L-BFGS-B options in newer SciPy and now
                          # raises OptimizeWarning; progress is reported through _log instead.
                          options={'gtol': 1E-5, 'ftol': 1E3 * np.finfo(float).eps,
                                   'maxls': 40})
        itr_counter += 1
        _log(display_steps, f"Iteration {itr_counter}: status = {result.status}, success = {result.success}")
        _log(display_steps, f"  current sigma: {np.round(sigma_nm * sigma_factor, 2)} nm")

        # Optionally save intermediate result to HDF5
        if save_intermdiate_results:
            intermediate_results_filehandle = save_intermediate_results_wrapper(drift_est_nm=drift_est.reshape(-1, 3),
                                                                                locs_nm=locs_nm,
                                                                                sigma_nm=sigma_nm,
                                                                                sigma_factor=sigma_factor,
                                                                                itr_counter=itr_counter, fails=fails,
                                                                                segmentation_result=segmentation_result,
                                                                                filehandle=intermediate_results_filehandle)
        # Update if successful
        accepted = False
        give_up = False
        if result.success:
            delta = np.median((result.x - drift_est) ** 2)
            _log(display_steps, f"  drift estimate gradient: {delta}")
            _log(display_steps, f"  previous gradient: {drift_est_gradient}")
            # Check convergence
            if (delta > drift_est_gradient or sigma_nm * sigma_factor <= 1.0) and sigma_nm * sigma_factor <= target_sigma_nm:
                done = True
                calc_time = time.time() - start_time
                _log(display_steps, f"Optimization completed in {calc_time:.2f} s")
            else:
                sigma_accepted = float(sigma_nm * sigma_factor)
                sigma_factor /= 1.5
                drift_est_gradient = delta
                drift_est = result.x
                accepted = True
        else:
            fails += 1
            if fails > 2:
                sigma_factor *= 2
                _log(display_steps, "Restarting with larger sigma_factor")
            give_up = fails > 5
        _report(progress, "run_end", run=itr_counter, sigma_nm=sigma_last,
                success=bool(result.success), nit=int(result.nit), nfev=int(result.nfev),
                accepted=accepted)
        if give_up:
            raise RuntimeError("L-BFGS-B Optimization failed after multiple retries")

    if quality_control:
        # Experimental feature: Still under review!
        # Compute and plot quality metrics after each successful optimization step
        loss, grad, qc = qc_wrapper(
            drift_est,
            d_coords, d_times,
            d_idx_i, d_idx_j,
            d_sigma, sigma_factor,
            d_val, d_deri,
            chunk_size
        )
        idx_flawed = flag_flawed_segments(qc["Q_obs"], qc["Q_null"])
        if display_steps:
            plot_q_with_baseline(qc["Q_obs"], qc["Q_null"],
                                 pairs=qc["window_pairs"],
                                 window=qc["window"],
                                 title=f"Normalized overlap per pair ({mode})")
            if len(idx_flawed) > 0:
                plt.figure()
                plt.plot(drift_est.reshape((-1, 3)))
                plt.vlines(idx_flawed, np.min(drift_est), np.max(drift_est), color='r',
                           label='pot. flawed indices', alpha=0.4)
                plt.legend()
            plt.show()
        drift_est = drift_est.reshape((-1, 3))
        drift_est[idx_flawed] = np.nan
        drift_est = drift_est.flatten()
        ###################
    return drift_est, {
        "n_runs": itr_counter,
        "n_evaluations": n_evaluations,
        "n_failures": fails,
        "sigma_accepted_nm": sigma_accepted,
        "sigma_last_nm": sigma_last,
        "elapsed_s": time.time() - start_time,
    }


def segmentation_and_pair_indices_wrapper(dataset, segmentation_var, segmentation_mode, max_drift_nm,
                                          max_locs_per_segment, pair_indices_safety_check=False, hard_limit_pairs=None,
                                          interactive=False, verbose=False, progress=None, random_state=None,
                                          return_info=False):
    """Segment the dataset in time and find the neighbour pairs COMET optimises over.

    Returns ``(segmentation, sorted_dataset, idx_i, idx_j)``, and with
    ``return_info=True`` a fifth element: a dict with ``auto_downsampled``,
    ``max_locs_per_segment`` and ``timings_s``. `progress` receives the
    ``"segmentation"``, ``"pairs_start"`` and ``"pairs_done"`` stages described
    in :func:`comet_run_kd`; `random_state` seeds the per-window downsampling.
    """
    timings = {"segmentation": 0.0, "pairs": 0.0}

    def segment():
        t0 = time.time()
        segmented = segmentation_wrapper(dataset[:, -1], segmentation_var, segmentation_mode,
                                         max_locs_per_segment, return_param_dict=True,
                                         random_state=random_state)
        timings["segmentation"] += time.time() - t0
        locs_per_segment = segmented.out_dict["locs_per_segment"]
        _report(progress, "segmentation", n_segments=int(segmented.n_segments),
                n_locs_valid=int(segmented.loc_valid.sum()),
                median_locs_per_segment=float(np.median(locs_per_segment)) if len(locs_per_segment) else 0.0)
        return segmented

    def find_pairs(coordinates):
        _report(progress, "pairs_start", n_locs_valid=int(len(coordinates)), radius_nm=float(max_drift_nm))
        t0 = time.time()
        found = pair_indices_kdtree(coordinates, max_drift_nm)
        timings["pairs"] += time.time() - t0
        return found

    auto_downsampled = False
    if segmentation_mode == -1:
        # Pre-segmented: the last column holds window ids. One window per id is
        # exactly frame windows one "frame" wide, which also serves the
        # downsampling retry below. (Until 1.2 this branch set the mode and
        # never segmented, so mode -1 failed before doing anything.)
        segmentation_mode = 2
        segmentation_var = 1
    result = segment()
    if pair_indices_safety_check:
        n_pairs_est = estimate_pairs(dataset[result.loc_valid, :3], max_drift_nm)
        _log(verbose, f"Estimated number of pairs within {max_drift_nm} nm: {n_pairs_est:,}")
        if hard_limit_pairs is not None and n_pairs_est > hard_limit_pairs:
            raise RuntimeError(f"Estimated number of pairs {n_pairs_est} exceeds hard limit of {hard_limit_pairs}. "
                               f"Aborting to avoid crash.")
        if n_pairs_est > 5e8:
            warnings.warn(
                f"Estimated number of pairs is very large ({n_pairs_est:,}). "
                f"Automatic down-sampling is usually required above 500 million; "
                f"billions of pairs can exhaust memory. Consider setting "
                f"max_locs_per_segment, or hard_limit_pairs to abort instead.",
                RuntimeWarning, stacklevel=2)
            if interactive:
                ans = input("Continue anyway? (y/n): ")
                if ans.lower() != 'y':
                    raise RuntimeError("Aborted by user due to large estimated number of pairs.")
    idx_i, idx_j, successful = find_pairs(dataset[result.loc_valid, :3])
    if not successful:
        if max_locs_per_segment is None:
            max_locs_per_segment = int(result.out_dict['locs_per_segment'].max())
    while not successful:
        auto_downsampled = True
        max_locs_per_segment = int(max_locs_per_segment * 0.9)
        _log(verbose, "Segmentation and Pairing attempt failed, automatic down-sampling active...")
        _log(verbose, f"Retrying segmentation with max_locs_per_segment={max_locs_per_segment}...")
        result = segment()
        sorted_dataset = dataset.copy()
        sorted_dataset[:, -1] = result.loc_segments
        sorted_dataset = sorted_dataset[result.loc_valid]
        idx_i, idx_j, successful = find_pairs(sorted_dataset[:, :3])
    _log(verbose, f"Segmentation and Pairing successful resulting in {result.n_segments:,} time windows with on "
                  f"average {int(np.median(result.out_dict['locs_per_segment']))} locs per time window. "
                  f"{len(idx_i):,} pairs were found.")
    _report(progress, "pairs_done", n_pairs=int(len(idx_i)), auto_downsampled=auto_downsampled,
            max_locs_per_segment=max_locs_per_segment)
    # Masking copies already; copying the whole dataset first doubled the peak.
    sorted_dataset = dataset[result.loc_valid]
    sorted_dataset[:, -1] = result.loc_segments[result.loc_valid]
    if return_info:
        info = {"auto_downsampled": auto_downsampled, "max_locs_per_segment": max_locs_per_segment,
                "timings_s": timings}
        return result, sorted_dataset, idx_i, idx_j, info
    return result, sorted_dataset, idx_i, idx_j


def save_intermediate_results_wrapper(drift_est_nm, locs_nm, sigma_nm, sigma_factor, itr_counter, fails,
                                      segmentation_result, filehandle=None):
    if filehandle is None:
        filename = ask_save_filename(title="Save intermediate results h5 file",
                                     defaultextension=".h5")
        filehandle = h5py.File(filename, 'a')
    # Save drift + state info under a named HDF5 group
    filehandle.create_group(f"iteration_{itr_counter}")
    filehandle[f"iteration_{itr_counter}"]['drift_estimate_nm'] = drift_est_nm
    filehandle[f"iteration_{itr_counter}"]['locs_nm'] = locs_nm
    filehandle[f"iteration_{itr_counter}"]['sigma_nm'] = sigma_nm
    filehandle[f"iteration_{itr_counter}"]['sigma_factor'] = sigma_factor
    filehandle[f"iteration_{itr_counter}"]['fails'] = fails
    filehandle[f"iteration_{itr_counter}"]['timestamp'] = time.time()
    if "segmentation_result" not in filehandle.keys():
        filehandle.create_group("segmentation_result")
        filehandle["segmentation_result"]["n_segments"] = segmentation_result.n_segments
        filehandle["segmentation_result"]["center_frames"] = segmentation_result.center_frames
        filehandle["segmentation_result"]["loc_segments"] = segmentation_result.loc_segments
        filehandle["segmentation_result"]["loc_valid"] = segmentation_result.loc_valid
    return filehandle
