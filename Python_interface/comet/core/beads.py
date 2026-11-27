"""Bead removal: keep fiducial beads from blowing up the pair count.

A fiducial bead is a static point source that is localized in a large share of
the frames. Every localization of a bead lies within ``max_drift_nm`` of every
other one, so a bead holding ``n`` localizations adds about ``n**2 / 2`` pairs
to COMET's neighbour search: one bead found in each of 12,000 frames adds 73
million pairs, about as many as a whole field of a million ordinary
localizations. A few beads can exhaust memory before the optimisation starts.

:func:`thin_beads` finds beads as the hottest spots of a single histogram
binned at ``max_drift_nm`` -- the scale at which the whole cloud of a static
source lands in one or two bins -- and thins each one, evenly in time, down to
the occupancy of the busiest ordinary bins. Thinning instead of deleting is
deliberate:

* a bead that moves with the sample is good evidence of the drift, and the
  localizations it keeps still contribute it;
* a bead that moves on its own is reduced to a handful of localizations among
  many, so it cannot steer the estimate;
* no bead keeps more localizations than ordinary structure holds in the same
  area, so the pair count stays bounded however many beads there are.

Beads that wander far spread over many bins, add few pairs, and are left alone.
The cost is one ``np.unique`` over the localizations and a sort of the bead
localizations, a fraction of a second per million localizations.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

#: A bin is part of a bead when it holds more than this many times the
#: localizations of the busiest ordinary bins, and each bead is thinned to that
#: level. Measured on bead-free data -- COMET's 2D and 3D test sets and a 4Pi
#: STORM sample -- no bin reached it at bin sizes of 120 nm and up; at 60 nm
#: on the 2D set, 233 of 1.08 M localizations were thinned.
BEAD_FACTOR = 4.0

#: Fewer occupied bins than this, and there is no ordinary field to compare
#: against: nothing is thinned.
MIN_REFERENCE_BINS = 16

# The busiest ordinary bins are the 99th percentile of occupied bins, after
# setting aside every bin more than _TRIM x the 90th percentile. The 90th
# percentile stays ordinary while beads occupy under a tenth of the occupied
# bins, so up to that many beads cannot raise the reference they are judged by.
# _TRIM trades two failures. Too low, and in a sparse field with dense
# clusters -- background at a few localizations per bin, clusters at 50x that
# -- the clusters are set aside and then thinned as beads (10 did that). Too
# high, and when beads cover a few percent of the bins their fainter bins stay
# in the reference and lift it: 400 beads in a 42 um field were thinned to
# 210 M pairs at 30, 284 M at 50, and hardly at all at 100.
_REFERENCE_QUANTILE = 0.99
_TRIM_QUANTILE = 0.90
_TRIM = 30.0

# Hot bins this close on the integer grid (26-neighbourhood) are one bead.
_TOUCHING = 1.75


@dataclass
class BeadReport:
    """What :func:`thin_beads` found and removed.

    Attributes
    ----------
    n_beads : int
        Beads found: groups of touching bins above `threshold`.
    n_locs_removed : int
        Localizations removed from the beads.
    n_bead_locs : int
        Localizations the beads held before thinning.
    locs_per_bead : ndarray of shape (n_beads,)
        Localizations of each bead before thinning.
    centers_nm : ndarray of shape (n_beads, 3)
        Mean position of each bead's localizations, before thinning. The cloud
        includes the drift, so this is where the bead sits on average.
    in_bead : ndarray of bool, shape (N,)
        True for every localization of a bead, kept or removed -- to leave the
        beads out of an export, for example.
    cap : float
        Localizations each bead keeps (at most).
    threshold : float
        Bin occupancy above which a bin counts as a bead: `factor` x
        `reference`.
    reference : float
        Occupancy of the busiest ordinary bins.
    budget_limited : bool
        True when there are so many beads that `cap` was lowered below
        `threshold`, so that the beads together add no more pairs than the
        ordinary field holds.
    bin_size_nm : float
        The histogram bin, which is `max_drift_nm`.
    n_bins : int
        Occupied bins.
    skipped_reason : str or None
        Why nothing was looked for: ``"too_few_bins"`` when fewer than
        `MIN_REFERENCE_BINS` bins are occupied. None otherwise.
    """

    n_beads: int = 0
    n_locs_removed: int = 0
    n_bead_locs: int = 0
    locs_per_bead: object = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    centers_nm: object = field(default_factory=lambda: np.zeros((0, 3)))
    in_bead: object = field(default_factory=lambda: np.zeros(0, dtype=bool))
    cap: float = float("inf")
    threshold: float = float("inf")
    reference: float = float("nan")
    budget_limited: bool = False
    bin_size_nm: float = float("nan")
    n_bins: int = 0
    skipped_reason: object = None


def _bin_index(xyz, bin_nm):
    """Occupied-bin label, first member and count of every localization's bin."""
    idx = np.floor((xyz - xyz.min(axis=0)) / bin_nm).astype(np.int64)
    span = idx.max(axis=0) + 1
    if int(span[0]) * int(span[1]) * int(span[2]) < 2 ** 62:
        key = (idx[:, 0] * span[1] + idx[:, 1]) * span[2] + idx[:, 2]
        _, first, inv, counts = np.unique(key, return_index=True, return_inverse=True,
                                          return_counts=True)
    else:  # coordinates so far apart that one integer key would overflow
        _, first, inv, counts = np.unique(idx, axis=0, return_index=True, return_inverse=True,
                                          return_counts=True)
    return idx, first, np.ravel(inv), counts


def thin_beads(dataset, max_drift_nm, factor=BEAD_FACTOR):
    """Find fiducial beads and thin them so they cannot blow up the pair count.

    Bins the localizations at `max_drift_nm` (in x, y and z; 2D data has a
    single z layer). A bin holding more than `factor` times the busiest
    ordinary bins is part of a bead, and touching such bins are one bead. Each
    bead keeps at most that many localizations, chosen evenly in time; when
    there are so many beads that they would together add more pairs than the
    ordinary field holds, every bead keeps fewer. Everything else is kept.

    Parameters
    ----------
    dataset : (N, >=4) array_like
        Localizations as ``[x_nm, y_nm, z_nm, ..., frame]``; the last column is
        the time order used to spread the kept localizations evenly (a frame,
        or a window id). Rows with a non-finite coordinate or frame are kept
        and ignored.
    max_drift_nm : float
        COMET's pair radius. It is also the bin size, so it should be at least
        the drift -- as COMET requires anyway -- for a bead's cloud to stay in
        one or two bins.
    factor : float, optional
        How many times busier than the busiest ordinary bins a bin must be to
        count as a bead, and the level beads are thinned to. Must be at least 1.

    Returns
    -------
    keep : ndarray of bool, shape (N,)
        False for the localizations removed.
    report : BeadReport
        The beads found and what was removed.
    """
    max_drift_nm = float(max_drift_nm)
    if not (np.isfinite(max_drift_nm) and max_drift_nm > 0):
        raise ValueError("max_drift_nm must be positive and finite; got %r." % (max_drift_nm,))
    factor = float(factor)
    if not (np.isfinite(factor) and factor >= 1.0):
        raise ValueError("factor must be finite and at least 1; got %r." % (factor,))
    dataset = np.asarray(dataset)
    if dataset.ndim != 2 or dataset.shape[1] < 4:
        raise ValueError("dataset must have shape (N, >=4): x, y, z, ..., frame.")

    keep = np.ones(len(dataset), dtype=bool)
    report = BeadReport(bin_size_nm=max_drift_nm, in_bead=np.zeros(len(dataset), dtype=bool))
    xyz = np.asarray(dataset[:, :3], dtype=float)
    frames = np.asarray(dataset[:, -1], dtype=float)
    valid = np.flatnonzero(np.isfinite(xyz).all(axis=1) & np.isfinite(frames))
    if len(valid) == 0:
        report.skipped_reason = "too_few_bins"
        return keep, report

    idx, first, inv, counts = _bin_index(xyz[valid], max_drift_nm)
    report.n_bins = int(len(counts))
    if len(counts) < MIN_REFERENCE_BINS:
        report.skipped_reason = "too_few_bins"
        return keep, report

    trim_level = _TRIM * max(float(np.quantile(counts, _TRIM_QUANTILE)), 1.0)
    reference = float(np.quantile(counts[counts <= trim_level], _REFERENCE_QUANTILE))
    threshold = factor * max(reference, 1.0)
    report.reference, report.threshold, report.cap = reference, threshold, threshold
    hot = np.flatnonzero(counts > threshold)
    if len(hot) == 0:
        return keep, report

    # Touching hot bins are one bead: a cloud the grid splits in two is still one.
    hot_bins = idx[first[hot]]
    links = cKDTree(hot_bins).query_pairs(_TOUCHING, output_type="ndarray")
    graph = coo_matrix((np.ones(len(links)), (links[:, 0], links[:, 1])),
                       shape=(len(hot), len(hot)))
    n_beads, bead_of_hot = connected_components(graph, directed=False)

    bead_of_bin = np.full(len(counts), -1, dtype=np.int64)
    bead_of_bin[hot] = bead_of_hot
    bead = bead_of_bin[inv]
    members = np.flatnonzero(bead >= 0)          # positions within `valid`
    member_bead = bead[members]
    locs_per_bead = np.bincount(member_bead, minlength=n_beads)

    # Beads may add no more pairs than the ordinary field holds:
    # n_beads * cap**2 <= sum of n**2 over the ordinary bins.
    ordinary = np.ones(len(counts), dtype=bool)
    ordinary[hot] = False
    budget = float(np.sqrt(np.sum(counts[ordinary].astype(float) ** 2) / n_beads))
    cap = max(min(threshold, budget), 1.0)

    # Evenly in time within each bead: order by bead, then frame, and keep the
    # members where floor(rank * cap / n) steps up -- exactly floor(cap) of them.
    order = np.lexsort((frames[valid[members]], member_bead))
    members, member_bead = members[order], member_bead[order]
    starts = np.r_[0, np.flatnonzero(np.diff(member_bead)) + 1]
    rank = np.arange(len(members)) - np.repeat(starts, np.diff(np.r_[starts, len(members)]))
    share = np.minimum(1.0, cap / locs_per_bead[member_bead])
    kept = np.floor((rank + 1) * share) > np.floor(rank * share)
    keep[valid[members[~kept]]] = False

    centers = np.column_stack([
        np.bincount(member_bead, weights=xyz[valid[members], axis], minlength=n_beads)
        for axis in range(3)]) / locs_per_bead[:, None]
    report.in_bead[valid[members]] = True
    report.n_beads = int(n_beads)
    report.n_locs_removed = int(np.count_nonzero(~kept))
    report.n_bead_locs = int(len(members))
    report.locs_per_bead = locs_per_bead
    report.centers_nm = centers
    report.cap = cap
    report.budget_limited = bool(budget < threshold)
    return keep, report
