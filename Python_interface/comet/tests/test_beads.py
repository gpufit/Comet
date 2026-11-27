"""Bead removal: thin_beads() and comet_run_kd(remove_beads=True)."""

import numpy as np
import pytest

import comet
from comet.core.beads import MIN_REFERENCE_BINS, BeadReport, thin_beads
from comet.core.drift_optimizer import comet_run_kd
from comet.core.pair_indices import count_pairs
from comet.tests.conftest import drift_residual_nm, make_drifting_dataset
from comet.tests.test_drift_correctness import RUN_KWARGS, TOLERANCE_NM

R = 150.0          # max_drift_nm, and the bin size
N_FRAMES = 3000


def _field(seed=0, extent=30_000.0, n_background=40_000, n_clusters=600):
    """A bead-free 2D field: sparse background plus blinking clusters."""
    rng = np.random.default_rng(seed)
    bg = np.column_stack([rng.uniform(0, extent, (n_background, 2)),
                          np.zeros(n_background), rng.integers(0, N_FRAMES, n_background)])
    centres = rng.uniform(0, extent, (n_clusters, 2))
    sizes = rng.integers(20, 120, n_clusters)
    pts = np.repeat(centres, sizes, axis=0) + rng.normal(0, 40, (sizes.sum(), 2))
    cl = np.column_stack([pts, np.zeros(len(pts)), rng.integers(0, N_FRAMES, len(pts))])
    return np.vstack([bg, cl]).astype(float)


def _drift(frames):
    t = frames / N_FRAMES
    return np.column_stack([60 * np.sin(2 * np.pi * t), 50 * t, np.zeros_like(t)])


def _bead(centre, rng, share=1.0, motion=None, z=0.0):
    """One bead, localized in `share` of the frames, following `motion`."""
    frames = np.arange(N_FRAMES)
    frames = frames[rng.random(N_FRAMES) < share].astype(float)
    shift = _drift(frames) if motion is None else motion(frames)
    xyz = np.column_stack([centre[0] + shift[:, 0], centre[1] + shift[:, 1], z + shift[:, 2]])
    xyz += rng.normal(0, 8, xyz.shape) * [1, 1, 1 if z else 0]
    return np.column_stack([xyz, frames])


def _with_beads(n, seed=1, **kwargs):
    field = _field()
    rng = np.random.default_rng(seed)
    centres = 2000 + rng.permutation(np.mgrid[0:13, 0:13].reshape(2, -1).T)[:n] * 2000.0
    beads = [_bead(c, rng, **kwargs) for c in centres]
    owner = np.concatenate([np.full(len(b), i) for i, b in enumerate(beads)])
    data = np.vstack([field] + beads)
    owner = np.r_[np.full(len(field), -1), owner]
    return data, owner, centres


class TestBeadFreeData:
    def test_nothing_is_removed(self):
        data = _field()
        keep, report = thin_beads(data, R)
        assert keep.all()
        assert report.n_beads == 0 and report.n_locs_removed == 0
        assert report.in_bead.shape == keep.shape and not report.in_bead.any()
        assert report.skipped_reason is None
        assert np.isfinite(report.threshold) and report.threshold == report.cap

    def test_too_few_bins_to_compare_against(self):
        data = _field()[:5]
        keep, report = thin_beads(data, R)
        assert keep.all()
        assert report.skipped_reason == "too_few_bins"
        assert report.n_bins < MIN_REFERENCE_BINS


class TestBeads:
    def test_every_bead_is_found_once(self):
        data, owner, centres = _with_beads(6)
        _, report = thin_beads(data, R)
        assert report.n_beads == 6
        # each reported centre sits on one injected bead (its mean drifted position)
        mean_shift = _drift(np.arange(N_FRAMES, dtype=float)).mean(axis=0)
        found = report.centers_nm[:, :2]
        d = np.hypot(*(found[:, None, :] - (centres + mean_shift[:2])[None]).transpose(2, 0, 1))
        assert np.all(d.min(axis=1) < 20)
        assert len(set(d.argmin(axis=1))) == 6

    def test_beads_are_thinned_and_the_field_is_not(self):
        data, owner, _ = _with_beads(6)
        keep, report = thin_beads(data, R)
        for i in range(6):
            # a bead keeps `cap` from its hot bins, plus whatever of its cloud
            # the drift spread into neighbouring bins too faint to be hot
            kept = np.count_nonzero(keep[owner == i])
            assert kept <= 3 * report.cap
            assert kept < 0.15 * np.count_nonzero(owner == i)
        field_removed = np.count_nonzero(~keep[owner < 0])
        assert field_removed <= 0.001 * np.count_nonzero(owner < 0)
        assert report.n_locs_removed == np.count_nonzero(~keep)

    def test_in_bead_marks_every_bead_localization(self):
        data, owner, _ = _with_beads(6)
        keep, report = thin_beads(data, R)
        assert report.in_bead.shape == keep.shape
        assert np.count_nonzero(report.in_bead) == report.n_bead_locs
        assert keep[~report.in_bead].all()            # only bead rows are removed
        assert np.mean(report.in_bead[owner >= 0]) > 0.85
        assert np.mean(report.in_bead[owner < 0]) < 0.001

    def test_pair_count_returns_to_the_bead_free_level(self):
        data, owner, _ = _with_beads(6)
        keep, _ = thin_beads(data, R)
        bead_free = count_pairs(data[owner < 0, :3], R)
        before = count_pairs(data[:, :3], R)
        after = count_pairs(data[keep, :3], R)
        assert before > 10 * bead_free          # the beads dominate ...
        assert after < 1.2 * bead_free           # ... until they are thinned

    def test_kept_localizations_are_spread_evenly_in_time(self):
        data, owner, _ = _with_beads(1)
        keep, report = thin_beads(data, R)
        frames = np.sort(data[keep & (owner == 0), 3])
        spacing = N_FRAMES / len(frames)
        assert frames[0] < 2 * spacing and frames[-1] > N_FRAMES - 2 * spacing
        assert np.diff(frames).max() < 2 * spacing

    def test_deterministic(self):
        data, _, _ = _with_beads(3)
        a, _ = thin_beads(data, R)
        b, _ = thin_beads(data.copy(), R)
        assert np.array_equal(a, b)

    def test_a_bead_split_by_the_grid_is_one_bead(self):
        field = _field()
        lo = field[:, :3].min(axis=0)
        rng = np.random.default_rng(3)
        # centred exactly on a bin corner, with a cloud as wide as a bin
        corner = lo[:2] + 40 * R
        bead = _bead(corner, rng, motion=lambda f: np.column_stack(
            [70 * np.sin(f / 300.0), 70 * np.cos(f / 300.0), np.zeros_like(f)]))
        _, report = thin_beads(np.vstack([field, bead]), R)
        assert report.n_beads == 1

    def test_faint_beads_are_found(self):
        data, owner, _ = _with_beads(6, share=0.2)
        keep, report = thin_beads(data, R)
        assert report.n_beads == 6

    def test_beads_in_3d(self):
        field = _field()
        rng = np.random.default_rng(4)
        field[:, 2] = rng.uniform(-400, 400, len(field))
        beads = [_bead(c, rng, z=100.0) for c in ([5000.0, 5000.0], [15000.0, 20000.0])]
        data = np.vstack([field] + beads)
        keep, report = thin_beads(data, R)
        assert report.n_beads == 2
        assert np.count_nonzero(~keep[:len(field)]) <= 0.001 * len(field)

    def test_a_bead_that_wanders_far_is_left_alone(self):
        rng = np.random.default_rng(5)
        walk = lambda f: np.column_stack([np.cumsum(rng.normal(0, 15, len(f))),
                                          np.cumsum(rng.normal(0, 15, len(f))), np.zeros(len(f))])
        field = _field()
        data = np.vstack([field, _bead([15000.0, 15000.0], rng, motion=walk)])
        keep, report = thin_beads(data, R)
        assert np.count_nonzero(~keep) < 0.01 * len(data)


class TestManyBeads:
    def test_budget_uses_occupancy_in_a_field_without_neighbor_pairs(self):
        field = np.zeros((200, 4))
        field[:, 0] = np.arange(200) * 3 * R
        beads = np.zeros((2000, 4))
        beads[:, 0] = -3 * R * (1 + np.arange(2000) // 100)
        beads[:, 3] = np.arange(2000) % 100
        data = np.vstack([field, beads])
        keep, report = thin_beads(data, R)
        assert report.n_beads == 20 and report.budget_limited
        assert report.cap == pytest.approx(np.sqrt(len(field) / 20))
        assert count_pairs(field[:, :3], R) == 0
        assert count_pairs(data[keep, :3], R) == 60

    def test_the_budget_lowers_the_cap(self):
        # beads in a sparse field: thinning each to `threshold` would still give
        # them more pairs than the field holds
        rng = np.random.default_rng(6)
        field = _field(n_clusters=0, n_background=10_000)
        centres = 1000 + np.mgrid[0:14, 0:14].reshape(2, -1).T * 2000.0
        data = np.vstack([field] + [_bead(c, rng) for c in centres])
        keep, report = thin_beads(data, R)
        assert report.n_beads == len(centres)
        assert report.budget_limited and report.cap < report.threshold
        # The cap bounds the sum-of-squares occupancy proxy.
        _, _, _, counts = comet.core.beads._bin_index(data[:, :3], R)
        ordinary = counts[counts <= report.threshold].astype(float)
        assert report.n_beads * report.cap ** 2 <= np.sum(ordinary ** 2) * 1.0001
        for i in range(len(centres)):
            assert np.count_nonzero(keep[len(field):][i * 3000:(i + 1) * 3000]) < 0.05 * 3000


class TestInputs:
    def test_non_finite_rows_are_kept_and_ignored(self):
        data, _, _ = _with_beads(2)
        data[:3, 0] = np.nan
        data[3, 3] = np.inf
        keep, report = thin_beads(data, R)
        assert keep[:4].all()
        assert report.n_beads == 2

    def test_a_stray_coordinate_does_not_overflow_the_bins(self):
        data, _, _ = _with_beads(2)
        data[0, :3] = [1e15, -1e15, 1e15]
        _, report = thin_beads(data, R)
        assert report.n_beads == 2

    @pytest.mark.parametrize("max_drift_nm", [0, -1, np.nan, np.inf])
    def test_max_drift_must_be_positive(self, max_drift_nm):
        with pytest.raises(ValueError):
            thin_beads(_field(), max_drift_nm)

    def test_factor_must_be_at_least_one(self):
        with pytest.raises(ValueError):
            thin_beads(_field(), R, factor=0.5)

    def test_needs_four_columns(self):
        with pytest.raises(ValueError):
            thin_beads(np.zeros((10, 3)), R)

    def test_exported(self):
        assert comet.thin_beads is thin_beads
        assert comet.BeadReport is BeadReport


def _small_with_bead(motion_sign, per_frame=10, seed=0):
    """The suite's small drifting dataset plus one dense bead."""
    locs, gt = make_drifting_dataset()
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(len(gt)), per_frame)
    xyz = 500.0 + motion_sign * gt[t] + rng.normal(0, 5, (len(t), 3))
    return np.vstack([locs, np.column_stack([xyz, t.astype(float)])]), gt


class TestCometRun:
    def test_off_by_default(self):
        locs, _ = make_drifting_dataset()
        _, details = comet_run_kd(dataset=locs.copy(), return_details=True, **RUN_KWARGS)
        assert details.beads is None
        assert "beads" not in details.timings_s

    def test_a_bead_moving_on_its_own_no_longer_steers_the_drift(self):
        data, gt = _small_with_bead(-1)
        off = comet_run_kd(dataset=data.copy(), **RUN_KWARGS)
        on, details = comet_run_kd(dataset=data.copy(), return_details=True, remove_beads=True,
                                   **RUN_KWARGS)
        assert drift_residual_nm(off, gt) > 5.0
        assert drift_residual_nm(on, gt) < TOLERANCE_NM
        assert details.beads.n_beads == 1 and details.beads.n_locs_removed > 0
        assert "beads" in details.timings_s

    @pytest.mark.parametrize("isolated_frame, boundary", [(0, 1000), (2100, 1049)])
    def test_removed_endpoint_uses_nearest_fitted_frame(self, isolated_frame, boundary):
        data, _ = _small_with_bead(-1, per_frame=30)
        data[:, -1] += 1000
        data[-1, -1] = isolated_frame
        keep, _ = thin_beads(data, RUN_KWARGS["max_drift_nm"])
        assert not keep[-1]
        drift, corrected, details = comet_run_kd(
            data.copy(), remove_beads=True, return_details=True,
            return_corrected_locs=True, **RUN_KWARGS)
        assert details.frame_range == (1000, 1049)
        np.testing.assert_array_equal(drift[isolated_frame, :3], drift[boundary, :3])
        np.testing.assert_allclose(corrected[:, :3], data[:, :3] - drift[data[:, -1].astype(int), :3])

    def test_every_localization_is_still_corrected(self):
        data, gt = _small_with_bead(-1)
        original = data.copy()
        drift, corrected = comet_run_kd(dataset=data, return_corrected_locs=True, remove_beads=True,
                                        **RUN_KWARGS)
        assert corrected.shape == original.shape
        expected = original[:, :3] - drift[original[:, 3].astype(int), :3]
        assert np.allclose(corrected[:, :3], expected)

    def test_pairs_are_counted_without_the_removed_localizations(self):
        data, _ = _small_with_bead(1, per_frame=30)
        keep, _ = thin_beads(data, RUN_KWARGS["max_drift_nm"])
        _, off = comet_run_kd(dataset=data.copy(), return_details=True, **RUN_KWARGS)
        _, on = comet_run_kd(dataset=data.copy(), return_details=True, remove_beads=True, **RUN_KWARGS)
        assert off.n_pairs == count_pairs(data[:, :3], RUN_KWARGS["max_drift_nm"])
        assert on.n_pairs == count_pairs(data[keep, :3], RUN_KWARGS["max_drift_nm"])
        assert on.n_pairs < off.n_pairs / 2

    def test_progress_reports_beads_first(self):
        data, _ = _small_with_bead(-1)
        stages = []
        comet_run_kd(dataset=data.copy(), remove_beads=True,
                     progress=lambda stage, info: stages.append((stage, info)), **RUN_KWARGS)
        assert stages[0][0] == "beads"
        assert stages[1][0] == "segmentation"
        assert stages[0][1]["n_beads"] == 1
