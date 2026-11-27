# Bead removal

Fiducial beads make COMET's pair count explode. A bead is a static point source
localized in a large share of the frames, and every one of its localizations
lies within `max_drift_nm` of every other, so a bead holding `n` localizations
adds about `n² / 2` pairs. One bead found in each of 12,000 frames adds 73
million pairs — as many as a whole field of a million ordinary localizations.
A handful of beads can exhaust memory before the optimisation starts.

Turn on `remove_beads` for data with beads:

```python
from comet import comet_run_kd

drift, corrected, details = comet_run_kd(
    locs, segmentation_mode=2, segmentation_var=200, max_drift_nm=150,
    return_corrected_locs=True, return_details=True,
    remove_beads=True,
)
print(details.beads.n_beads, "beads,", details.beads.n_locs_removed, "localizations left out")
```

or `--remove_beads` on the command line. The beads are left out of the
*estimate* only: every localization, beads included, is corrected and
returned.

## What it does

The localizations are binned once at `max_drift_nm`, in x, y and z (2D data
has a single z layer). That is the scale at which the whole cloud of a static
source — spread only by the drift — lands in one or two bins.

1. **The reference** is the busiest ordinary bins: the 99th percentile of
   occupied bins, after setting aside anything 30× above the 90th percentile.
   The 90th percentile stays ordinary while beads occupy under a tenth of the
   bins, so beads cannot raise the reference they are judged by.
2. **A bead** is a bin holding more than 4× the reference. Touching bins (in
   3D) are one bead, so a cloud the grid happens to split is still one.
3. **Each bead is thinned**, evenly in time, to 4× the reference. It is
   deterministic: the kept localizations are evenly spaced through the bead's
   frames.
4. **An occupancy-based budget** sets a shared cap using the square root of
   the sum of squared ordinary-bin counts divided by the number of beads.
   The cap stays between one and the detection threshold.
   `details.beads.budget_limited` is true when this lowers the cap below the
   threshold. Actual pair counts depend on distances within and across bins.

Thinning rather than deleting is deliberate. A bead that moves with the sample
is good evidence of the drift, and the few hundred localizations it keeps
still contribute it. A bead that moves on its own is reduced to a handful among
a million and cannot steer the estimate. Beads that wander far spread over many
bins, add few pairs, and are left alone.

The cost is one `np.unique` over the localizations and a sort of the bead
localizations: about 0.3 s for a million localizations.

## Measured behaviour

COMET's 1.08 M-localization 2D test set, with synthetic beads (8 nm precision,
following a 100 nm peak-to-peak drift), at a pair radius of 150 nm:

| Beads | Found | Pairs untreated | Pairs after | Pairs without beads |
| --- | --- | --- | --- | --- |
| none | 0 | 82 M | 82 M | 82 M |
| 1, every frame | 1 | 157 M | 82 M | 82 M |
| 6, every frame | 6 | 537 M | 84 M | 82 M |
| 6, three localizations per frame | 6 | 4.2 billion | 83 M | 82 M |
| 30, every frame | 30 | 2.4 billion | 90 M | 82 M |
| 150 (63% of all localizations) | 150 | 11.5 billion | 139 M | 82 M |
| 6 in 20% of the frames | 6 | 100 M | 85 M | 82 M |
| 6 bleaching at 25% of the run | 6 | 111 M | 83 M | 82 M |
| 6 wandering 2 nm per frame | 6 | 338 M | 85 M | 82 M |
| 6 wandering 10 nm per frame | barely thinned | 119 M | 116 M | 82 M |

Under 0.1% of the ordinary localizations were thinned with up to 30 beads (0.44%
with 150). Without beads, nothing was thinned on that set, the 3D test set or a
4Pi STORM sample at radii of 120 nm and up; at 60 nm, 233 of the 1.08 M
localizations of the 2D set were.

The drift, against a known 100 nm peak-to-peak drift applied to the corrected
test set (max drift 150 nm, 200 frames per window; RMS error in x / y):

| Beads | Untreated | `remove_beads=True` | Beads deleted exactly |
| --- | --- | --- | --- |
| none | 0.28 / 0.29 nm | – | – |
| 2, moving with the sample | 0.5 / 0.5 nm, 232 M pairs | 1.4 / 1.1 nm, 79 M pairs | 0.28 / 0.29 nm |
| 2, moving on their own | **36 / 36 nm**, 230 M pairs | **0.3 / 0.4 nm**, 78 M pairs | 0.28 / 0.29 nm |
| 30, moving with the sample | 2.4 billion pairs, not run | 1.0 / 1.5 nm, 86 M pairs | 0.28 / 0.29 nm |
| 30, moving on their own | not run | 1.7 / 2.0 nm, 86 M pairs | 0.28 / 0.29 nm |

The 1 nm left by beads that move with the sample is not run-to-run variation —
dropping a random 0.1% of the localizations leaves the error at 0.28 nm — and
untreated beads move it as well (0.5 nm). It is likely the timing of each
window: COMET places a window's drift at the window's centre frame, the beads'
localizations are spread evenly through it and the ordinary ones are not.

## Limits

* **`max_drift_nm` must be at least the drift**, as COMET needs anyway. Below
  it, a bead's cloud shatters over many bins and stops standing out: at 60 nm
  bins against a 100 nm drift, bead bins were no fuller than the busiest
  structure.
* **Very sparse fields with dense clusters** — a background of one or two
  localizations per bin, clusters fifty times that — sit close to the line:
  the densest clusters can be thinned as if they were beads. They keep 4× the
  reference either way.
* **Beads covering more than a few percent of the occupied bins** start to
  raise the reference, and the budget takes over: 400 beads (82% of all
  localizations) ended at 230 M pairs from 30 billion.
* Turn it on for data with beads. It assumes the hottest spots are beads.

For finding beads to review, remove completely, or use as the drift reference
instead, see [Fiducial detection](fiducials.md).

## API

::: comet.core.beads.thin_beads
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3
      show_signature: true
      separate_signature: true

::: comet.core.beads.BeadReport
    options:
      show_root_heading: true
      show_root_full_path: false
      heading_level: 3
