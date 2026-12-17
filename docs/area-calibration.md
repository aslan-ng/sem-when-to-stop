# SEM-STOP area readout and calibration study

The question is whether changing the **area readout** alone improves
eutectic-carbide fraction measurement. The previously selected Random Forest
and MicroNet U-Net recipes, detector weights, image crops, acquisition costs
and reference masks are fixed. Every method reports all 12 regions. The
primary route acquires low-dwell BSE and SE with detector weights 25% and 75%.
BSE alone and the equal-model SE readout are separate acquisition conditions.

## Research basis

- [Popordanoska et al.](https://arxiv.org/abs/2112.12560) explain how
  image-level probability calibration can support volume estimation by summing
  pixel probabilities. This motivates measuring area from a soft probability
  map and scoring **area error separately** from pixel calibration.
- [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) and
  [Ding et al.](https://arxiv.org/abs/2008.05105) motivate a global temperature
  scaling control and distinguish calibration from improving the segmentation
  model. We test one temperature per fold and route.
- [Bertels et al.](https://arxiv.org/abs/2211.04161) study the aggregate volume
  bias of soft Dice under uncertainty. This motivates checking signed
  fraction errors by region and specimen alongside mask results.
- [Nixon et al.](https://arxiv.org/abs/1904.01685) discuss the sensitivity of
  calibration metrics to binning. The study saves Brier score, negative log
  likelihood and ten-bin reliability totals per region. Pixels within a region
  are spatially related and the three specimens define the evaluation groups.

## Frozen comparison

The full-size hard mask from the earlier estimator is the reference.
The two-view hard mask combines threshold-centered model scores. Soft raw
blending uses the same model and detector weights on the uncentered
probabilities. The threshold-centered variant clips the centered score plus 0.5
to the probability range. Other readouts apply post-hoc calibration or adjust
only the numeric area.

| Readout | What changes |
| --- | --- |
| Hard reference | Existing mask and its area |
| Hard cut, selected by MAE or by hits | Candidate mask margins −0.10, −0.05, 0, 0.05, 0.10 |
| Hard ROI offset | Training median signed fraction residual added to the hard area |
| Soft raw | Mean of the original weighted pixel probabilities |
| Soft centered | Mean of clipped threshold-centered probabilities |
| Soft temperature | One temperature on the blended pixel log-odds |
| Soft Platt | Regularized logistic map of the blended pixel log-odds |
| Soft isotonic | Monotonic nonparametric calibration of the blended scores |
| Soft component Platt | A separate logistic map for each model and detector, then the original blend |
| Soft ROI affine | Ridge adjustment of the numeric soft area from whole-ROI residuals |
| Raw hard/soft hybrid | A fixed half blend and inner-selected soft weights from 0, .25, .50, .75, 1 |
| Platt hard/soft hybrid | Equal blend of existing hard area and the calibrated soft area |

The focal calibrated comparison is **soft Platt versus the hard reference for
the two-view route**. A candidate has improved both targets only if its
full-coverage held-out MAE is lower and its count within 5 pp is higher at the
same image cost. A lower pixel Brier score alone does not establish an
improvement in fraction estimation.

The hybrid readouts are exploratory. They were added after seeing the raw
seed-17 hard-versus-soft tradeoff and before scoring the calibrated variants.
Their fitted weights use only the cross-fitted training regions of each fold.

For each of three held-out specimens, the two training specimens exchange
the role of model training and calibration prediction. Each intermediate model
fits on one specimen, and the scores it generates on the other specimen form
the calibration data. This yields eight out-of-fold training-region maps per
outer fold. Pixel calibrators sample exactly 16,384 pixels per training ROI
with seed 1701. The numeric area fits use the complete training ROI maps.
Held-out masks are for scoring. The threshold search uses the same training
predictions. Its MAE rule breaks ties by count within tolerance and proximity
to the original threshold. The count rule uses MAE as the first tie-break.

Calibration is fitted once using seed 17 Helios model scores, then transferred
unchanged to refits at seeds 41 and 73. A sensitivity check fits the focal
calibrator on each single calibration specimen in turn. The separate Zeiss
stress test applies those Helios calibrators to test maps from models refit
with Zeiss images excluded. Earlier segmentation recipe selection could use
Zeiss training views from the other specimens. The instrument check uses the
same three HCCI specimen groups and is a stress test of transfer, not a
new-specimen validation.

Every soft readout produces an area estimate. It does not redefine the
reference mask. IoU is recorded for variants that actually produce a hard
mask. Output files include signed errors, MAE, median and worst error,
counts within 3/5/7 pp, per-region proper scores, ten-bin reliability data,
and the learned parameters by fold. Each readout also has paired differences
and tolerance crossings against the hard control. The median of estimates
from three Helios seeds is a separate numeric-only sensitivity analysis. It
adds model evaluation work while keeping image acquisition unchanged.

## Reproduce

From the repository root, use the challenge data, locked tuning selections,
HCCI ZIP and MicroNet weights described in the [experiment handoff](experiment-report.md).

```sh
python experiments/prepare_area_calibration.py --mode crossfit --seed 17 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-17
python experiments/prepare_area_calibration.py --mode outer --seed 41 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-41
python experiments/prepare_area_calibration.py --mode outer --seed 73 --threads 3 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-73-t3
python experiments/prepare_area_calibration.py --mode zeiss --seed 17 --threads 2 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-zeiss-17
python experiments/run_area_calibration.py --calibration results/area-scores-helios-17 \
  --test results/area-scores-helios-17 results/area-scores-helios-41 \
         results/area-scores-helios-73-t3 results/area-scores-zeiss-17 \
  --archive "$hcci_archive" --out results/area-calibration-study
```

## Held-out results

Each cell reports **fraction MAE in pp / count within 5 pp**. Counts are out of 12. The median column combines the three predictions for each original region. The runs reuse the same specimen groups and are not independent validation cohorts.

- **Helios.** No single readout improved both area MAE and tolerance count in
  two or more of the three runs within any acquisition route. The fixed half
  blend of hard area and Platt-calibrated soft area lowered two-view MAE in
  all three runs. Its tolerance count fell from 7 to 6 at seed 17 and stayed
  level at seeds 41 and 73. The seed-median raw/hard half blend reached
  7.42 pp and 7/12, versus 7.77 pp and 7/12 for the seed-median hard reference.
- **Calibration and area accuracy.** On Helios seed 17, Platt reduced the
  two-view Brier score from 0.128 to 0.119 relative to the raw probabilities.
  Its area MAE was 7.28 pp with 3/12 within tolerance, versus 8.85 pp and
  7/12 for the hard readout. Using only one calibration specimen changed
  the within-tolerance count on AsCast between 0/4 and 2/4, depending on
  which training specimen supplied the calibration labels.
- **Zeiss stress test.** Raw soft area improved both metrics over the
  two-view hard readout, from 29.38 to 12.16 pp and from 0/12 to 4/12.
  The number of estimates below 5% carbide went from seven to zero.
  Component-wise Platt calibration hit 5/12 within tolerance at 14.55 pp.
  Pooled Platt transferred poorly relative to soft raw area. These results
  compare a different instrument on the same three groups.
- **Reproduction check.** All historical hard BSE and two-view region scores
  matched. A preliminary two-thread seed 73 refit differed by up to 0.18 pp
  in an individual BSE region. The final rerun uses the original three-thread
  setting. The final study contains 2,700 scored region/readout rows.

### Two-view readout grid

| Readout | Helios 17 | Helios 41 | Helios 73 | Seed median | Zeiss 17 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `hard_reference` | 8.85 / 7 | 7.66 / 6 | 8.33 / 5 | 7.77 / 7 | 29.38 / 0 |
| `hard_cut_mae` | 7.91 / 5 | 7.73 / 6 | 7.93 / 6 | 7.09 / 6 | 27.84 / 0 |
| `hard_cut_hits` | 8.61 / 6 | 7.57 / 5 | 8.45 / 6 | 7.55 / 6 | 28.99 / 0 |
| `hard_roi_offset` | 8.44 / 4 | 8.30 / 3 | 8.70 / 5 | 7.56 / 5 | 25.22 / 1 |
| `soft_raw` | 7.60 / 4 | 10.91 / 2 | 11.50 / 2 | 10.31 / 2 | 12.16 / 4 |
| `soft_centered` | 7.81 / 6 | 11.22 / 2 | 12.32 / 2 | 10.62 / 3 | 12.14 / 3 |
| `soft_temperature` | 7.83 / 5 | 8.93 / 5 | 8.83 / 5 | 8.14 / 6 | 23.58 / 1 |
| `soft_platt` | 7.28 / 3 | 8.94 / 3 | 9.12 / 5 | 7.96 / 4 | 23.03 / 1 |
| `soft_isotonic` | 7.42 / 3 | 8.56 / 4 | 8.90 / 6 | 7.66 / 5 | 23.25 / 1 |
| `soft_components_platt` | 7.04 / 5 | 10.19 / 3 | 11.20 / 2 | 9.54 / 3 | 14.55 / 5 |
| `soft_roi_affine` | 7.84 / 6 | 9.96 / 3 | 9.58 / 3 | 9.41 / 4 | 15.58 / 4 |
| `raw_hybrid_half` | 6.93 / 5 | 7.94 / 6 | 8.67 / 4 | 7.42 / 7 | 20.01 / 1 |
| `raw_hybrid_mae` | 8.12 / 7 | 9.10 / 5 | 8.96 / 3 | 8.34 / 5 | 24.14 / 1 |
| `raw_hybrid_hits` | 8.52 / 5 | 10.36 / 4 | 10.30 / 2 | 9.68 / 4 | 22.91 / 3 |
| `platt_hybrid_half` | 7.96 / 6 | 7.43 / 6 | 7.96 / 5 | 7.15 / 5 | 26.21 / 0 |

### Pixel calibration and held-out area error

Brier and ECE are per-ROI aggregates. The table shows the focal pixel calibration alongside the uncalibrated probability map. Smaller values are better.

| Trial and route | Raw Brier | Platt Brier | Raw ECE | Platt ECE | Raw area MAE / hits | Platt area MAE / hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Helios NanoLab seed 17 / bse | 0.145 | 0.139 | 0.210 | 0.153 | 12.22 / 4 | 12.49 / 1 |
| Helios NanoLab seed 17 / se | 0.147 | 0.157 | 0.139 | 0.154 | 6.92 / 4 | 7.25 / 5 |
| Helios NanoLab seed 17 / dual | 0.128 | 0.119 | 0.178 | 0.126 | 7.60 / 4 | 7.28 / 3 |
| Helios NanoLab seed 41 / bse | 0.172 | 0.163 | 0.264 | 0.217 | 19.47 / 2 | 20.07 / 2 |
| Helios NanoLab seed 41 / se | 0.157 | 0.163 | 0.155 | 0.170 | 10.41 / 2 | 9.43 / 2 |
| Helios NanoLab seed 41 / dual | 0.139 | 0.125 | 0.193 | 0.144 | 10.91 / 2 | 8.94 / 3 |
| Helios NanoLab seed 73 / bse | 0.194 | 0.184 | 0.292 | 0.261 | 22.40 / 0 | 24.01 / 0 |
| Helios NanoLab seed 73 / se | 0.160 | 0.164 | 0.169 | 0.175 | 10.56 / 2 | 9.03 / 3 |
| Helios NanoLab seed 73 / dual | 0.144 | 0.127 | 0.208 | 0.142 | 11.50 / 2 | 9.12 / 5 |
| Zeiss Gemini seed 17 / bse | 0.200 | 0.225 | 0.213 | 0.243 | 18.20 / 1 | 23.19 / 0 |
| Zeiss Gemini seed 17 / se | 0.218 | 0.255 | 0.169 | 0.231 | 14.16 / 3 | 21.49 / 2 |
| Zeiss Gemini seed 17 / dual | 0.196 | 0.246 | 0.200 | 0.249 | 12.16 / 4 | 23.03 / 1 |

### Paired diagnosis on the primary Helios run

The paired analysis compares the same regions under the same images. Gains and losses count crossings of the 5 pp threshold. The complete file contains all methods and trials.

| ROI | Hard error | Raw soft error | Platt error | Hard/raw half-blend error |
| --- | ---: | ---: | ---: | ---: |
| AsCast_Detail_Nital | 21.98 | 21.90 | 20.96 | 21.94 |
| AsCast_Detail_Vilella | 4.92 | 1.92 | 6.33 | 3.42 |
| AsCast_Overview_Nital | 16.58 | 5.65 | 11.00 | 11.11 |
| AsCast_Overview_Vilella | 1.94 | 4.64 | 1.30 | 1.35 |
| Q980_0h_WC_Detail_Nital | 4.71 | 7.21 | 5.29 | 5.96 |
| Q980_0h_WC_Detail_Vilella | 22.36 | 5.36 | 15.76 | 13.86 |
| Q980_0h_WC_Overview_Nital | 0.85 | 14.77 | 5.90 | 7.81 |
| Q980_0h_WC_Overview_Vilella | 8.74 | 4.37 | 6.65 | 2.18 |
| Q980_9h_AC_Detail_Nital | 13.91 | 0.41 | 7.01 | 7.16 |
| Q980_9h_AC_Detail_Vilella | 1.07 | 12.53 | 6.81 | 6.80 |
| Q980_9h_AC_Overview_Nital | 4.88 | 6.64 | 0.02 | 0.88 |
| Q980_9h_AC_Overview_Vilella | 4.31 | 5.79 | 0.33 | 0.74 |

### Additional artefacts

[Per-region scores](../results/area-calibration-study/roi_results.csv) · [Paired threshold crossings](../results/area-calibration-study/paired_deltas.csv) · [Complete summary](../results/area-calibration-study/summary.csv) · [Calibrator parameters](../results/area-calibration-study/calibrators.json) · [Reliability bins](../results/area-calibration-study/reliability_bins.csv) · [Calibration specimen sensitivity](../results/area-calibration-study/calibration_group_sensitivity.csv) · [English comparison chart](../results/area-calibration-study/area-calibration.png)
