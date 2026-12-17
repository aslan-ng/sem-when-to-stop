# SEM-STOP team results comparison

17 December 2026

The Random Forest + MicroNet U-Net blend gave the most measurements within 5
percentage points on the shared Helios benchmark. With BSE and SE on every
region, it reached **8.85 pp MAE and 7/12 within tolerance**, compared with
**15.00 pp and 2/12** for Ramin Yazdani's Extra Trees estimator. At the six-SE
budget, Ramin's Ridge Gain rule beat its random acquisition control by 0.26 pp.
That advantage disappeared when the policy deferred one region per specimen.

## Shared evaluation

Both teams scored 12 registered HCCI v1 regions from three specimens, holding
out one entire specimen at a time. Each specimen contributes four regions.
MAE measures absolute error in the estimated carbide area fraction, in
percentage points (pp). A reported result is within tolerance at an absolute
error of 5 pp or less. A reported result above 5 pp counts as a wrong stop.
Cost is the replayed beam dwell per pixel, averaged across all 12 regions,
including any deferred regions.

Ramin used hand-engineered pixel features with an Extra Trees regressor and a
soft area readout. Our short-BSE estimator uses a tuned MicroNet U-Net. After
SE is acquired, our estimator combines centered Random Forest and MicroNet
U-Net scores on each detector, with 25% BSE and 75% SE detector weight, then
measures the hard mask. Our seed-17 recipes include pretrained encoder
weights and, where selected, additional images from the training specimens.
The comparison matches inference images and cost. The training inputs and
mask readouts differ across systems.

## Estimation at full coverage

| Imaging plan | Cost (µs/pixel) | Ramin MAE ↓ | Ramin within 5 pp ↑ | Our MAE ↓ | Our within 5 pp ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short BSE only | 0.4 | 17.28 | 2/12 | **13.37** | 2/12 |
| Short BSE + SE on half, Ridge Gain | 0.6 | 15.88 | 2/12 | **11.23** | **3/12** |
| Short BSE + SE everywhere | 0.8 | 15.00 | 2/12 | **8.85** | **7/12** |

Adding SE improved 11/12 regions and all three specimen means for Ramin's
pipeline, with the within-tolerance count unchanged. Our two-view pipeline
improved 9/12 regions and all three specimen means. Across our three Helios
refits, the blend reached 8.85, 7.66 and 8.33 pp MAE with 7, 6 and 5 regions
within tolerance, respectively. All refits share the same specimens. The
separate Zeiss instrument check reached 29.38 pp and 0/12 within tolerance.

## Acquisition and deferral at equal cost

Each policy starts with short BSE and selects two of four regions per
specimen for SE, one per dwell-time group. The resulting 64 valid random
allocations use the same beam dwell. At 75% coverage, each pipeline defers its
highest predicted-risk region in each specimen and reports nine estimates.
The random acquisition control averages over the 64 allocations at each
coverage. It uses the same risk-based deferral at 75% coverage.

| Pipeline | Coverage | Ridge Gain MAE (pp) | Random allocation MAE (pp) | Gain minus random (pp) ↓ | Wrong stops, Gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ramin | 100% | 15.88 | 16.14 | **−0.26** | 10/12 |
| Ours | 100% | 11.23 | 11.11 | +0.12 | 9/12 |
| Ramin | 75% | 17.87 | 16.98 | +0.89 | 8/9 |
| Ours | 75% | 11.52 | 10.93 | +0.59 | 6/9 |

The retrospective best allocation at full coverage reached 15.71 pp in
Ramin's pipeline and 8.55 pp in ours. These values use the held-out answers to
score every possible allocation and provide benchmarks for the two fixed
estimators. The 64 allocations reuse the same 12 regions, so they quantify
the random control without adding independent observations.

The 75% result for our pipeline was recomputed from saved cross-fitted and
held-out predictions using one deferral per specimen. The original adaptive
replay report ranks all 12 regions together for its nine-region retention
result. To reproduce the matched variant, fit the saved per-state Ridge risk
models with `alpha=10` on each outer fold's eight cross-fitted rows. For each
allocation, select the BSE or dual-view risk score for each region according
to the acquired images. Within each specimen, retain the three lowest scores
and evaluate the nine estimates. Average those results over all 64 matched
allocations for the random control.

## What the evidence supports

The two-view blend is the strongest tested full-coverage estimator on this
Helios benchmark for the 5 pp objective. Extra Trees provides a separately
implemented baseline for the value of the second short image. Improving
fraction measurement and deciding when to stop are distinct tasks. Neither
Ridge Gain result establishes reliable automatic stopping, and the three
specimens and Zeiss result limit claims about transfer.

## Sources and reproduction

- Ramin Yazdani's team update and report, *A second quick SEM image helps
  measure carbide, but model confidence does not say when to stop*,
  17 December 2026. Figures here use his reported results.
- [Our model training and evaluation](experiment-report.md)
- [Our adaptive replay protocol and commands](adaptive-replay.md)
- [Our replay evaluator](../src/sem_stop/adaptive_policy.py) and
  [policy runner](../experiments/run_adaptive_policy.py)
- [HCCI v1 dataset on Zenodo](https://doi.org/10.5281/zenodo.21931379)
