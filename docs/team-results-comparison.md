# SEM hackathon team results comparison

17 December 2026

The fixed two-view benchmark is the cleanest comparison across the four efforts. Everyone reports all 12 held-out regions after the same low-dwell BSE and low-dwell SE acquisitions. Elham's estimator and ours both reached about **8.85 pp MAE**, while our seed-17 blend produced **7/12** estimates within 5 pp and Elham's produced **4/12**. Aslan's fixed SE Forest reference produced **5/12** within tolerance at **10.27 pp**. Ramin's Extra Trees pipeline produced **2/12** within tolerance at **15.00 pp**.

## Fixed acquisition at full coverage

Every cell reports **area-fraction MAE in percentage points / regions within 5 pp**. The cost proxy is beam dwell time times crop pixels, averaged per region. The BSE and BSE + SE routes cost about 0.419 and 0.839 million dwell-pixel units, respectively. All four efforts use the same three specimen groups. The estimators, training inputs, and area readouts differ.

| Work | Short BSE only | Short BSE + short SE on every region | Two-view estimator |
| --- | ---: | ---: | --- |
| **Our experiment branch, seed 17** | **13.37 / 2 of 12** | **8.85 / 7 of 12** | Thresholded Random Forest and MicroNet U-Net blend, 75% SE |
| Ramin | 17.28 / 2 of 12 | 15.00 / 2 of 12 | Extra Trees pixel regression and soft area readout |
| Elham | 17.63 / 1 of 12 | 8.85 / 4 of 12 | View-specific histogram estimator and soft area readout from SE |
| Aslan, fixed controls from the original GitHub version | 13.79 / 2 of 12 | 10.27 / 5 of 12 | Random Forest thresholded mask from SE |

Elham's two-view MAE was 8.8473 pp and ours was 8.8535 pp, a difference of about 0.006 pp. The 5 pp count distinguishes the two results on these data. Our fixed seed-17 blend improved over Aslan's fixed SE baseline by 1.42 pp and two regions within tolerance at the same acquisition cost. This table uses the locked seed-17 result for our branch. Subsequent readout and seed-sensitivity studies are in [our research report](https://github.com/aslan-ng/sem-when-to-stop/blob/sem-estimator-comparison/docs/sem-stop-results.md).

## Adaptive acquisition and selective reporting

The policies have different action spaces and acceptance rules. Read the acquisition rules against their own matched random controls, and read accepted-only MAE with its coverage.

| Work and rule | Extra images | Mean dwell cost (M) | Full-coverage MAE (pp) | Matched random MAE (pp) | At the listed reporting rule |
| --- | ---: | ---: | ---: | ---: | --- |
| Our Ridge MAE Gain | 6 | 0.629 | 11.23 | 11.11 | At 75% coverage, 11.52 pp and 6/9 wrong, versus 10.93 pp for random acquisition with the same deferral rule |
| Ramin's Ridge Gain | 6 | 0.629 | 15.88 | 16.14 | At 75% coverage, 17.87 pp and 8/9 wrong, versus 16.98 pp for the random control |
| Elham's primary value of information | 6 | 0.629 | 16.96 | 16.13 | The optional 5 pp risk gate accepted 0/12 |
| Elham's exploratory training-prior value of information | 8 | 0.699 | 12.71 | 13.54 | The optional 5 pp risk gate accepted 0/12 |
| Aslan's Qwen 4B visual hybrid | 12 | 0.839 | 10.27 | Same fixed purchase plan | Accepted 2/12, with 9.90 pp conditional MAE and 1/2 wrong |

The six-image plans share a total cost. The matched random distributions also preserve each study's allocation constraints, so their sizes can differ. The exact random means compare each decision rule with random selection under its own estimator. They do not measure how a transferred rule would perform with another estimator. The teams' evidence supports using the second short view to improve measurement. It does not establish reliable automatic stopping on new specimens.

## Sources

- [Our model and replay report](https://github.com/aslan-ng/sem-when-to-stop/blob/sem-estimator-comparison/docs/sem-stop-results.md) and [acquisition protocol](https://github.com/aslan-ng/sem-when-to-stop/blob/sem-estimator-comparison/docs/adaptive-replay.md). The 75% row for our Ridge policy uses a replay of the saved predictions with one deferral in each specimen.
- Ramin Yazdani, *A second quick SEM image helps measure carbide, but model confidence does not say when to stop*, team brief and update dated 17 December 2026.
- [Elham's SEM-VOI repository](https://github.com/Lham13/sem-voi) and [saved results](https://github.com/Lham13/sem-voi/blob/main/results/summary.json).
- [Aslan's original v0.7.0 decision and control results](https://github.com/aslan-ng/sem-when-to-stop/blob/a0f2d05a7ea81af5b880532c10a4a69295b4ebbd/docs/decision-consistency.md#results-on-the-12-public-regions).
