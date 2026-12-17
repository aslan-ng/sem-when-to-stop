# SEM-STOP | Best results to date

**The 75% SE / 25% BSE blend had the most estimates within tolerance in the primary Helios run. Tuned MicroNet U-Net on SE had the lowest mean error in that same run.** Both used the acquisition budget that includes the second SE image.

## Which method led?

| Result | Method | MAE (pp) ↓ | Within 5 pp ↑ | Acquisition cost |
|---|---|---:|---:|---:|
| SE reference | Random Forest, low-dwell SE | 10.27 | 5/12 | 100% |
| Most within tolerance, seed 17 | Random Forest + MicroNet U-Net, with 75% SE and 25% BSE detector weights | 8.85 | **7/12** | 100% |
| Lowest MAE, seed 17 | Tuned MicroNet U-Net, SE | **8.57** | 4/12 | 100% |
| Best BSE-only MAE, seed 17 | Tuned MicroNet U-Net, BSE | **13.37** | 2/12 | 50% |
| Lower-cost exploratory result, seed 17 | Ridge policy trained to predict a gain in within-tolerance answers | 10.45 | 5/12 | 69.8% |

MAE is mean absolute carbide area-fraction error in percentage points. Cost is the dwell-based replay proxy, relative to always acquiring SE after BSE. The primary comparisons cover all 12 regions from three specimen-held-out folds. The lower-cost policy used five SE requests. Its matched random reference also averaged 5/12 within tolerance, with 11.11 pp MAE across two matching allocations.

## How we got there

1. **Reran the references.** Random Forest on SE reached 5/12 within tolerance and 10.27 pp MAE. BSE ridge regression reached 13.79 pp MAE and 2/12.
2. **Trained the mask model.** A frozen MicroNet encoder with a U-Net decoder reached 9.66 pp on SE and 3/12 within tolerance. We tuned nine Forest recipes and eight MicroNet recipes, using whole specimens for the inner training and validation split. The tuned SE U-Net went from 9.66 to 8.57 pp and from 3/12 to 4/12.
3. **Combined the models and detectors.** We averaged Forest and U-Net pixel scores after centering each on its selected mask threshold. The equal model blend on SE reached 9.31 pp and 6/12. Giving SE 75% of the detector weight and BSE 25% reached 8.85 pp and 7/12. Equal detector weights gave 13.84 pp and 2/12.
4. **Checked repeatability and transfer.** The 75%-SE blend reached **8.85, 7.66 and 8.33 pp** across seeds 17, 41 and 73, with **7, 6 and 5 of 12** within tolerance. It beat the same-seed Forest reference on MAE each time on Helios. On Zeiss Gemini, the blend reached **29.38 pp and 0/12**, so the Helios advantage did not transfer to that instrument check.
5. **Tested acquisition and abstention separately.** Selective SE requests reduced acquisition cost, but none of the tested rules retained the 7/12 count. Risk ranking after acquisition did not reliably improve error over randomly retaining the same number of answers.

[Full experiment handoff](experiment-report.md) · [Adaptive replay methods and results](adaptive-replay.md) · [Model-comparison CSV](../results/segmentation-study-comparison.csv)

## Figures

![Primary Helios comparison](../results/SEM-STOP-shareable-results-EN.png)

![Adaptive replay cost and coverage curves](../results/adaptive-policy-17/replay-curves.png)
