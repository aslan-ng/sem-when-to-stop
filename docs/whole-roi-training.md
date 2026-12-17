# SEM-STOP whole-region U-Net supervision

## Question

Does training against the area fraction of a complete SEM region improve both
mean absolute fraction error and the number of cases within 5 percentage
points? This experiment follows the [area readout study](area-calibration.md).
All arms report all 12 held-out regions at the same acquisition cost.

## Research basis

- [Kervadec et al.](https://arxiv.org/abs/1805.04628) show how global region
  size constraints can enter segmentation training as differentiable
  penalties. Here the exact reference size is known for each training ROI.
- [The hidden region-size biases of segmentation losses](https://arxiv.org/abs/2104.08717)
  and [the volumetric bias of soft Dice](https://arxiv.org/abs/2211.04161)
  motivate measuring whole-region fraction error separately from pixel
  overlap and including a pixel-loss-only control.
- [Varma and Simon](https://link.springer.com/article/10.1186/1471-2105-7-91)
  motivate keeping held-out groups out of model selection. We keep the
  previous fold-specific model recipes and thresholds fixed and score
  on whole held-out specimens.

## Fixed architecture and measurements

We refit the locked previous models inside each original specimen fold. We
then freeze the earlier U-Net layers and all other estimators and update the
**last SE U-Net decoder block's GroupNorm affine parameters and its mask
classifier**. This changes 25 parameters. There is no new patch sampling
during this phase. Each update receives one complete registered 1024 × 1024
training ROI. The final normalized decoder features are cached with a
bilinear halo to reproduce the original tiled predictor. The runner compares
the reconstructed warm start to the original U-Net forward pass for
every crop before training.

All four training arms use 32 updates, one full ROI per update, four passes over
the eight training regions, and the same seeded order, AdamW settings, and
starting weights. A pixel objective uses BCE plus soft Dice on the SE U-Net
probabilities and reference mask. BSE, the pixel Forests, detector weights
(25% BSE and 75% SE), and mask thresholds are fixed.

The area objective is measured on the **combined estimator**. It first
forms the deployed pixel margin M. A sigmoid of M / 0.05 approximates the
binary step, and averaging that soft mask over all ROI pixels gives the
differentiable fraction. Let e be the absolute difference between that
fraction and the reference fraction, both on the 0–1 scale.

| Arm | Objective |
| --- | --- |
| Locked comparison | Original probabilities and hard threshold |
| Pixel only | BCE + Dice |
| ROI MAE | Pixel objective + 4 × e |
| ROI excess above 5 pp | Pixel objective + 4 × max(e − 0.05, 0) |
| Both ROI terms | Pixel objective + 4 × e + 4 × max(e − 0.05, 0) |

The excess term is zero inside tolerance and grows linearly with the excess.
It is applied to the smooth training proxy. Final metrics use the unchanged
**hard threshold**. This tests each term separately and also tests whether
they work together. Report dual-view results as the primary endpoint and
report the SE U-Net alone as a secondary diagnosis.

We use Helios seeds 17, 41 and 73, plus the same specimen-held-out Zeiss
stress test with seed 17 and Zeiss refit images excluded. These seeds share
the same physical specimens. The Zeiss test changes the instrument within
the same material groups.

## Reproduce

From the repository root, use the prepared challenge data, locked tuning
selections, verified HCCI ZIP and MicroNet weights described in the
[experiment handoff](experiment-report.md).

```sh
python experiments/run_whole_roi.py --seed 17 --threads 4 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/whole-roi-helios-17-t4
python experiments/run_whole_roi.py --seed 41 --threads 3 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/whole-roi-helios-41
python experiments/run_whole_roi.py --seed 73 --threads 3 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/whole-roi-helios-73
python experiments/run_whole_roi.py --zeiss --seed 17 --threads 2 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/whole-roi-zeiss-17
mkdir -p results/whole-roi-comparison
python scripts/plot_whole_roi.py results/whole-roi-comparison/whole-roi.png \
  results/whole-roi-helios-17-t4 results/whole-roi-helios-41 results/whole-roi-helios-73
```

Each run saves locked and adapted results per region, summary metrics,
the training trajectory and fold-specific adapted parameters.
The recorded CPU thread count is needed to reproduce the locked U-Net fit.
Using three threads in the first Helios seed 17 run moved one ROI across
the 5 pp cutoff. The report uses the four-thread rerun and checks the locked
error of each ROI against the previous study.

## Results

Each cell gives **MAE in pp / number within 5 pp** out of 12. The three seeds repeat training on the same held-out specimen groups.

The locked two-view estimator has the lowest held-out Helios MAE in all
three runs and has the highest or joint-highest within-tolerance count.
Adding both penalties improves MAE by 0.16–0.29 pp over continued pixel-only
training across the three Helios seeds. The count changes by 0, −1 and +1,
respectively. The isolated 5 pp term leaves the count unchanged relative
to pixel-only training in all four runs. On Zeiss, both penalties reduce
the locked MAE from 29.38 to 29.26 pp, with zero regions within tolerance.

In the standalone SE U-Net, both penalties improve both held-out metrics in
Helios seeds 41 and 73 compared with the locked U-Net. Both metrics worsen
in seed 17. Improvements in the standalone readout only reach the combined
estimator when they move the weighted score across its fixed mask threshold.
The experiment tests one optimizer and schedule for the final 25 parameters.
All locked two-view errors match the preceding study exactly, ROI by ROI.

### Primary two-view measurement

| Training arm | Helios seed 17 | Helios seed 41 | Helios seed 73 | Zeiss seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Locked reference | 8.85 / 7 | 7.66 / 6 | 8.33 / 5 | 29.38 / 0 |
| Pixel loss only | 9.17 / 6 | 8.48 / 6 | 8.92 / 4 | 29.46 / 0 |
| Whole-ROI MAE | 8.89 / 6 | 8.33 / 5 | 8.86 / 5 | 29.30 / 0 |
| Excess above 5 pp | 9.09 / 6 | 8.43 / 6 | 8.83 / 4 | 29.39 / 0 |
| Both ROI penalties | 8.88 / 6 | 8.23 / 5 | 8.76 / 5 | 29.26 / 0 |

### Effect of adding the ROI terms to continued pixel training

Each cell gives **change in two-view MAE in pp / change in count within 5 pp** against pixel-only training. A lower error and a higher count are improvements.

| Training arm | Helios seed 17 | Helios seed 41 | Helios seed 73 | Zeiss seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Whole-ROI MAE | -0.28 / +0 | -0.16 / -1 | -0.06 / +1 | -0.16 / +0 |
| Excess above 5 pp | -0.07 / +0 | -0.06 / +0 | -0.09 / +0 | -0.07 / +0 |
| Both ROI penalties | -0.29 / +0 | -0.25 / -1 | -0.16 / +1 | -0.20 / +0 |

### Secondary SE U-Net readout

| Training arm | Helios seed 17 | Helios seed 41 | Helios seed 73 | Zeiss seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Locked reference | 8.57 / 4 | 12.57 / 4 | 31.62 / 2 | 21.82 / 1 |
| Pixel loss only | 11.08 / 3 | 8.64 / 4 | 11.37 / 2 | 23.27 / 0 |
| Whole-ROI MAE | 10.86 / 3 | 7.46 / 4 | 10.73 / 3 | 22.68 / 0 |
| Excess above 5 pp | 11.20 / 3 | 7.98 / 4 | 11.36 / 2 | 23.01 / 0 |
| Both ROI penalties | 10.89 / 3 | 7.08 / 5 | 10.86 / 4 | 22.52 / 0 |

### Paired changes versus the locked two-view estimator

Each cell gives **newly within tolerance / no longer within tolerance**.

| Arm | Helios seed 17 | Helios seed 41 | Helios seed 73 | Zeiss seed 17 |
| --- | ---: | ---: | ---: | ---: |
| Pixel loss only | 0 / 1 | 1 / 1 | 1 / 2 | 0 / 0 |
| Whole-ROI MAE | 0 / 1 | 0 / 1 | 1 / 1 | 0 / 0 |
| Excess above 5 pp | 0 / 1 | 1 / 1 | 1 / 2 | 0 / 0 |
| Both ROI penalties | 0 / 1 | 0 / 1 | 1 / 1 | 0 / 0 |

### Full-region training progression

Helios seed 17. First and final pass means use the same eight training ROIs in each fold. An active case has a soft area error above the tolerance.

| Arm | First pass area MAE | Last pass area MAE | First pass active /24 | Last pass active /24 |
| --- | ---: | ---: | ---: | ---: |
| Pixel loss only | 3.42 | 3.53 | 5 | 4 |
| Whole-ROI MAE | 3.47 | 3.41 | 5 | 4 |
| Excess above 5 pp | 3.41 | 3.45 | 5 | 4 |
| Both ROI penalties | 3.47 | 3.36 | 5 | 5 |

[All result summaries](../results/whole-roi-comparison/summary.csv) · [Paired region deltas](../results/whole-roi-comparison/paired_deltas.csv) · [English comparison chart](../results/whole-roi-comparison/whole-roi.png)

- helios-17-t4 · [Per-region results](../results/whole-roi-helios-17-t4/roi_results.csv) · [Training trace](../results/whole-roi-helios-17-t4/training_trace.csv)
- helios-41 · [Per-region results](../results/whole-roi-helios-41/roi_results.csv) · [Training trace](../results/whole-roi-helios-41/training_trace.csv)
- helios-73 · [Per-region results](../results/whole-roi-helios-73/roi_results.csv) · [Training trace](../results/whole-roi-helios-73/training_trace.csv)
- zeiss-17 · [Per-region results](../results/whole-roi-zeiss-17/roi_results.csv) · [Training trace](../results/whole-roi-zeiss-17/training_trace.csv)
