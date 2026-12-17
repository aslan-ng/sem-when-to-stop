# HCCI segmentation study

The experiment changes mask estimation. Each method returns an estimate for
all 12 challenge regions. For BSE it uses the first low-dwell image. For SE it
charges the first BSE and the extra SE image. Mean fraction error, count
within 5 percentage points, and mask IoU address different goals.

## What we varied

- **Random Forest** compares 48–72 trees, depths 9–22, 3–24 samples per leaf,
  two feature-subsampling settings, balanced class weighting, local
  normalization, and multiscale Laplacian and Hessian features. It includes
  single changes plus two combined recipes. The descriptor choices follow
  microscopy pixel-classification workflows in
  [Trainable Weka Segmentation](https://academic.oup.com/bioinformatics/article/33/15/2424/3092362)
  and [ilastik](https://ilastik.github.io/documentation/pixelclassification/pixelclassification).
- **MicroNet + U-Net** compares decoder learning rates of 0.0003, 0.001 and
  0.002, noise and contrast augmentation, an area-error term, and unfreezing
  the last encoder block at 0.00003 or 0.00005. It starts from the published
  MicroNet checkpoint. The area term penalizes bias in the mean predicted
  carbide probability per training patch. See the [MicroNet paper](https://www.nature.com/articles/s41524-022-00878-5)
  and [carbide U-Net experiment](https://arxiv.org/html/2511.11485v1).
- **Extra training data** add 12 low-dwell images per specimen per detector
  from the other instruments in the [HCCI archive](https://zenodo.org/records/21931379).
  They are drawn from the existing training specimens. Selection takes one
  available view per instrument and matching ROI metadata group, preferring
  the closest voltage to 10 kV. Each view is cropped with its own mask.
- **Mask threshold** tests 0.40, 0.50 and 0.60. Recipe definitions
  and the full settings grid are in [configs/segmentation-study.yaml](../configs/segmentation-study.yaml).
- **Blends** average per-pixel scores centered on each model's selected
  threshold. Compare equal model weights on each detector, equal detector
  weights, 75% SE detector weight, and a one-pixel Gaussian on the SE Forest
  and equal-weight SE blend. These combinations and weights are fixed in the
  comparison script.

## Specimen grouping

Each outer fold holds out one whole specimen for full-resolution scoring.
The inner loop exchanges the other two specimens as training and validation
groups. For speed, the inner loop evaluates every second pixel along each axis
and uses 48 optimizer steps for MicroNet. Each final MicroNet fit uses 96
steps. Two selectors rank candidates separately by (i) number of estimates
within 5 pp and (ii) fraction MAE. The other metric and mask IoU break ties.
Every outer fold also evaluates a fixed 0.50 reference and a predefined
multi-change recipe with an inner-selected threshold.

One inner training specimen and three outer specimens make the selections
sensitive to the sample. This study reuses the public benchmark previously
used by the team. Treat comparisons as exploratory until evaluated on new
physical specimens.

The outer/inner separation follows the principle described by
[Varma and Simon](https://link.springer.com/article/10.1186/1471-2105-7-91).

## Reproduce

Use the prepared challenge data and MicroNet weights described in the README.
Set `hcci_archive` to the verified original HCCI ZIP. Run each family into a new
directory, then compare the blends using those same outer predictions.

```sh
python experiments/run_segmentation_study.py --family forest \
  --archive "$hcci_archive" --out results/segmentation-study-forest
python experiments/run_segmentation_study.py --family micronet \
  --archive "$hcci_archive" --weights weights/resnet18_imagenet-micronet_weights.pth \
  --out results/segmentation-study-micronet
python experiments/compare_segmentation_ensembles.py \
  --forest results/segmentation-study-forest --micronet results/segmentation-study-micronet \
  --out results/segmentation-study-ensemble
```

Each family records the inner scores and selected settings per fold, outer
per-region scores, and the probability maps used by the blend experiment.

## Results on the 12 challenge regions

| Fixed acquisition and scoring rule | Inside 5 pp | Fraction MAE (pp) | Mask IoU |
| --- | ---: | ---: | ---: |
| SE · Forest reference | 5 | 10.27 | 0.436 |
| SE · Forest selected by MAE | 4 | 9.87 | 0.487 |
| SE · MicroNet selected by MAE | 4 | 8.57 | 0.508 |
| SE · equal blend of the MAE-selected models | 6 | 9.31 | 0.518 |
| BSE + SE · equal detector weights, MAE-selected models | 2 | 13.84 | 0.616 |
| BSE + SE · 75% SE detector weight, MAE-selected models | 7 | 8.85 | 0.585 |
| BSE only · MicroNet reference | 2 | 15.36 | 0.547 |
| BSE only · MicroNet selected by MAE | 2 | 13.37 | 0.593 |

The SE-only blend estimates the fraction from the SE image after charging for
both the initial BSE and the SE. Adding BSE scores to the blend therefore has
the same acquisition proxy cost as the Forest SE reference. The equal-detector
blend has higher mask IoU and much higher fraction error than the blend that
weights SE more heavily.

A separate SE-only check locked the settings selected with seed 17 and
refit the final models using seed 41. The Forest reference had 5/12 within
tolerance, 10.90 pp MAE and 0.421 IoU. The equal model blend had 5/12 within
tolerance, 9.20 pp MAE and 0.528 IoU. This checks fitting sensitivity on the
same specimens. The 75%-SE dual-view blend was evaluated with seed 17.
