# SEM-STOP experiment handoff

**Recorded 17 December 2026.** This report covers experiments executed in this workspace after cloning `aslan-ng/sem-when-to-stop` at `9dfb8eb`. It includes upstream controls and low-dwell baselines that we actually reran, plus our model training, tuning, and blend evaluations. The Qwen and agent experiments inherited in the repository are outside this run ledger.

## Results to carry forward

- **Best observed count within 5 pp:** the MAE-selected Forest + MicroNet blend, using **75% SE and 25% BSE**, had **7/12** within tolerance, **8.85 pp MAE**, and **0.585 IoU**. The rerun Forest SE reference had **5/12**, **10.27 pp**, and **0.436 IoU**. Both used the same dwell-based acquisition cost in replay.
- **Lowest observed MAE with SE acquired:** the tuned MicroNet U-Net on SE alone had **8.57 pp MAE** and **4/12** within tolerance. The lowest mean error and highest count within tolerance came from different methods.
- **Best observed BSE-only MAE:** the MAE-selected MicroNet U-Net reached **13.37 pp** and **2/12** within tolerance, versus **13.79 pp** and **2/12** for direct BSE ridge regression.
- **Training-seed sensitivity:** the equal Forest + MicroNet blend on **SE alone** reduced MAE relative to the Forest reference with seeds 17 and 41. Its within-tolerance count was **6/12** at seed 17 and **5/12** at seed 41. The **75%-SE two-view blend** was evaluated at seed 17.
- **For the next agent:** read the fold selections and the existing per-region scores before running another grid. The current record concerns fixed-view measurement and mask estimation. Treat the observed winners as candidates for new-specimen validation.

[Shareable English results graphic](../results/SEM-STOP-shareable-results-EN.png) · [Combined study CSV](../results/segmentation-study-comparison.csv)

The subsequent [adaptive replay report](adaptive-replay.md) records the
locked-estimator seed checks, Zeiss transfer, acquisition rules and abstention
experiments.
The [area calibration study](area-calibration.md) compares hard mask area and
calibrated probability readouts with the same acquisition and locked estimators.
The [whole-region training study](whole-roi-training.md) records the U-Net
supervision experiments with separate area-error and above-tolerance penalties.

## Data and evaluation

The [HCCI Zenodo record](https://zenodo.org/records/21931379) provides a 4.30 GB archive. We verified the archive with the published MD5 `ecd4e3bf92ebdf75b201f2ebd1b3e7ee`. Its spreadsheet has 777 entries and the ZIP contains 774 paired images and masks. The three `Sample` groups in the available pairs are AsCast (260), Q980_0h_WC (258), and Q980_9h_AC (256).

The [challenge manifest](../data/selection.csv) defines 12 registered regions, four per specimen, with four acquisitions per region. We extracted the official 48 views and scored identical 1024 × 1024 center crops. Each of three outer folds held out all regions from one specimen. For the extended-data recipes, the ZIP supplied 12 additional low-dwell images per specimen per detector from other microscopes. Each final training fold could use 24 of those additional images for its detector, all from its two training specimens. The scored 12 regions stayed the same.

An estimate is **within tolerance** if its absolute carbide area-fraction error is at most 5 percentage points (pp). MAE averages absolute error within each specimen and then across specimens. IoU measures mask overlap. Coverage counts reported estimates, including ones whose errors exceed tolerance. BSE-only costs approximately **419,430** dwell-proxy units per region on average. Acquiring SE after the initial BSE costs approximately **838,861**. The proxy uses dwell time multiplied by pixel count.

[Prepared dataset specification](../data/README.md) · [Challenge evaluation protocol](evaluation.md) · [Preview of all 12 regions](../results/dataset-all-12.png)


## Round 1 — rerun the challenge controls

The fitted-threshold and Otsu runners used seed 17, a 50% upgrade budget, and a 5 pp tolerance. MAE in the abstention row is conditional on the estimates that were reported. The reproduced fitted and Otsu learned gates both had higher MAE than their budget-matched random reference.

| Policy | Fitted MAE | Fitted within/reported | Fitted coverage | Otsu MAE | Otsu within/reported | Otsu coverage |
| --- | --- | --- | --- | --- | --- | --- |
| always_high | 20.97 | 2/12 | 12/12 | 14.41 | 4/12 | 12/12 |
| always_low | 20.06 | 3/12 | 12/12 | 15.67 | 3/12 | 12/12 |
| quality_gate | 22.35 | 1/12 | 12/12 | 15.09 | 3/12 | 12/12 |
| quality_gate_abstain | 50.90 | 0/1 | 1/12 | 35.33 | 0/4 | 4/12 |
| random_upgrade | 19.48 | 4/12 | 12/12 | 14.43 | 5/12 | 12/12 |
| training_mean | 14.26 | 0/12 | 12/12 | 14.26 | 0/12 | 12/12 |

[Run metadata](../results/hcci-20261217T082303Z-88caaa4c/run.json) · [Fitted per region](../results/hcci-20261217T082303Z-88caaa4c/fitted/roi_results.csv) · [Otsu per region](../results/hcci-20261217T082303Z-88caaa4c/otsu/roi_results.csv)

## Round 2 — fixed-view baselines and first MicroNet fit

We reran low-dwell Forest and direct ridge baselines for BSE, SE, and paired BSE+SE. Forest `hard` is the area of the thresholded mask, `soft` averages pixel probabilities, and `ridge` predicts the fraction directly. The first MicroNet run trained a U-Net decoder with a frozen ImageNet-to-MicroNet ResNet-18 encoder, independently on BSE and SE. It used 96 optimizer steps, decoder LR 0.001, AdamW, BCE + Dice, flips and 90° rotations, a 0.50 mask threshold, and seed 17.

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| `bse_hard` | 17.79 | 1/12 | 0.561 |
| `bse_ridge` | 13.79 | 2/12 | — |
| `bse_soft` | 17.23 | 1/12 | — |
| `fused_hard` | 15.87 | 3/12 | 0.588 |
| `fused_ridge` | 11.83 | 2/12 | — |
| `fused_soft` | 14.35 | 2/12 | — |
| `se_hard` | 10.27 | 5/12 | 0.436 |
| `se_ridge` | 11.25 | 3/12 | — |
| `se_soft` | 10.60 | 3/12 | — |
| `training_mean` | 14.26 | 0/12 | — |

[Settings](../results/hcci-v0.4.0-fusion-4195c162/settings.json) · [Per-region results](../results/hcci-v0.4.0-fusion-4195c162/roi_results.csv) · [Per-specimen summary](../results/hcci-v0.4.0-fusion-4195c162/summary.json)

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| `micronet_bse_low` | 15.36 | 2/12 | 0.547 |
| `micronet_se_low` | 9.66 | 3/12 | 0.499 |

[Settings](../results/hcci-micronet-4e833e21/settings.json) · [Per-region results](../results/hcci-micronet-4e833e21/roi_results.csv) · [Per-specimen summary](../results/hcci-micronet-4e833e21/summary.json)

The first MicroNet SE model improved MAE and IoU versus the Forest SE mask, but its within-tolerance count fell from 5 to 3. This motivated keeping both objectives in the later study.

## Round 3 — grouped hyperparameter screening and full-resolution evaluation

The inner loop exchanged the two training specimens and ranked recipes by either **within-tolerance count, then MAE, then IoU** or **MAE, then within-tolerance count, then IoU**. Inner scoring sampled every second pixel along both axes. MicroNet used 48 optimizer steps for inner screening and 96 for each final refit. Each selected setting was refit on both training specimens before evaluating the outer specimen at full resolution. The reference used its original recipe at threshold 0.50.

Definitions of the tested recipes follow. Listed options override the reference recipe. All recipes were screened at thresholds **0.40, 0.50, and 0.60**, separately on **BSE and SE**.

**Random Forest reference.** 48 trees, depth 14, minimum leaf 8, square-root feature subsampling, 8,192 pixels per challenge ROI, Gaussian scales 1/4/16. Base features were normalized intensity, local mean, residual, local variability, and gradient. Extra views use up to 4,096 sampled pixels per image. The texture recipe adds multiscale Laplacian and Hessian terms. The local-contrast recipe adds locally normalized intensity.

| Recipe | Overrides tested |
| --- | --- |
| `baseline` | Reference settings |
| `regularized` | `trees=64`, `depth=9`, `min_leaf=24` |
| `deeper` | `trees=72`, `depth=22`, `min_leaf=3`, `max_features=0.5` |
| `balanced` | `class_weight=balanced_subsample` |
| `texture` | `texture=True` |
| `local_contrast` | `local_contrast=True` |
| `texture_regularized` | `trees=64`, `depth=11`, `min_leaf=16`, `texture=True`, `local_contrast=True` |
| `extra_views` | `extra_views=True` |
| `extra_texture` | `extra_views=True`, `trees=64`, `depth=11`, `min_leaf=16`, `texture=True`, `local_contrast=True` |

**MicroNet reference.** The same encoder and decoder recipe as round 2. Photometric augmentation adds contrast, offset, and noise perturbations. The area-loss term penalizes patch-level error in the mean carbide probability. The encoder learning rate applies only to ResNet `layer4` when unfrozen.

| Recipe | Overrides tested |
| --- | --- |
| `baseline` | Reference settings |
| `lower_lr` | `learning_rate=0.0003` |
| `higher_lr` | `learning_rate=0.002` |
| `area_loss` | `area_weight=1.0` |
| `augmented` | `photometric=True` |
| `finetune_layer4` | `encoder_lr=5e-05`, `learning_rate=0.0005` |
| `combined` | `encoder_lr=3e-05`, `learning_rate=0.0005`, `photometric=True`, `area_weight=1.0` |
| `extra_views` | `extra_views=True`, `photometric=True` |

### Full-resolution outer results

Each listed policy reports a fraction for every region. `hits` and `mae` identify the inner tuning objective. `combined` is a predefined package of simultaneous changes with an inner-selected threshold. The **RF combined** policy uses `extra_texture`. The **MicroNet combined** policy uses `combined`.

**bse_low**

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| `forest_reference_bse_low` | 17.79 | 1/12 | 0.561 |
| `forest_hits_bse_low` | 18.27 | 1/12 | 0.554 |
| `forest_mae_bse_low` | 18.27 | 1/12 | 0.554 |
| `forest_combined_bse_low` | 17.56 | 1/12 | 0.561 |
| `micronet_reference_bse_low` | 15.36 | 2/12 | 0.547 |
| `micronet_hits_bse_low` | 14.92 | 0/12 | 0.534 |
| `micronet_mae_bse_low` | 13.37 | 2/12 | 0.593 |
| `micronet_combined_bse_low` | 13.89 | 1/12 | 0.557 |

**se_low**

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| `forest_reference_se_low` | 10.27 | 5/12 | 0.436 |
| `forest_hits_se_low` | 10.33 | 2/12 | 0.472 |
| `forest_mae_se_low` | 9.87 | 4/12 | 0.487 |
| `forest_combined_se_low` | 10.33 | 2/12 | 0.472 |
| `micronet_reference_se_low` | 9.66 | 3/12 | 0.499 |
| `micronet_hits_se_low` | 8.57 | 4/12 | 0.508 |
| `micronet_mae_se_low` | 8.57 | 4/12 | 0.508 |
| `micronet_combined_se_low` | 12.26 | 2/12 | 0.515 |

### Fold selections

Each cell gives the recipe and mask threshold. Read these selections before attempting a repeat. The winning recipe can differ among held-out specimens.

| Family | View | Outer specimen | Selected by count | Selected by MAE | Combined recipe |
| --- | --- | --- | --- | --- | --- |
| forest | bse_low | AsCast | `extra_texture` / 0.60 | `extra_texture` / 0.60 | `extra_texture` / 0.60 |
| forest | bse_low | Q980_0h_WC | `regularized` / 0.50 | `regularized` / 0.50 | `extra_texture` / 0.40 |
| forest | bse_low | Q980_9h_AC | `extra_texture` / 0.60 | `extra_texture` / 0.60 | `extra_texture` / 0.60 |
| forest | se_low | AsCast | `extra_texture` / 0.40 | `extra_texture` / 0.40 | `extra_texture` / 0.40 |
| forest | se_low | Q980_0h_WC | `extra_texture` / 0.50 | `extra_views` / 0.50 | `extra_texture` / 0.50 |
| forest | se_low | Q980_9h_AC | `extra_texture` / 0.50 | `extra_views` / 0.40 | `extra_texture` / 0.50 |
| micronet | bse_low | AsCast | `extra_views` / 0.50 | `extra_views` / 0.50 | `combined` / 0.40 |
| micronet | bse_low | Q980_0h_WC | `lower_lr` / 0.50 | `finetune_layer4` / 0.50 | `combined` / 0.50 |
| micronet | bse_low | Q980_9h_AC | `augmented` / 0.60 | `baseline` / 0.60 | `combined` / 0.60 |
| micronet | se_low | AsCast | `extra_views` / 0.50 | `extra_views` / 0.50 | `combined` / 0.50 |
| micronet | se_low | Q980_0h_WC | `combined` / 0.40 | `combined` / 0.40 | `combined` / 0.40 |
| micronet | se_low | Q980_9h_AC | `higher_lr` / 0.60 | `higher_lr` / 0.60 | `combined` / 0.40 |

### Inner screening outcomes for every recipe and threshold

Cells show **within-tolerance count out of 24 / mean MAE in pp**. They aggregate three inner decision contexts of eight validation regions each. The same 12 physical regions recur across contexts. These numbers summarize the search and are separate from the outer performance tables above.

**forest · bse_low**

| Recipe | Threshold 0.40 | Threshold 0.50 | Threshold 0.60 |
| --- | --- | --- | --- |
| `baseline` | 5/24 · 19.31 | 8/24 · 17.59 | 6/24 · 16.41 |
| `regularized` | 5/24 · 19.29 | 8/24 · 17.59 | 6/24 · 16.28 |
| `deeper` | 5/24 · 19.69 | 7/24 · 17.88 | 6/24 · 16.59 |
| `balanced` | 5/24 · 20.96 | 5/24 · 19.16 | 6/24 · 17.34 |
| `texture` | 6/24 · 19.39 | 7/24 · 17.86 | 5/24 · 16.67 |
| `local_contrast` | 5/24 · 19.31 | 8/24 · 17.63 | 6/24 · 16.42 |
| `texture_regularized` | 6/24 · 19.11 | 7/24 · 17.58 | 5/24 · 16.59 |
| `extra_views` | 6/24 · 16.64 | 5/24 · 14.86 | 5/24 · 14.27 |
| `extra_texture` | 6/24 · 16.25 | 6/24 · 14.42 | 6/24 · 14.03 |

**forest · se_low**

| Recipe | Threshold 0.40 | Threshold 0.50 | Threshold 0.60 |
| --- | --- | --- | --- |
| `baseline` | 5/24 · 12.56 | 6/24 · 12.11 | 8/24 · 12.81 |
| `regularized` | 6/24 · 12.59 | 7/24 · 12.22 | 9/24 · 13.27 |
| `deeper` | 5/24 · 13.40 | 5/24 · 12.28 | 7/24 · 12.26 |
| `balanced` | 3/24 · 13.86 | 4/24 · 12.15 | 7/24 · 11.71 |
| `texture` | 6/24 · 11.94 | 5/24 · 12.00 | 8/24 · 12.95 |
| `local_contrast` | 5/24 · 12.72 | 7/24 · 12.12 | 7/24 · 12.79 |
| `texture_regularized` | 6/24 · 11.77 | 7/24 · 11.96 | 9/24 · 13.17 |
| `extra_views` | 6/24 · 9.87 | 9/24 · 9.49 | 6/24 · 12.02 |
| `extra_texture` | 5/24 · 9.47 | 11/24 · 9.56 | 6/24 · 12.44 |

**micronet · bse_low**

| Recipe | Threshold 0.40 | Threshold 0.50 | Threshold 0.60 |
| --- | --- | --- | --- |
| `baseline` | 6/24 · 15.61 | 4/24 · 14.13 | 5/24 · 17.35 |
| `lower_lr` | 6/24 · 18.79 | 5/24 · 15.96 | 5/24 · 15.93 |
| `higher_lr` | 4/24 · 16.42 | 5/24 · 13.86 | 5/24 · 16.94 |
| `area_loss` | 5/24 · 16.08 | 4/24 · 15.59 | 3/24 · 19.60 |
| `augmented` | 4/24 · 16.54 | 5/24 · 14.85 | 7/24 · 15.70 |
| `finetune_layer4` | 5/24 · 17.07 | 4/24 · 15.15 | 6/24 · 16.15 |
| `combined` | 4/24 · 19.90 | 5/24 · 16.81 | 3/24 · 20.83 |
| `extra_views` | 8/24 · 21.99 | 6/24 · 18.39 | 2/24 · 21.38 |

**micronet · se_low**

| Recipe | Threshold 0.40 | Threshold 0.50 | Threshold 0.60 |
| --- | --- | --- | --- |
| `baseline` | 8/24 · 12.86 | 5/24 · 13.79 | 6/24 · 17.43 |
| `lower_lr` | 6/24 · 13.09 | 6/24 · 13.43 | 4/24 · 19.55 |
| `higher_lr` | 9/24 · 12.44 | 5/24 · 14.41 | 8/24 · 16.84 |
| `area_loss` | 7/24 · 13.36 | 8/24 · 12.87 | 1/24 · 26.80 |
| `augmented` | 7/24 · 12.75 | 5/24 · 13.29 | 5/24 · 17.35 |
| `finetune_layer4` | 7/24 · 12.00 | 6/24 · 12.84 | 6/24 · 17.43 |
| `combined` | 9/24 · 11.14 | 3/24 · 16.96 | 5/24 · 21.68 |
| `extra_views` | 4/24 · 22.63 | 7/24 · 10.54 | 5/24 · 18.62 |

Forest artifacts · [Outer scores](../results/segmentation-study-forest/roi_results.csv) · [BSE selections and inner scores](../results/segmentation-study-forest/bse_low_selection.json) · [SE selections and inner scores](../results/segmentation-study-forest/se_low_selection.json) · [Settings](../results/segmentation-study-forest/settings.json)

Micronet artifacts · [Outer scores](../results/segmentation-study-micronet/roi_results.csv) · [BSE selections and inner scores](../results/segmentation-study-micronet/bse_low_selection.json) · [SE selections and inner scores](../results/segmentation-study-micronet/se_low_selection.json) · [Settings](../results/segmentation-study-micronet/settings.json)

## Round 4 — fixed blends and SE postprocessing

We combined held-out probability maps after subtracting each model's selected mask threshold. A mean centered score at or above zero marks carbide. The same-view blend gives Forest and MicroNet equal weight. The two-view blend combines the already-blended BSE and SE scores at equal weights or at 25% BSE and 75% SE. The two smoothing arms apply a one-pixel Gaussian on the centered SE score. The thresholds come from inner selection. The blend weights and smoothing scale were fixed in the script.

`hits` and `mae` in the blend ID identify the inner selector used for the component models. BSE-only cost applies to `same_bse`. Every other blend row uses the acquisition budget that includes SE.

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| `blend_hits_dual_equal` | 14.38 | 2/12 | 0.596 |
| `blend_hits_dual_se75` | 9.04 | 5/12 | 0.574 |
| `blend_hits_rf_se_smooth` | 10.42 | 2/12 | 0.473 |
| `blend_hits_same_bse` | 17.20 | 1/12 | 0.557 |
| `blend_hits_same_se` | 9.68 | 6/12 | 0.505 |
| `blend_hits_se_blend_smooth` | 9.69 | 6/12 | 0.507 |
| `blend_mae_dual_equal` | 13.84 | 2/12 | 0.616 |
| `blend_mae_dual_se75` | 8.85 | 7/12 | 0.585 |
| `blend_mae_rf_se_smooth` | 9.90 | 4/12 | 0.489 |
| `blend_mae_same_bse` | 16.63 | 1/12 | 0.572 |
| `blend_mae_same_se` | 9.31 | 6/12 | 0.518 |
| `blend_mae_se_blend_smooth` | 9.36 | 6/12 | 0.520 |

**Leading count-based blend by held-out specimen.**

| Specimen | Forest SE MAE | Forest SE within | 75%-SE blend MAE | 75%-SE blend within | Blend IoU |
| --- | --- | --- | --- | --- | --- |
| AsCast | 12.98 | 1/4 | 11.35 | 2/4 | 0.499 |
| Q980_0h_WC | 12.67 | 1/4 | 9.16 | 2/4 | 0.584 |
| Q980_9h_AC | 5.18 | 3/4 | 6.04 | 3/4 | 0.673 |

[Per-region results](../results/segmentation-study-ensemble/roi_results.csv) · [Per-specimen summary](../results/segmentation-study-ensemble/summary.json)

## Round 5 — refit the SE-only blend with seed 41

We reused the **seed 17 fold-specific MAE selections and mask thresholds** for SE Forest and MicroNet. We refit the final component models with **seed 41**, using the same two training specimens for each fold and the same additional training views when selected. The seed 41 Forest SE reference was refit with its original configuration. The blend remained 50/50 across the two centered SE model scores.

| Policy | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| Forest SE reference | 10.90 | 5/12 | 0.421 |
| Selected Forest SE | 10.71 | 4/12 | 0.487 |
| Selected MicroNet SE | 12.57 | 4/12 | 0.475 |
| Equal SE model blend | 9.20 | 5/12 | 0.528 |

[Seed 41 per-region results and locked recipes](../results/segmentation-study-seed41/roi_results.csv)

## Run evidence and reproduction

- The workspace used Python 3.13.9, PyTorch 2.15.0, torchvision 0.29.2, and scikit-learn 1.10.0. All model fits were on CPU.
- The [ImageNet-to-MicroNet ResNet-18 encoder](https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/tree/bed9ea4) was checksum-verified. SHA-256 `f9ba47f142a81585f8980bd08c85da807f46dcf2db449c439954adbeb44ba82d`.
- The repository test suite reported **73 passed and 14 skipped**. We checked unique region counts, recorded error recomputation, tolerance counts and metric agreement with the saved summaries.
- Generated data, weights, masks, and run logs live under ignored folders. The tables above carry the main results when this Markdown file is passed around on its own.
- These results use three physical specimen groups and a public benchmark used during prior development. The second seed checks fit sensitivity on those same groups. An independent set of physical specimens would measure transfer beyond this benchmark.

Run from the repository root with the verified archive and the same checkpoint. Use new output directory names for a repeat. See [dataset preparation](../README.md#prepare-the-public-hcci-data), [model training](../README.md#train-carbide-masks-with-micronet), and [full study commands](segmentation-study.md#reproduce).

| Run | Entry point or procedure |
| --- | --- |
| Prepare the challenge data | `python scripts/download_data.py --archive "$hcci_archive"` |
| Fitted and Otsu controls | `python experiments/run_baselines.py` |
| Low-dwell baselines | `python experiments/run_fusion.py` |
| Initial MicroNet fit | `python experiments/run_micronet.py --weights "$micronet_weights"` |
| Grouped tuning | `python experiments/run_segmentation_study.py`, once per family |
| Fixed ensembles | `python experiments/compare_segmentation_ensembles.py` |
| Seed 41 sensitivity | Read the seed 17 `se_low_selection.json` files, keep the MAE recipes and thresholds fixed, refit on the same two groups with seed 41, and average the two centered SE maps |

[Forest and MicroNet candidate grid](../configs/segmentation-study.yaml) · [Training configuration](../configs/micronet.yaml) · [Experiment code and split](../experiments/run_segmentation_study.py) · [Blend implementation](../experiments/compare_segmentation_ensembles.py)
