# SEM-STOP research report

Updated 18 December 2026

We built a pipeline to estimate the visible area fraction of eutectic carbide in SEM images of high-chromium cast iron. Our best Helios result is the **spatial refinement ensemble, with 5.72 percentage points (pp) mean absolute error, 9 of 12 estimates within 5 pp, and 0.686 mean mask IoU**. The original Random Forest and MicroNet U-Net blend reached 8.85 pp and 7 of 12 within tolerance. Both report all 12 regions after one short BSE and one short SE image per region. The ensemble reduced MAE by 35% with more computation at the same imaging cost.

## Data and evaluation

We used the HCCI challenge split of 12 registered regions from three specimens. Each region has four available views, for a total of 48 benchmark images. Each outer fold held out one specimen, including its regions and views. We selected model recipes inside the other two specimens. Where a recipe selected additional HCCI archive images, these came from the training specimens. All reported test measurements use the registered 1024 × 1024 center crops and the challenge reference masks.

MAE measures the absolute carbide area-fraction error in percentage points. An estimate is within tolerance if its absolute error is at most 5 pp. IoU measures mask overlap. Coverage counts reported regions, including incorrect estimates. A wrong stop is a reported estimate outside tolerance. Acquisition cost is based on beam dwell and crop size in recorded-image replay, with any acquired views still charged for a region that is later deferred. [Data and evaluation protocol](experiment-report.md#data-and-evaluation)

## Model development and primary results

We reproduced the fixed-view controls, then trained Random Forest pixel models and a U-Net decoder with a pretrained MicroNet ResNet-18 encoder. We screened nine Forest recipes and eight U-Net recipes, including tree regularization, multiscale image features, extra training views, augmentation, learning rates, encoder fine-tuning, and a patch-level area loss. Recipe selection used the two training specimens in each fold. The final blend averages threshold-centered Forest and U-Net scores within each detector, weights SE at 75% and BSE at 25%, and counts the pixels in the final mask.

| Fixed reporting policy, Helios seed 17 | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ | Cost relative to two short views |
| --- | ---: | ---: | ---: | ---: |
| Tuned MicroNet U-Net on BSE | 13.37 | 2/12 | 0.593 | 50% |
| Reference Random Forest on SE | 10.27 | 5/12 | 0.436 | 100% |
| First MicroNet U-Net on SE | 9.66 | 3/12 | 0.499 | 100% |
| Tuned MicroNet U-Net on SE | 8.57 | 4/12 | 0.508 | 100% |
| Equal Forest and U-Net blend on SE | 9.31 | 6/12 | 0.518 | 100% |
| Original Forest and U-Net blend, 75% SE and 25% BSE | 8.85 | 7/12 | 0.585 | 100% |

The SE-only readouts use SE for estimation after the initial BSE acquisition is charged. The locked two-view hard-mask estimator reached **8.85, 7.66 and 8.33 pp MAE** and **7, 6 and 5 of 12 within tolerance** in seeds 17, 41 and 73. The seeds test fitting sensitivity on the same three specimens. [Model tuning and blend results](experiment-report.md) · [Segmentation reproduction guide](segmentation-study.md)

## Final spatial refinement ensemble

The refiner reads both detector images and all four original score maps. Its two streams exchange channel and spatial information, then predict bounded local corrections to the original blend and the detector weights. It learns from full-region masks and cross-fitted predictions within each outer fold's training specimens. Its loss covers pixel classification, absolute area error and excess beyond the 5 pp tolerance. We average the score maps from three original base fits and two refiner initializations before thresholding at full resolution. [Refiner](../src/sem_stop/spatial_refinement.py) · [Ensemble evaluation](../experiments/run_spatial_ensemble.py)

| Two-view method on Helios | MAE (pp) ↓ | Within 5 pp ↑ | Mask IoU ↑ |
| --- | ---: | ---: | ---: |
| Original hard-mask blend, base seed 17 | 8.85 | 7/12 | 0.585 |
| Mean of three original score maps | 7.81 | 6/12 | 0.616 |
| Median of three earlier hard/soft area estimates | 7.42 | 7/12 | — |
| One area-tail refiner, base seed 17 and refiner seed 2701 | 6.90 | 7/12 | 0.657 |
| **Mean of six refined score maps** | **5.72** | **9/12** | **0.686** |

Mean replay dwell was **0.8 microseconds per pixel** for all rows. Three regions moved within tolerance and one moved outside it. MAE improved in every held-out specimen, from 11.35 to 9.27 pp on AsCast, 9.16 to 4.72 pp on Q980_0h_WC, and 6.04 to 3.19 pp on Q980_9h_AC. In a separate Zeiss stress test the single refiners still recorded 0/12 inside tolerance. The six-map result is exploratory and uses the same three specimens as the earlier studies.

Research references for the implementation include [MicroNet pretraining](https://doi.org/10.1038/s41524-022-00878-5), [CMX detector interaction](https://arxiv.org/abs/2203.04838), [region-size constraints](https://arxiv.org/abs/1805.04628) and [explicit area supervision](https://doi.org/10.1016/j.media.2023.103015).

## Acquisition and reporting decisions

The replay starts with short BSE. We tested a rule based on disagreement between models, a Ridge rule predicting the reduction in absolute error, and an exploratory Ridge rule predicting the gain in estimates within tolerance. The policies use information available before acquiring SE. We compared them with random allocations at matched image cost and request count.

| Policy, Helios seed 17 | Extra SE images | Relative cost | MAE (pp) | Within 5 pp | Matched random MAE (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always acquire SE | 12 | 100.0% | 8.85 | 7/12 | — |
| Disagreement, two requests per specimen | 6 | 72.9% | 9.56 | 2/12 | 10.57 |
| Predicted MAE gain, two requests per specimen | 6 | 75.0% | 11.23 | 3/12 | 11.11 |
| Predicted tolerance gain, positive score | 5 | 69.8% | 10.45 | 5/12 | 11.11 |

The last row's matched random allocations also averaged 5/12 within tolerance, based on only two matching plans. With acquisition fixed to always SE, reporting the six lowest-risk regions gave 3/6 within tolerance at 9.17 pp conditional MAE. Uniformly retaining six averaged 3.5/6 at 8.85 pp. These deterministic and statistical experiments use no LLM or VLM at inference. [Acquisition and selective reporting protocol](adaptive-replay.md)

A later exact-tier experiment with six SE requests used 75% of always-SE dwell. The joint utility policy reached 8.66 pp and 3/12 within tolerance. The mean over 64 equal-cost random plans was 11.11 pp and 4.5/12. [Acquisition utility experiment](../experiments/run_acquisition_utility.py)

## Area readout and whole-region U-Net training

- **Area readout.** We held the images and models fixed and tested revised hard thresholds, soft probability averages, temperature scaling, Platt and isotonic calibration, region-level adjustments, and hard/soft averages. The raw hard/soft average reached **6.93 pp and 5/12** in Helios seed 17. A per-region median across three refitted versions of that readout reached **7.42 pp and 7/12**, using more model evaluations. No single readout improved both metrics in two or more Helios seeds within the same acquisition route. [Area calibration study](area-calibration.md)
- **Whole-region supervision.** We used every pixel in each 1024 × 1024 region to fine-tune the final 25 SE U-Net parameters. The controlled arms continued pixel-only training, added whole-region absolute area loss, added a separate penalty for the excess beyond 5 pp, or used both. The locked two-view estimator had lower MAE than every adapted arm in all three Helios seeds. The separate above-tolerance penalty left the count unchanged relative to continued pixel-only training in every run. [Whole-region U-Net study](whole-roi-training.md)
- **Instrument transfer.** The locked two-view estimator reached **29.38 pp and 0/12** on the Zeiss instrument stress test. Taking the mean of raw pixel probabilities on those images improved the result to **12.16 pp and 4/12**. The instrument changed while the specimen groups remained the same. [Transfer and calibration results](area-calibration.md#held-out-results)

## Conclusion and reproduction

The spatial refinement ensemble is our strongest observed two-view measurement result on Helios. Selective acquisition experiments used the original estimator and saved imaging cost while reducing the number of regions within tolerance. The stress test also shows sensitivity to the imaging instrument. With only three specimen groups, the evidence supports an offline measurement result and leaves automatic stopping unvalidated.

The repository includes model and replay code, grouped fold recipes, and commands for recreating the generated artifacts. Start with the [repository setup](../README.md#train-carbide-masks-with-micronet) and the [detailed experiment handoff](experiment-report.md#run-evidence-and-reproduction). The HCCI archive and pretrained encoder are prepared separately.

Prepare the archived probability maps using the [area calibration commands](area-calibration.md#reproduce). Refit the two spatial models and score the ensemble with:

```sh
for seed in 1701 2701; do
  python experiments/run_spatial_refinement.py --seed "$seed" \
    --calibration results/area-scores-helios-17 \
    --test results/area-scores-helios-17 results/area-scores-helios-41 \
           results/area-scores-helios-73-t3 results/area-scores-zeiss-17 \
    --archive "$hcci_archive" --out "results/spatial-refinement-$seed"
done

python experiments/run_spatial_ensemble.py \
  --test results/area-scores-helios-17 results/area-scores-helios-41 \
         results/area-scores-helios-73-t3 \
  --checkpoints results/spatial-refinement-1701 results/spatial-refinement-2701 \
  --out results/spatial-ensemble
```

The last command writes the metrics to `results/spatial-ensemble/summary.csv`, with per-region predictions and specimen-level summaries alongside it.
