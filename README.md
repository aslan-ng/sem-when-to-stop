# SEM-STOP | When should we stop scanning?

<a href="https://aslan-ng.github.io/sem-when-to-stop/"><img align="right" width="154" src="docs/figures/sem-stop-gui-qr.png" alt="Scan to open the interactive SEM-STOP viewer"></a>

**[Open the interactive GUI](https://aslan-ng.github.io/sem-when-to-stop/)** · [Watch the 2-minute film](https://www.youtube.com/watch?v=P8w9QNcJUmw) · [Read the 2-page report](https://aslan-ng.github.io/sem-when-to-stop/report.pdf)

Scan the QR code or open the viewer in a browser. Choose **Earlier model** or **Expert reference**, then drag the divider across the same SEM region to see where the predicted carbide boundaries differ. The [agent replay](https://aslan-ng.github.io/sem-when-to-stop/replay.html) lets you inspect saved acquisition decisions. Neither view requires installation.

**Microscopy Hackathon 3** · Challenge 3.19 · [Know When to Stop](https://github.com/DL4EM/michack3-reliable-sem)

<br clear="right">

SEM-STOP measures the fraction of a high-chromium cast iron surface covered by eutectic carbide. An operator can inspect the predicted mask alongside the area estimate. We tested two questions on recorded scanning electron microscopy (SEM) images.

- **How much can we improve a measurement with the same two short scans?** A spatial refinement ensemble reduced mean absolute error from 8.85 to **5.72 percentage points**. **9 of 12 regions** met the five-point tolerance, up from 7. The improvement required more computation.
- **Which regions deserve a second scan?** In a separate experiment with the earlier estimator, ranking six regions reduced average error against 64 equal-cost plans but put fewer estimates within tolerance. The evidence supports operator review. Reliable autonomous stopping remains open.

[Results](#measurement-results) · [Scan allocation](#when-is-the-second-scan-worth-it) · [Team experiments](#what-the-team-tested) · [Reproduce the results](#how-to-reproduce-the-results) · [Local agents](#run-adaptive-stopping) · [Data and credits](#architecture-and-attribution)

## Measurement results

We evaluated 12 registered regions from three Helios specimens. Each fold held out a complete specimen, including every view of its four regions. We trained and selected model settings using the other two specimens. All methods below estimated all 12 regions after the same short backscattered-electron (BSE) and secondary-electron (SE) acquisitions.

| Two-view measurement | Area MAE ↓ | Within 5 pp ↑ | Mean mask IoU ↑ | Mean dwell |
|---|---:|---:|---:|---:|
| Original Forest + U-Net blend, seed 17 | 8.85 pp | 7/12 | 0.585 | 0.80 µs/pixel |
| Mean of three original score maps | 7.81 pp | 6/12 | 0.616 | 0.80 µs/pixel |
| Single spatial refiner, seeds 17 and 2701 | 6.90 pp | 7/12 | 0.657 | 0.80 µs/pixel |
| **Six-map spatial ensemble** | **5.72 pp** | **9/12** | **0.686** | **0.80 µs/pixel** |

The six-map ensemble reduced mean absolute error (MAE) by **35%** relative to the original seed-17 blend. Three regions moved inside tolerance and one moved outside. With full coverage, three estimates were wrong stops, both **3/12 of all regions** and **3/12 of reported regions**. The largest error was nearly 20 pp.

| Held-out specimen | Original MAE | Ensemble MAE | Ensemble within 5 pp |
|---|---:|---:|---:|
| `AsCast` | 11.35 pp | 9.27 pp | 2/4 |
| `Q980_0h_WC` | 9.16 pp | 4.72 pp | 3/4 |
| `Q980_9h_AC` | 6.04 pp | 3.19 pp | 4/4 |

Area error alone can hide a misplaced boundary. We therefore also report intersection over union (IoU) against the reference mask. [Figure 1](https://aslan-ng.github.io/sem-when-to-stop/report.pdf#page=1) shows a prediction of 36.06% against a 40.00% reference. The 3.95 pp error uses the unrounded fractions. [Figure 2](https://aslan-ng.github.io/sem-when-to-stop/report.pdf#page=2) shows every held-out error.

### How the final model works

1. **Score both views.** A Random Forest and a U-Net with a microscopy-pretrained ResNet-18 encoder each score BSE and SE independently. We screened nine Forest and eight U-Net configurations using training specimens. The [original blend](experiments/compare_segmentation_ensembles.py) centers each score at its selected threshold, averages the models per detector and weights SE at 75% and BSE at 25%.
2. **Correct local errors.** The [two-stream refiner](src/sem_stop/spatial_refinement.py) reads both images and all four score maps. It exchanges channel and spatial information between detectors and learns bounded adjustments to detector weights and local scores. Training uses cross-fitted predictions, pixel labels, whole-region area error and a penalty for error above 5 pp.
3. **Measure area.** We combine three base fits (17, 41, 73) with two refiner initializations (1701, 2701). The [ensemble](experiments/run_spatial_ensemble.py) averages the six refined maps before thresholding at full resolution. The fraction of pixels marked as carbide is the reported estimate. This path runs without a language model.

The design draws on [MicroNet](https://doi.org/10.1038/s41524-022-00878-5) for microscopy features, [CMX](https://arxiv.org/abs/2203.04838) for cross-modal interaction, and work on [region-size constraints](https://arxiv.org/abs/1805.04628) and [area supervision](https://doi.org/10.1016/j.media.2023.103015) for linking pixel predictions to measured area.

## When is the second scan worth it?

This [batch replay](experiments/run_acquisition_utility.py) uses the **earlier estimator**, which can report from BSE alone or from both views. Each region starts with a charged short BSE scan. A kernel model uses first-view evidence to predict the benefit of adding SE. Training rewards both error reduction and crossing into tolerance.

At a budget of six extra scans we choose one of two regions in each dwell tier for each specimen. Three specimens × two tiers give six choices, so we can enumerate **all 64 allocations** with identical cost and observation count.

| Earlier estimator, full coverage | SE scans | Total views | MAE ↓ | Within 5 pp ↑ | Mean dwell |
|---|---:|---:|---:|---:|---:|
| BSE-based ranking | 6 | 18 | 8.66 pp | 3/12 | 0.60 µs/pixel |
| Matched random, mean over 64 allocations | 6 | 18 | 11.11 pp | 4.5/12 | 0.60 µs/pixel |
| Always add short SE | 12 | 24 | 8.85 pp | 7/12 | 0.80 µs/pixel |

Ranking reduced MAE by 2.45 pp relative to matched random selection while losing 1.5 in-tolerance measurements on average. The fractional count is an average over plans. Compared with scanning every region twice, six extra scans saved **25% of replay dwell**. We have yet to demonstrate this saving with the six-map ensemble.

## What the team tested

| Question | Finding and evidence |
|---|---|
| Can the starter gate spend a fixed budget well? | [Official controls](docs/baseline-results.md) reproduced the seed-17 comparison. Random upgrades beat the learned quality gate with both fitted and Otsu segmentation. |
| Can uncertainty identify reliable measurements? | [Four segmenters and three-neighbor risk estimates](docs/measurement-results.md) produced more usable candidates, but the decision rules often picked the wrong one. |
| Do local agents benefit from images? | We compared Qwen 3.5 4B and 9B with numerical evidence and with acquired pixels. [Batch ranking](docs/acquisition.md), [sequential decisions](docs/stopping.md) and [tool audits](docs/decision-consistency.md) did not establish a consistent advantage for vision or model size. |
| Does SE add information? | [Paired ridge regression](docs/fusion.md) reached 11.83 pp against 14.26 pp for the training mean. An SE Forest reached 10.27 pp. The protocol charges the initial BSE view even for an SE-only readout. |
| Which masks and area readouts help? | [Detector-specific training](docs/segmentation-study.md) improved SE masks. [Soft area and calibration](docs/area-calibration.md) sometimes lowered MAE while reducing the tolerance count. [Whole-region U-Net fine-tuning](docs/whole-roi-training.md) did not beat the locked blend across the three Helios fits. |
| Does deferring uncertain regions help? | [Selective reporting](docs/adaptive-replay.md) kept 3 of the 6 lowest-risk estimates inside tolerance. Randomly retaining six averaged 3.5. Abstention keeps the cost of images already acquired. |
| Does the method transfer between instruments? | In the [Zeiss stress test](docs/area-calibration.md#held-out-results), the original two-view blend reached 29.38 pp and 0/12. Raw soft area reached 12.16 pp and 4/12. The single refiners also had 0/12. The six-map Helios score is not a Zeiss result. |

### Parallel team studies

- [SEM-VOI](https://github.com/Lham13/sem-voi) evaluated view-specific histogram estimates, a soft SE area readout and value-of-information rules. The two-view readout reached 8.85 pp and 4/12 within tolerance. The [earlier team comparison](https://github.com/aslan-ng/sem-when-to-stop/blob/988aef4df51f5e5049952aed91cf8e5c41a84423/docs/team-results-comparison.md) records its acquisition and deferral tests.
- [Non-agent measurement and replay](https://github.com/aslan-ng/sem-when-to-stop/blob/82218a13da696838547fb79707c97c527cb242c6/sem_cv/report/SEM-Final-Research-EN.md) tested classical models, a MicroNet ResNet-50 U-Net and fixed-budget acquisition. A secondary blend of 25% classical BSE, 37.5% classical SE and 37.5% neural SE reached **6.77 pp and 7/12**. The prespecified SE-only comparison was inconclusive.

These studies have separate implementations and model-selection histories. Their findings informed the team discussion. The [final research report](docs/sem-stop-results.md) identifies the estimator and evaluation used for the submission.

### Evaluation and limits

- **Data.** The [48-view manifest](data/selection.csv) covers three specimens × four regions × two detectors × two dwell settings. All views share the same 1024 × 1024 center crop per region. We score against approximate reference masks. The target is a 2D area fraction, not a bulk volume fraction.
- **Isolation.** [Replay](src/reliable_sem/core.py) exposes acquired images only. The policy cannot use held-out masks, reference fractions or future images. We score after decisions, average within each specimen and then across specimens. Repeated seeds reuse the same material.
- **Scoring.** Absolute error is `100 × |estimate − reference|` in percentage points (pp), with fractions in [0, 1]. An accepted error above 5 pp is a wrong stop. When reporting is selective, inspect coverage and wrong stops among both all and accepted regions. Conditional MAE excludes empty folds and is undefined when nothing is accepted.
- **Cost.** Each new view costs its recorded dwell (0.3 or 0.5 µs/pixel for short scans, 10 for long scans) × crop pixels. Repeated reads are free. An upgrade pays for both views. Dwell excludes computation, microscope overhead, registration and drift. No wall-clock or financial saving was measured.

The small public benchmark guided several rounds of development. Independent specimens and prospective microscope runs are needed to validate automatic stopping. See the [challenge](docs/challenge.md), [evaluation protocol](docs/evaluation.md) and [experiment record](docs/experiment-report.md).

## How to reproduce the results

[Install](#set-up-the-project) → [Prepare HCCI](#prepare-the-public-hcci-data) → [Check controls](#run-and-verify-the-official-controls) → [Train base models](#train-carbide-masks-with-micronet) → [Rebuild the ensemble](#rebuild-the-six-map-ensemble) or [test acquisition](#reproduce-the-six-scan-allocation-experiment)

### Set up the project

Run commands from the repository root in an isolated Python environment. The full workflow below uses a POSIX shell and Python 3.13. On Windows, use Git Bash with `python` in place of `python3.13` and `source .venv/Scripts/activate`. The package supports Python 3.10+ for the CPU controls.

```sh
git clone https://github.com/aslan-ng/sem-when-to-stop.git
cd sem-when-to-stop
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

[requirements.txt](requirements.txt) installs the local package with its test, plotting, segmentation and agent extras from [pyproject.toml](pyproject.toml). On Python 3.13 it pins the reported training versions of PyTorch, torchvision and scikit-learn. The [recorded CPU run](docs/experiment-report.md#run-evidence-and-reproduction) used Python 3.13.9. Only the optional Qwen experiments need a separate Ollama service.

For a **minimal CPU smoke test** in a clean environment, use the following commands instead of the full install. Synthetic data checks the software only.

```sh
python -m pip install -e .
python -m reliable_sem.demo
python experiments/run_baselines.py --data data/demo
```

### Prepare the public HCCI data

**For the final model**, download the original [HCCI v1 ZIP](https://zenodo.org/records/21931379). Keep it zipped. Set the path below to your copy. The published file has a space before `.zip`. Keep the same shell open for the remaining steps.

```sh
hcci_archive="/absolute/path/to/HCCI Dataset .zip"
python scripts/download_data.py --archive "$hcci_archive"
```

The launcher checks the published MD5 in [data/source.json](data/source.json), extracts the selected files to `data/raw/` and writes `data/processed/index.json` and the registered crops. The training scripts also read the original archive and `data/raw/Metadata_All_Samples.xlsx`.

For **controls and replay only**, `python scripts/download_data.py` requests about 290 MiB of selected files via HTTP Range. If the server refuses partial retrieval, use the ZIP command above. With a previously extracted dataset, `python scripts/download_data.py --prepare-only --raw "data/HCCI Dataset"` skips the archive checksum. [Data guide](data/README.md)

### Run and verify the official controls

```sh
python -m pytest -q
python experiments/run_baselines.py
```

Check the [published baselines](docs/baseline-results.md) against the new `results/hcci-*/` directory. Each method writes `roi_results.csv` and `summary.json`. The public regression test skips without the processed index.

<details>
<summary>Expected full-coverage controls at seed 17</summary>

| Policy | Fitted MAE | Otsu MAE | Mean cost (million µs per crop) |
|---|---:|---:|---:|
| Training mean | 14.26 pp | 14.26 pp | 0.419 |
| Always short BSE | 20.06 pp | 15.67 pp | 0.419 |
| Short then long BSE | 20.97 pp | 14.41 pp | 10.905 |
| Equal-budget random | 19.48 pp | 14.43 pp | 5.662 |
| Learned quality gate | 22.35 pp | 15.09 pp | 5.662 |

The starter gate ranks four regions together per specimen with a 50% upgrade budget. Its optional abstention variant accepted 1/12 with fitted thresholds (50.90 pp conditional MAE) and 4/12 with Otsu (35.33 pp). The sequential controllers below use a separate budget.

</details>

### Train carbide masks with MicroNet

Download the [pinned ResNet-18 weights](https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/tree/bed9ea4) or run the first three commands below. The SHA-256 is recorded in [configs/micronet.yaml](configs/micronet.yaml). Use fresh output directories. Later steps expect the names shown here.

```sh
mkdir -p weights
micronet_weights="weights/resnet18_imagenet-micronet_weights.pth"
curl -fL "https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/resolve/bed9ea4/resnet18_imagenet-micronet_weights.pth" -o "$micronet_weights"

python experiments/run_segmentation_study.py --family forest \
  --archive "$hcci_archive" --out results/segmentation-study-forest
python experiments/run_segmentation_study.py --family micronet \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/segmentation-study-micronet
python experiments/compare_segmentation_ensembles.py \
  --forest results/segmentation-study-forest --micronet results/segmentation-study-micronet \
  --out results/segmentation-study-ensemble
```

The two study runs save fold selections and probability maps. The comparison scores the original blends. To reproduce the earlier frozen-encoder baseline separately, run `python experiments/run_micronet.py --weights "$micronet_weights"`. See the [grouped search protocol](docs/segmentation-study.md#reproduce).

### Rebuild the six-map ensemble

Generate cross-fitted training scores for seed 17 and held-out scores for the other two fits. These commands reuse the selections saved above. The separate Zeiss run in the [calibration guide](docs/area-calibration.md#reproduce) is optional for the Helios ensemble.

```sh
python experiments/prepare_area_calibration.py --mode crossfit --seed 17 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-17
python experiments/prepare_area_calibration.py --mode outer --seed 41 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-41
python experiments/prepare_area_calibration.py --mode outer --seed 73 --threads 3 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/area-scores-helios-73-t3

for seed in 1701 2701; do
  python experiments/run_spatial_refinement.py --seed "$seed" \
    --calibration results/area-scores-helios-17 \
    --test results/area-scores-helios-17 results/area-scores-helios-41 \
           results/area-scores-helios-73-t3 \
    --archive "$hcci_archive" --out "results/spatial-refinement-$seed"
done

python experiments/run_spatial_ensemble.py \
  --test results/area-scores-helios-17 results/area-scores-helios-41 \
         results/area-scores-helios-73-t3 \
  --checkpoints results/spatial-refinement-1701 results/spatial-refinement-2701 \
  --out results/spatial-ensemble
```

In `results/spatial-ensemble/summary.csv`, look for `trial=Helios multiple base fits` and `method=refiner_mean`. Compare with **5.72 pp, 9/12 and 0.686 IoU**. Inspect `specimen_summary.csv` and `roi_results.csv` for variation across specimens and individual errors. The [full procedure](docs/sem-stop-results.md#conclusion-and-reproduction) includes the instrument stress test.

### Reproduce the six-scan allocation experiment

Start from the two segmentation study directories, without the spatial checkpoints. This experiment fits its own cross-fitted evidence for the earlier estimator.

```sh
python experiments/prepare_adaptive_measurements.py --mode crossfit --seed 17 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/adaptive-crossfit-17
python experiments/run_acquisition_utility.py \
  --prepared results/adaptive-crossfit-17 --out results/acquisition-utility
```

Inspect `results/acquisition-utility/summary.csv` for `budget=6` and `method=kernel_joint`. Check `random_plans=64`, the selected regions in `purchases.csv` and the quotas in `protocol.json`. For the other acquisition and selective reporting policies, follow the [adaptive replay guide](docs/adaptive-replay.md#reproduce).

## Explore the offline replay

The [interactive GUI](https://aslan-ng.github.io/sem-when-to-stop/) compares the final masks. The [agent replay](https://aslan-ng.github.io/sem-when-to-stop/replay.html) shows an earlier set of decisions, including a successful acquisition, a wrong stop and an abstention after paying for a scan. To build your own replay after preparing the data, run these commands.

```sh
python experiments/run_stopping.py
python scripts/build_demo.py
```

Open `results/sem-stop-v0.7.1.html` in a browser. The [builder](docs/demo.md) reads saved summaries and traces from `results/` without contacting Ollama. Run the optional agent experiments first to include their decisions. Reference labels appear in the replay for evaluation only.

## Run adaptive stopping

The deterministic policies run on CPU. For agent runs, install the `agents` extra or the full requirements, start Ollama on `127.0.0.1:11434` and check `ollama list` for `qwen3.5:4b` and `qwen3.5:9b`. The launchers do not download models. Run one model at a time. Each stopping command below tests numerical and image-assisted decisions.

```sh
python experiments/run_stopping.py --model qwen3.5:4b
python experiments/run_stopping.py --model qwen3.5:9b
python scripts/report_stopping.py CPU_RUN RUN_4B RUN_9B --plot results/stopping.png
```

Replace each run placeholder with the directory printed by its launcher. Use new plot filenames. The [v0.5 stopping study](docs/stopping.md) shows why conditional error needs context. The 4B visual policy accepted two regions and made one wrong stop. Both 9B modes abstained on all twelve, so their accepted MAE is undefined.

### Audit agent tools and decision consistency

```sh
python experiments/run_stopping.py --consistency --model qwen3.5:4b
python experiments/run_stopping.py --consistency --model qwen3.5:9b
python scripts/audit_tools.py
```

The [v0.7 audit](docs/decision-consistency.md) separates automatic observations, proposed tools, executed purchases and final acceptance. The hybrid lets Qwen inspect BSE, acquire SE or stop imaging. A Python gate then decides whether to report. Revised 9B numerical decisions accepted 8/12 and all eight exceeded tolerance. Increasing coverage alone did not improve reliability.

<details>
<summary>Earlier experiments, commands and saved outputs</summary>

### Run the sequential policies

Each episode starts with short BSE. The deterministic and local agent policies can request a permitted view, accept a measurement or abstain. [Scientific tools](docs/sem-tools.md) measure each acquired image with fitted, Otsu, adaptive and Gaussian mixture segmentation. The [measurement plan](docs/measurement-plan.md) specifies how we estimate risk. Vision adds only the acquired images, in order.

```sh
python experiments/run_agents.py
python experiments/run_agents.py --model legacy-pruned
python experiments/run_agents.py --model qwen3.5:4b
python experiments/run_agents.py --model qwen3.5:4b --vision
python experiments/run_agents.py --model qwen3.5:9b
python experiments/run_agents.py --model qwen3.5:9b --vision
python experiments/audit_measurements.py
```

The [per-region budget](configs/agents.yaml) allows up to 10.5 additional µs/pixel after the initial BSE. The [legacy control](configs/legacy.yaml) skips upgrades that cannot change eligibility. The measurement audit uses reference masks only after prediction to count usable candidates.

| First comparison (v0.1.0) | Accepted | Wrong / accepted | Conditional MAE | Mean cost (million µs per crop) |
|---|---:|---:|---:|---:|
| Deterministic | 1/12 | 1/1 | 51.05 pp | 10.42 |
| Qwen 4B, numerical | 1/12 | 1/1 | 50.90 pp | 0.42 |
| Qwen 4B, with images | 4/12 | 2/4 | 21.45 pp | 10.38 |
| Qwen 9B, numerical | 4/12 | 2/4 | 17.92 pp | 9.55 |
| Qwen 9B, with images | 3/12 | 1/3 | 2.81 pp | 11.17 |

In that early 9B visual run, only two specimens had accepted cases. The 2.81 pp figure averages their errors (4.52 and 1.10 pp). It cannot be ranked against full-coverage estimates. See the [subsequent measurement audit](docs/measurement-results.md).

### Run the supervised acquisition experiment

```sh
python experiments/run_acquisition.py
python experiments/run_acquisition.py --models qwen3.5:4b qwen3.5:9b
python scripts/audit_acquisition.py RUN_DIRECTORY --plot results/batch.png
```

The [v0.3 batch study](docs/acquisition.md) compares learned and Qwen rankings with matched random upgrades across five budgets. It reports every region. The audit enumerates allocations after decisions.

### Run low-dwell fusion and direct regression

```sh
python experiments/run_fusion.py
python scripts/plot_fusion.py RUN_DIRECTORY results/fusion.png
```

The [v0.4 study](docs/fusion.md) compares pixel-level and area-level methods with [fixed settings](configs/fusion.yaml). The run includes fold summaries, regional predictions, view costs and diagnostics.

### Plot the comparison

```sh
python scripts/plot_comparison.py results/BASELINE_RUN/otsu \
  results/DETERMINISTIC_RUN results/NUMERIC_RUN results/VISION_RUN \
  --output results/comparison.png
```

Use completed runs with the same model settings, data, prompts and acquisition constraints. Sequential runs store `run.json`, `roi_results.csv`, `traces.jsonl` and `summary.json`. Inspect the requested views, paid observations, reasons and inference time separately. An abstention keeps its acquisition cost and has no accepted error.

</details>

## Architecture and attribution

**Team** · Aslan Noorghasemi · Elham Baradari · Ramin Yazdani · Saba Noorghasemi · Omid Nezhadbahadori

| Location | Contents |
|---|---|
| [src/sem_stop](src/sem_stop/) | Measurement, segmentation, fusion, uncertainty, replay policies, agent tools and evaluation |
| [experiments](experiments/) · [configs](configs/) | Experiment launchers and settings |
| [scripts](scripts/) · [tests](tests/) | Data preparation, audits, plots, offline viewer and regression tests |
| [docs](docs/) | Protocols, [training record](docs/experiment-report.md) and [final results](docs/sem-stop-results.md) |

SEM-STOP is released under the [MIT license](LICENSE). The [upstream challenge at revision 9521d94](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593) supplied [reliable_sem](src/reliable_sem/), the core and download tests, manifests, data guide, challenge documentation and download launcher under its [own MIT license](LICENSE.upstream). The launcher docstring and baseline reproduction instructions were adapted for this repository. The original [scaffold](src/sem_when_to_stop/) remains outside the package build.

[HCCI dataset v1](https://doi.org/10.5281/zenodo.21931379) by Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich is licensed separately under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our derived views use the challenge subset, centered crops, binary carbide masks and display overlays. Preserve the attribution and identify changes when sharing derived images. Data, pretrained weights and local run outputs stay outside Git.
