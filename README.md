# SEM-STOP: Confidence-Aware Agentic Decision-Making for Autonomous Microscopy
An agentic AI framework for adaptive SEM image acquisition, uncertainty-aware measurement, and autonomous stopping decisions using local multimodal language models.

## Explore the offline replay

The [demo guide](docs/demo.md) walks through a successful acquisition,
a wrong stop and a paid abstention. The standalone HTML includes registered
images, model explanations, segmentation overlays and a comparison of saved
experiments. It runs locally without a server or network connection.

After setup and data preparation, build from your saved v0.5.0 or v0.7.0 runs.

```sh
# On a fresh checkout, generate CPU traces first
python experiments/run_stopping.py
# With existing runs you can start here
python scripts/build_demo.py
open results/sem-stop-v0.7.0.html
```

On other platforms, open the HTML file in a browser. To include Qwen,
run the [local model experiments](#run-adaptive-stopping) before building.
The builder discovers previous summaries under `results/` and never calls
Ollama. Generated results and the HTML file stay outside Git.

## Set up the project

This repository evaluates when to accept an estimate of eutectic-carbide area
fraction, acquire another recorded view or abstain. It includes the official
[Know When to Stop controls](https://github.com/DL4EM/michack3-reliable-sem),
a deterministic stopping rule and a local Qwen agent. The scientific tools and
controls run on CPU without Ollama.

**v0.5.0 experiment.** [Adaptive stopping](docs/stopping.md) tests whether
cross-fitted evidence or local Qwen decisions can identify reliable BSE
measurements, choose low-dwell SE or abstain. Compare coverage and wrong
stops alongside conditional MAE.

**v0.4.0 experiment.** [Low-dwell detector fusion](docs/fusion.md) reduced
fraction MAE from 14.26 pp for the training mean to 11.83 pp for paired
BSE–SE ridge regression. A secondary SE-only forest reached 10.27 pp.
All methods reported every region. Both SE methods paid for two views.

**v0.3.0 experiment.** [Supervised segmentation and fixed-budget acquisition](docs/acquisition.md) compare a pixel forest, a learned upgrade rule, local Qwen rankings and matched random upgrades across five budgets.

**Earlier checkpoint, v0.2.0.** The new segmentation methods produced
more candidates within tolerance. The learned reliability estimates
transferred poorly across specimens. See the [comparison with v0.1.0](docs/measurement-results.md)
before using the new default decisions.

### Install

Run commands from the repository root with Python 3.10 or newer. The tracked
`.python-version` selects the existing `sem-stop` environment on the development
machine. To create it on another machine with pyenv and pyenv-virtualenv, run
`pyenv install -s 3.13.8` and `pyenv virtualenv 3.13.8 sem-stop` once.
An activated standard virtual environment also works.

```sh
python -m pip install -e '.[agents,dev]'
```

Use `python -m pip install -e .` for just the CPU controls and scientific
tools. The optional `agents` extra adds smolagents and `dev` adds pytest.

### Prepare the public HCCI data

Choose one route. For the already extracted dataset, point the upstream
preparation code at the folder containing `Images/`, `Masks/`, `Classes.txt`
and `Metadata_All_Samples.xlsx`. This route reads local files without
downloading them or verifying the original ZIP's MD5.

```sh
python scripts/download_data.py --prepare-only --raw "data/HCCI Dataset"
```

On a fresh checkout, use `python scripts/download_data.py` to retrieve only
the selected members via HTTP Range (about 290 MiB). If the server refuses
partial retrieval, use `python scripts/download_data.py --archive "/path/to/HCCI Dataset .zip"`
with the original archive. That route checks the published MD5.

All routes use [the same selection](data/selection.csv), verify workbook
metadata, image dimensions, palette and shared masks, then prepare common
1024 × 1024 center crops in `data/processed/`. There are 12 regions, four
registered views per region and three specimens. See the [data guide](data/README.md).

## Audit agent tools and decision consistency

The [v0.7.0 comparison](docs/decision-consistency.md) separates Qwen's
tool requests, structured decisions, purchases and Python acceptance gates.
Run both models sequentially with the same Ollama setup used below.

```sh
python experiments/run_stopping.py --consistency --model qwen3.5:4b
python experiments/run_stopping.py --consistency --model qwen3.5:9b
python scripts/audit_tools.py
```

The audit finds completed local Qwen runs by default. Pass one or more
run directories to restrict it, or use `--output results/tool-audit.json`
with an unused filename. To compare original and revised policies, pass
the v0.5.0 and v0.7.0 run directories together to `scripts/report_stopping.py`.
Build the replay after running the comparisons to inspect individual calls.

## Run adaptive stopping

After data preparation, run the deterministic rules on CPU. Each optional
Ollama command runs both numeric and visual decisions with one local model.
Run them sequentially with the `agents` extra installed.

```sh
python experiments/run_stopping.py
python experiments/run_stopping.py --model qwen3.5:4b
python experiments/run_stopping.py --model qwen3.5:9b
```

Pass one or more printed run directories to the comparison utility.
Replace the example directory names below with actual paths. Plotting
requires the `plots` extra and an unused output path.

```sh
python scripts/report_stopping.py CPU_RUN RUN_4B RUN_9B --plot results/stopping.png
```

The [stopping protocol and results](docs/stopping.md) describe the controls.
The experiment combines settings from `configs/fusion.yaml`,
`configs/stopping.yaml` and the model options in `configs/agents.yaml`.

## Run low-dwell fusion and direct regression

After installation and data preparation, run `python experiments/run_fusion.py`.
This CPU experiment uses [fixed settings](configs/fusion.yaml) and requires
no Ollama session. Use the printed directory in place of RUN_DIRECTORY below.
Choose an unused output filename.

```sh
python -m pip install -e '.[plots]'
python scripts/plot_fusion.py RUN_DIRECTORY results/fusion.png
```

Each run saves settings, predictions and costs by region, timing and training
diagnostics, and summary scores by specimen. See the [protocol and full results](docs/fusion.md).

## Train carbide masks with MicroNet

Prepare the HCCI data using the instructions above. Install the optional
segmentation dependencies and save the [published ResNet-18 encoder weights](https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/tree/bed9ea4)
locally. The runner verifies the checkpoint against the SHA-256 in
[configs/micronet.yaml](configs/micronet.yaml).

```sh
python -m pip install -e '.[segmentation]'
python experiments/run_micronet.py --weights weights/resnet18_imagenet-micronet_weights.pth
```

Train a U-Net decoder independently for low-dwell SE and BSE while keeping
the MicroNet encoder fixed. Each fold trains on two specimens and predicts
masks for all four regions of the remaining specimen. The run writes the
settings, fold decoders, prediction PNGs, per-region fraction errors and IoU,
and summary scores under `results/`. Compare `micronet_se_low` with `se_hard`
and `micronet_bse_low` with `bse_hard` from the fusion run for matched inputs
and acquisition costs.

The [segmentation study](docs/segmentation-study.md) reproduces the grouped
hyperparameter search, extra training views, and held-out model blends.
The [adaptive replay study](docs/adaptive-replay.md) uses locked estimators to
compare when to request SE and when to abstain.
The [area calibration study](docs/area-calibration.md) compares hard mask area
and calibrated probability readouts at the same acquisition cost.
The [whole-region training study](docs/whole-roi-training.md) tests direct
fraction-error supervision and a separate penalty above five percentage points.
The [team results comparison](docs/team-results-comparison.md) compares Ramin's
Extra Trees and Ridge results with our estimators and acquisition policy.

## Run the supervised acquisition experiment

```sh
python experiments/run_acquisition.py
# Optional paired numerical and visual runs with the local Ollama models
python experiments/run_acquisition.py --models qwen3.5:4b qwen3.5:9b
```

Each invocation prints a new results directory. Pass that directory to
`python scripts/audit_acquisition.py RUN_DIRECTORY` to enumerate all possible
allocations after scoring. Add `--plot results/batch.png` with the `plots` extra
installed to generate a figure at a new path. The batch experiment accepts
all regions. The sequential stopping experiments below remain separate.

## Run and verify the official controls

```sh
python experiments/run_baselines.py
python -m pytest -q
```

The runner reads [configs/experiments.yaml](configs/experiments.yaml). Use
`--config` for alternate settings, `--data` for a prepared dataset or
`--results` for a different parent directory. It creates a fresh
`results/hcci-<UTC timestamp>-<unique suffix>/` with the following files.

- `run.json` records settings, dataset path, upstream revision, package versions
  and benchmark wall time. Wall time is separate from acquisition cost.
- `{fitted,otsu}/roi_results.csv` records predictions, errors, acceptance,
  costs and ordered requests per region and policy. Count the semicolon-delimited
  entries in `requested` for the number of distinct observations.
- `{fitted,otsu}/summary.json` includes fold and macro metrics, both wrong-stop
  denominators, IoU where defined and evaluator-only diagnostics. Keep results
  and labels inaccessible to policies.

The public regression test reruns the default comparison in a temporary
directory and checks [published MAEs and coverage](docs/baseline-results.md)
and equal upgrade costs in each fold. It skips when `data/processed/index.json`
is absent. For a synthetic software check without experimental data, run
`python -m reliable_sem.demo` then `python experiments/run_baselines.py --data data/demo`.
Demo runs use a separate `demo-` prefix.

### Phase 1 findings

The local public-data run reproduced the following macro mean absolute errors
in percentage points. Each of these five controls accepted all 12 regions.
The default upgrade fraction was 0.5, the tolerance was 5 pp and the seed was 17.

| Policy | Fitted MAE (pp) | Otsu MAE (pp) | Mean cost (million µs × pixels) |
| --- | ---: | ---: | ---: |
| Training mean | 14.26 | 14.26 | 0.419 |
| Always low BSE | 20.06 | 15.67 | 0.419 |
| Always high BSE | 20.97 | 14.41 | 10.905 |
| Equal-budget random | 19.48 | 14.43 | 5.662 |
| Learned quality gate | 22.35 | 15.09 | 5.662 |

The optional abstaining gate accepted 1/12 regions with fitted thresholds
(50.90 pp conditional MAE) and 4/12 with Otsu (35.33 pp). Folds with no
accepted cases have undefined conditional error and are excluded from that mean.

The training mean had the lowest error here. At the same cost, random upgrades
outperformed the learned gate for both segmentation methods at this seed.
The gate ranks four low-dwell observations together per held-out specimen.
Each upgrade pays for low and high BSE. Costs are dwell-based replay proxies.
The small number of specimens and approximate annotations limit generalization.
See the [evaluation protocol](docs/evaluation.md) before comparing new policies.

## Run the sequential policies

The deterministic controls need only the CPU dependencies. For Qwen, start
Ollama locally on port 11434 and confirm the two installed tags with
`ollama list`. Run one command at a time. The launcher asks Ollama to unload
the selected model on exit. It never pulls models.

```sh
python experiments/run_agents.py
python experiments/run_agents.py --model legacy-pruned
python experiments/run_agents.py --model qwen3.5:4b
python experiments/run_agents.py --model qwen3.5:4b --vision
python experiments/run_agents.py --model qwen3.5:9b
python experiments/run_agents.py --model qwen3.5:9b --vision
```

Pass `--data data/demo` for a synthetic trial. Use `--config` to provide
an alternative to [agents.yaml](configs/agents.yaml). The separate
`legacy-pruned` control uses [the original settings](configs/legacy.yaml).
It skips an upgrade when both original segmentation methods are already
ineligible for acceptance regardless of future views. The default per-region
budget pays for low BSE plus up to 10.5 additional µs per pixel. This allows
low SE and one high-dwell view. Compare **actual costs** with the starter
batch policies, whose upgrade limit applies across four regions.

Each region starts a fresh episode. Python automatically measures every
acquired view with fitted, Otsu, adaptive and Gaussian mixture segmentation.
The [experiment plan](docs/measurement-plan.md) defines the training-only
risk estimates and acquisition forecasts. The single smolagents ToolCallingAgent sees a numerical
report and three actions. Vision adds only the acquired grayscale PNGs
in acquisition order. The same prompt, scientific tools, budget and
model options apply. See [SEM tools and decisions](docs/sem-tools.md).

Each run writes `run.json`, `roi_results.csv`, `traces.jsonl` and
`summary.json` under a unique directory. Only a finished run has a
summary. The CSV records actual acquisition order and count, method, reason,
estimated and observed error, training hits, proxy cost and inference seconds. An abstention
keeps its cost and has no accepted prediction or error. Traces record
measurement reports, tool requests, errors and the views sent to Ollama.
Keep traces and scored files separate from agent inputs.

For a separate evaluator-only measurement audit, use
`python experiments/audit_measurements.py`. It reports per-method errors
at fixed views and counts regions with at least one accurate candidate
in hindsight. These diagnostics are unavailable to the agent.

### Plot the comparison

Install the optional plotting extra with `python -m pip install -e '.[plots]'`.
Pass directories that contain completed `summary.json` files. For example,
replace the sample run names below with those printed by the launchers.

```sh
python scripts/plot_comparison.py results/BASELINE_RUN/otsu \
  results/DETERMINISTIC_RUN results/NUMERIC_RUN results/VISION_RUN \
  --output results/comparison.png
```

Choose one baseline method and one run per policy per version. The script refuses to
overwrite an existing PNG. For a fair modality comparison, use the same
model, data, configuration and prompts. The chart reports actual spending
and accepted coverage alongside error.

### First public-data comparison (tag `v0.1.0`)

One run per configuration on the same 12 public regions with the settings
in that tag's `configs/agents.yaml` produced the following results. Mean cost is in
millions of dwell microseconds × pixels. Wrong stops count accepted errors
above 5 pp. No agent exhausted its step limit without a decision.

| Sequential policy | Accepted | Wrong stops | Accepted MAE (pp) | Mean cost |
| --- | ---: | ---: | ---: | ---: |
| Deterministic | 1/12 | 1 | 51.05 | 10.42 |
| Qwen 3.5 4B, numerical | 1/12 | 1 | 50.90 | 0.42 |
| Qwen 3.5 4B, numerical + images | 4/12 | 2 | 21.45 | 10.38 |
| Qwen 3.5 9B, numerical | 4/12 | 2 | 17.92 | 9.55 |
| Qwen 3.5 9B, numerical + images | 3/12 | 1 | 2.81 | 11.17 |

The 9B visual run accepted two AsCast regions, one Q980_9h_AC region
and no Q980_0h_WC regions. Its 2.81 pp is the mean of the two nonempty
fold errors (4.52 and 1.10 pp). It spent more than always acquiring
high BSE. With so few accepted regions, changing which cases are accepted
can shift the average sharply. These exploratory results do not establish
a general advantage for images or either model size.

## Architecture and attribution

- [MicHack3 challenge contributors](https://github.com/DL4EM/michack3-reliable-sem/tree/9521d94c5ecef9b7bf823643dae11a317b577593)
  supplied `src/reliable_sem/`, `tests/test_core.py`, `tests/test_download.py`,
  the data manifests and guide, challenge documentation and download launcher
  under the [upstream MIT license](LICENSE.upstream). The launcher docstring
  and baseline reproduction instructions were adapted for this repository.
- SEM-STOP uses [its own MIT license](LICENSE). New logic lives in
  `src/sem_stop/`. The experiment launcher delegates to the original benchmark.
  The earlier `src/sem_when_to_stop/` scaffold is preserved outside the package
  build. See [AGENTS.md](AGENTS.md) for the staged development plan.
- The [HCCI dataset v1](https://doi.org/10.5281/zenodo.21931379) by Björn-Ivo
  Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich is separately
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Credit the creators and describe the subset, crop and binary carbide mask
  when sharing derived data.
