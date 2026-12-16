# SEM-STOP: Confidence-Aware Agentic Decision-Making for Autonomous Microscopy
An agentic AI framework for adaptive SEM image acquisition, uncertainty-aware measurement, and autonomous stopping decisions using local multimodal language models.

## Phase 1 · Reproduce the challenge controls

This repository evaluates when to accept an estimate of eutectic-carbide area
fraction, acquire another recorded view or abstain. The current implementation
runs the [Know When to Stop challenge](https://github.com/DL4EM/michack3-reliable-sem)
controls on CPU. Ollama and smolagents are deferred to later phases.

### Install

Run commands from the repository root with Python 3.10 or newer. The tracked
`.python-version` selects the existing `sem-stop` environment on the development
machine. To create it on another machine with pyenv and pyenv-virtualenv, run
`pyenv install -s 3.13.8` and `pyenv virtualenv 3.13.8 sem-stop` once.
An activated standard virtual environment also works.

```sh
python -m pip install -e '.[dev]'
```

Use `python -m pip install -e .` if you do not need pytest.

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

### Run and verify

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
