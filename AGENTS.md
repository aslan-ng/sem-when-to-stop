# SEM-STOP contributor guide

## Goal and scope

For Microscopy Hackathon 3, Challenge 3.19, [Know When to Stop](https://github.com/DL4EM/michack3-reliable-sem), estimate the 2D eutectic-carbide area fraction in a registered SEM crop. Return a fraction in [0, 1], evidence of reliability and a decision to accept, acquire a permitted view or abstain.

Test whether a local LLM improves the error–cost–coverage tradeoff, whether acquired pixels add value beyond numerical evidence and how local models compare. Treat cross-generation comparisons as exploratory. There are only three specimens and the masks are approximate annotations.

## Before editing

- Inspect the working tree, existing code, [README](README.md), [challenge](docs/challenge.md), [evaluation protocol](docs/evaluation.md), [controls](docs/baseline-results.md) and [data guide](data/README.md). Preserve user changes, including the original `src/sem_when_to_stop/` scaffold.
- Keep the official `src/reliable_sem/` implementation unchanged. Reuse its preprocessing, fitting, replay, scoring and tests. Retain `LICENSE.upstream`, upstream attribution and the separate [HCCI](https://doi.org/10.5281/zenodo.21931379) CC BY 4.0 attribution. Document source revisions and any changes.
- Put new Python logic under `src/sem_stop/`. Keep launchers in `experiments/`, utilities in `scripts/`, settings in `configs/*.yaml` and tests in `tests/`. Use notebooks for exploration only. Add modules as their phases begin.
- Use the pyenv environment `sem-stop` on macOS Apple Silicon M4 with 32 GB unified memory. Keep scientific computation CPU-compatible. Use type hints, concise docstrings and minimal dependencies via `pyproject.toml`. Support `python -m pip install -e .`.
- Keep the README reproducible. Exclude datasets, weights, credentials, environments and generated outputs from Git. Never push to GitHub without explicit user approval.

## Evaluation invariants

1. Use the official 48-view manifest and common 1024 × 1024 center crop. Group all views and regions of each specimen together. Hold out one specimen at a time over all three folds. Fit and calibrate only on the two training specimens. Declare preprocessing, thresholds, budgets, seeds and hyperparameters before inspecting test outcomes.
2. Start with charged `bse_low`. Only request `bse_high`, `se_low` or `se_high` through replay within budget. Charge each distinct view once at its recorded dwell in microseconds times crop pixels. Upgrades pay for both views. Repeated reads are free. Record acquisition history and cumulative proxy cost separately from inference runtime.
3. Keep the dataset loader, masks, reference fractions, labels, unacquired pixels, evaluator diagnostics and results outside the agent interface. Only expose acquired evidence and legal actions. Score after decisions. Never tune against held-out examples.
4. Report absolute fraction error in percentage points, IoU when defined, accepted coverage, wrong stops among all and among accepted regions, cost and observation counts. Average within specimens, then across specimens. Keep fold results visible. Conditional error is undefined for empty acceptance. An accepted error above 5 pp is a wrong stop at the default tolerance.
5. Match budgets and evaluation conditions. The starter gate allocates upgrades across a batch after seeing all low BSE views. Distinguish it from a sequential controller. Reproduce seed 17 first, then compare multiple predeclared budgets and random seeds (e.g. 0–19) for final experiments.

## Implementation order

1. **Reproduce controls first.** Follow the README to prepare data. Run `python -m pytest -q` and `python experiments/run_baselines.py`. Verify fitted and Otsu results against the published training mean, always-low, always-high, equal-budget random upgrade and learned quality gate. Check optional abstention separately. Resolve discrepancies before agent work. Synthetic runs only check software.
2. **Scientific tools and deterministic policy.** Wrap `Replay` in `environment.py` to track evidence, history, legal actions, costs and terminal states. Implement `measure_carbide_fraction`, `estimate_image_noise`, `estimate_image_contrast`, `estimate_threshold_sensitivity` and `compare_segmentation_methods` in `tools.py`. Use upstream functions, NumPy, SciPy and scikit-image where useful. Keep computation independent of smolagents. Bind `acquire_view`, `accept_measurement` and `abstain` through thin wrappers. In `uncertainty.py`, combine method disagreement, sensitivity, noise, contrast and appropriate cross-view agreement. LLM confidence is uncalibrated. Define a common policy interface in `policies.py` and start with a deterministic uncertainty rule.
3. **Numerical agent.** In `models.py`, configure local Ollama for Hugging Face smolagents with model, temperature, context length, vision toggle and timing. Load one model at a time. No paid APIs or fine-tuning. In `agent.py`, prefer one ToolCallingAgent with explicit scientific tools. Use CodeAgent only if necessary and preserve evidence isolation. Centralize model-independent prompts in `prompts.py` and request concise evidence-based explanations. Defer multi-agent and adaptive-trust policies.
4. **Visual agent.** For each of `qwen3.5:9b` and `qwen3.8:27b`, pair numerical-only and numerical-plus-image runs. Smoke-test actual image transmission and model compatibility before claiming visual results. Hold model, system prompt, tools, settings and acquisition constraints fixed except for required image transport. Always measure numerically through tools. Mock model responses in unit tests and test leakage, budgets and termination.
5. **Compare methods.** Use `evaluation.py` and thin runners for the five controls, deterministic policy and four model/modality combinations. Create a unique results directory per run. Never silently overwrite earlier runs or fabricate results. Save per-region CSV, aggregate JSON, settings, runtimes and JSONL decision traces with tool calls and action sequences. Plot error, cost and coverage. Explain helpful acquisitions, confident failures and abstentions.
6. **Deliver.** Prepare runnable public code, a reproducible README, the tradeoff plot, a 1–2 page summary and an approximately two-minute video by December 17, 2026 at 11:59 PM EST. Obtain approval before publishing.
