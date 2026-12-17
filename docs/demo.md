# SEM-STOP offline replay · v0.7.1

The dashboard replays saved decisions. Its reference annotations and scores
are evaluator data. The HTML contains them locally so it can work offline.
The replay screen defers their display until the terminal action. The policy
comparison and experiment screens show completed results.

## Build and open

Follow [setup and data preparation](../README.md#set-up-the-project) first.
From the repository root, run the following commands as needed.

```sh
# Required only if there are no saved v0.5.0 stopping runs
python experiments/run_stopping.py

# Optional, run sequentially with local Ollama and the agents extra
python experiments/run_stopping.py --model qwen3.5:4b
python experiments/run_stopping.py --model qwen3.5:9b

# Generate the standalone HTML and open it on macOS
python scripts/build_demo.py
open results/sem-stop-v0.7.1.html
```

The builder discovers the most recently modified completed summary for each
version and model, including CPU runs, under `results/`. Use `--runs CPU_DIR MODEL_DIR ...` to pin
specific stopping runs, `--data` and `--results` for other directories, and
`--output results/another-demo.html` for a new file. Existing output files
are protected. No images or result directories are needed to view the built
file. No inference server is needed to build from saved runs.

The builder fits the two v0.5.0 estimators anew on each training fold to
reconstruct the pixel masks. It checks the recorded fractions, proxy costs,
terminal actions, reference fractions and SE mask IoU before export. These
checks verify aggregate agreement with the saved records. The original
per-pixel predictions were not archived. Use the original scientific
environment for reproducibility. The [source data and attribution](../data/README.md)
cover the registered crops and approximate annotations.

## Choose a policy

Replay and Compare policies offer up to five choices. Only recorded
configurations appear. The first three work with the CPU run alone.

| Policy | Who makes the decision? |
|---|---|
| BSE Only | Always accept the first BSE regression estimate. |
| Always Acquire SE | Buy SE and accept its mask fraction. |
| Rule-Based | Apply the training-neighbor rule with the 0 pp gain cutoff. |
| AI Agent | Qwen decides whether to buy SE, accept or abstain. |
| AI Agent + Reliability Gate | Qwen controls imaging. Python accepts when at least two of three training neighbors met tolerance. |

For either AI policy choose **Model** (Qwen 3.5 · 4B or 9B) and **Input**
(Measurements Only or Images + Measurements). The two original Qwen commands
above supply AI Agent. Repeat them with `--consistency` before building to
include AI Agent + Reliability Gate. See the [tool study](decision-consistency.md).

**Compare policies → All regions** shows every available combination of
policy, model and input (11 rows with both model runs from each version).
Check marks highlight the selections above. Changing either card keeps all
rows visible.

**Experiments** retains the full record, including the 2 and 5 pp gain
cutoffs and the Revised prompt experiment. Hybrid in the historical results
means AI Agent + Reliability Gate. Numeric means Measurements Only.
Vision means Images + Measurements.

Model explanations are recorded verbatim and may contradict the action.
Select **Tool audit · 4B** for a recorded diagnostic request and SE purchase.
**Compare policies** also reports tool totals across regions. The flag counts
literal mentions of “stop imaging” on purchase requests, for human review.
Older experiment tables appear only when those local summaries exist.
For overlapping historical entries, the latest modified summary wins.
The version 0.3 table uses two upgrades per specimen and seed 17 for
the random comparator. See [the batch analysis](acquisition.md) for all
budgets and the random distribution. CSV export includes the current
scope, displayed metrics and source run names.

## A two-minute walkthrough

1. **0–30 seconds.** Select **Overview · vision**. The Qwen 4B policy sees
   low-dwell BSE, with zero of three training neighbors within 5 percentage
   points. Read the recorded acquisition decision and advance to SE.
2. **30–60 seconds.** Toggle the mint SE mask, then reveal the amber reference.
   The Overview Nital estimate differs by 0.13 pp. Toggle between the two
   layers. The BSE ridge estimate has no segmentation mask. Click the image
   to zoom. The estimate card always follows the most recent acquisition.
3. **60–90 seconds.** Select **Detail · vision** and advance. The same policy
   accepts with a 7.20 pp error. Open **Compare policies** to review the
   deterministic abstention on that region. Both paths paid for SE.
4. **90–120 seconds.** Open **Experiments**, choose full coverage and inspect
   the training mean and low-dwell SE mask. Return to all policies to show
   why the 4B conditional error alone is misleading. The 9B policies accepted
   no estimates. Empty conditional errors are shown as dashes.

## Where the project landed

Selected results on 12 HCCI regions from three held-out specimens. Cost is
mean dwell proxy per region in millions. MAE averages accepted errors within
each specimen and then averages nonempty specimens. Wrong stops exceed 5 pp.

| Checkpoint and policy | Accepted | Wrong / accepted | MAE (pp) | Cost |
|---|---:|---:|---:|---:|
| [0.1 training mean](baseline-results.md) | 12 | 12/12 | 14.26 | 0.419 |
| [0.1 Qwen 9B vision](measurement-results.md) | 3 | 1/3 | 2.81 | 11.167 |
| [0.2 deterministic](measurement-results.md) | 9 | 9/9 | 20.43 | 1.293 |
| [0.3 Qwen 4B vision, half budget](acquisition.md) | 12 | 10/12 | 15.72 | 5.662 |
| [0.4 fused ridge](fusion.md) | 12 | 10/12 | 11.83 | 0.839 |
| [0.4 SE mask](fusion.md) | 12 | 7/12 | 10.27 | 0.839 |
| [0.5 Qwen 4B vision](stopping.md) | 2 | 1/2 | 3.66 | 0.559 |
| [0.5 Qwen 9B vision](stopping.md) | 0 | — | — | 0.559 |

The best observed full-coverage fraction MAE came from always buying low-dwell
SE after BSE. All v0.5.0 adaptive policies purchased the same four SE views.
Accepting every estimate on those paths would give 15.67 pp MAE. Selection
explains the lower conditional error. This evidence does not establish an
adaptive acquisition advantage. All checkpoints reuse a small public dataset
with different budgets and acceptance rules. The demo adds no new test data.
