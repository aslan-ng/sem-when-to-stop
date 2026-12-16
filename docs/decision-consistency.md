# Decision consistency and tool use

## Protocol fixed before evaluating v0.7.0

Use the v0.5.0 splits, measurements, 5 pp tolerance, cross-fitted neighbors,
SE budget, matched controls and model options unchanged. Compare both
Qwen sizes in numerical and visual mode, one model at a time. Use archived
v0.5.0 runs as the original JSON baseline. Retain all three deterministic
gain cutoffs and both always-measure controls. This is exploratory because
the previous outcomes and contradictions motivated the intervention.

1. Revised JSON. Clarify acceptance versus purchase, with an independent
   reason code and one brief explanation. Keep the action binding. Count
   code/action mismatches without changing decisions. Check free text
   separately since a matching code does not prove semantic consistency.
2. Hybrid. Qwen can call inspect_bse once for normalized noise and contrast,
   acquire_se for a paid SE view, or stop_imaging. Python accepts the current
   measurement after stopping or after the SE purchase exactly when at least
   two of three training neighbors met tolerance. SE exhausts the budget.
   A missing, multiple, unknown or invalid call ends in a logged abstention.
   Do not count the mandatory BSE, automatic measurements or gate decisions
   as model tool calls. Log calls before dispatch and retain rejected requests.
3. Evaluate accepted MAE, coverage, both wrong-stop denominators, acquisition
   cost and the full-coverage error on the same purchases. Compare random
   allocations at identical fold cost across seeds 0–19 and random acceptance
   at matched fold counts. Preserve empty conditional errors as undefined.
   No test-label tuning or reranking. This compares complete policies since
   the hybrid also changes transport and permits a diagnostic read.

## Which tools does the agent actually call?

The interface changed between checkpoints. The [audit](../scripts/audit_tools.py)
reads recorded events. It distinguishes model proposals from executed tools,
Python's automatic BSE acquisition, and final decisions.

| Version | Qwen interface | Who measures and decides? |
|---|---|---|
| 0.1 and 0.2 | smolagents with three action tools | Python computes measurements and diagnostics automatically. Qwen can request a view, accept or abstain. |
| 0.3 | Structured JSON ranking | Python measures, validates the permutation and buys a fixed prefix. |
| 0.4 | No Qwen policy | Python executes fixed paths. |
| 0.5 | Structured JSON action | Python validates and executes acquire, accept or abstain. |
| 0.6 | Offline viewer | No model inference. |
| 0.7 revised | Structured JSON action, code and reason | Python validates the action and logs code disagreements. |
| 0.7 hybrid | Native Ollama function calls | Qwen chooses whether to inspect or buy SE. Python executes the tools and gates acceptance. |

The original [agent bindings](../src/sem_stop/agent.py) define additional
diagnostics, but the active smolagents allowlist only exposes the three
actions. Zero direct measurement calls therefore tell us nothing about
whether the model used those numbers in the supplied report.

| Completed historical runs | Regions | Extra acquire_view | accept_measurement | abstain |
|---|---:|---:|---:|---:|
| 0.1, four Qwen modes | 48 | 62 | 12 | 36 |
| 0.2, four Qwen modes | 48 | 4 | 27 | 21 |

The counts exclude 48 automatic BSE reads per version and an incomplete
0.1 run. Across the two versions, 36 of the requested extra views were
high-dwell BSE and 30 were low-dwell SE. Earlier experiments had different
measurements and action sets, so changes in call frequency cannot establish
a gain from using tools.

## Reproduce and review

Run the [README commands](../README.md#audit-agent-tools-and-decision-consistency).
The original v0.5.0 launcher still works without the consistency flag.
Each new model run produces its own settings, traces, per-region results
and scores. The v0.7.0 replay includes the new runs when available.

- In `traces.jsonl`, each step has an actor. The hybrid records the offered
  schemas by name, raw tool calls and executed name. An inspection appends
  its numerical result to the evidence sent in a fresh second request. The
  second request no longer offers inspection. The model sees the BSE crop
  in vision mode. If it buys SE, the gate uses the resulting measurement
  without sending another request to Qwen. Stop also hands control to the gate.
- `requested.*` counts proposed native calls, even ones that fail validation.
  `executed.*` counts validated dispatches. The auditor checks purchases
  against the scored path. `automatic_bse` counts initial observations and
  `measurements` counts observations used, including cache hits.
  `model_requests` counts inference calls. A single region can require two.
- A reason code is a model output. A code match cannot establish that a
  natural-language explanation is correct. The two post hoc text flags
  highlight “accepting current fraction” on an abstention and “stop imaging”
  on a purchase. These literal matches are prompts for human review. They
  can miss paraphrases or flag negations. Scoring always uses the actual
  action and the logs preserve the original explanation.

## Results on the 12 public regions

![Costs, coverage and accepted errors for original and revised policies](figures/sem-stop-v0.7.0-consistency.png)

The [original 9B runs](stopping.md) accepted no measurements. Revised
numerical 9B now accepts eight and revised visual 9B accepts four. Every
one of those accepted predictions exceeds 5 pp error. The hybrid gate
also accepts four wrong predictions in each 9B mode. The increase in
coverage therefore fails to deliver reliable stops.

| Policy | SE buys | Accepted | Wrong / all | Wrong / accepted | Accepted MAE (pp) | Full MAE (pp) | Cost (M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BSE only | 0 | 12 | 10/12 | 10/12 | 13.79 | 13.79 | 0.419 |
| Always SE | 12 | 12 | 7/12 | 7/12 | 10.27 | 10.27 | 0.839 |
| Deterministic, each cutoff | 4 | 4 | 4/12 | 4/4 | 18.41 | 15.67 | 0.559 |
| 4B revised numeric | 0 | 5 | 4/12 | 4/5 | 10.47 | 13.79 | 0.419 |
| 4B revised vision | 0 | 4 | 4/12 | 4/4 | 18.41 | 13.79 | 0.419 |
| 4B hybrid numeric | 2 | 4 | 4/12 | 4/4 | 18.41 | 16.57 | 0.507 |
| 4B hybrid vision | 12 | 2 | 1/12 | 1/2 | 9.90 | 10.27 | 0.839 |
| 9B revised numeric | 4 | 8 | 8/12 | 8/8 | 17.17 | 15.67 | 0.559 |
| 9B revised vision | 4 | 4 | 4/12 | 4/4 | 18.41 | 15.67 | 0.559 |
| 9B hybrid numeric | 4 | 4 | 4/12 | 4/4 | 18.41 | 15.67 | 0.559 |
| 9B hybrid vision | 4 | 4 | 4/12 | 4/4 | 18.41 | 15.67 | 0.559 |

Cost is mean dwell proxy in millions. Full MAE includes rejected estimates
along the same paths. Conditional MAE weights nonempty specimens equally.
For example, 4B revised numeric averages 18.41 pp on AsCast (four accepts)
and 2.54 pp on Q980_0h_WC (one accept). Only 9B revised numeric accepts any
Q980_9h_AC regions (four, 15.93 pp). All other accepted subsets in the
new policies come solely from AsCast.

Each policy had only one sampled purchase pattern at its exact fold costs
across 20 seeds. The 4B numerical hybrid bought both 0.5 µs SE views of
Q980_0h_WC. No other subset of its two 0.3 and two 0.5 µs views totals
1 µs per pixel. Other policies bought every view or none within a fold.
Thus random full-coverage MAE is identical for each plan. When acceptance
is also randomized at fixed counts the means change only for 4B revised
numeric (12.37 pp) and 4B hybrid vision (12.20 pp). These are tiny subsets.

## Native tool audit

| Hybrid mode | Model calls | inspect_bse | acquire_se | stop_imaging | Python accepts | Python abstains |
|---|---:|---:|---:|---:|---:|---:|
| 4B numeric | 12 | 0 | 2 | 10 | 4 | 8 |
| 4B vision | 24 | 12 | 12 | 0 | 2 | 10 |
| 9B numeric | 12 | 0 | 4 | 8 | 4 | 8 |
| 9B vision | 14 | 2 | 4 | 8 | 4 | 8 |

All 62 native requests were validated and dispatched. None triggered
fallback. Every inspection was followed by a purchase. The association
does not show that inspection caused the purchase. The 4B visual hybrid
always inspected and bought SE, with the same full-coverage result and
cost as always SE. In eight of its twelve purchase calls the explanation
explicitly recommended stopping. In AsCast Detail Nital, for example,
the agent requested acquire_se while saying “stop imaging instead.”
Execution followed the requested tool.

Of 56 revised JSON decisions, two 9B vision purchases carried the reason
code uncertain, reserved for abstention, while their prose supported purchase.
Conversely, numerical 9B accepted Q980_9h_AC Overview Nital with a matching
supported code despite zero hits. Code consistency and the reliability of
the underlying measurement are separate questions. Treat the explanations
as model outputs to audit, not as validated scientific justifications.
