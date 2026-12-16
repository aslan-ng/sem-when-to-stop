# SEM tools and decisions

The policy decides which view to buy and which measured fraction to accept.
Python keeps the masks, charges each distinct acquisition and locks the
terminal decision. The agent cannot enter a fraction or retrieve a reference.

## What the four measurements mean

[measure_carbide_fraction](../src/sem_stop/tools.py) computes all four
candidates once per acquired image. Intensities use the upstream 1st and
99th percentile normalization. All outputs are pixel fractions in [0, 1].

| Candidate | How it assigns carbide pixels |
| --- | --- |
| `fitted` | Upstream threshold and bright/dark orientation fitted on training regions. |
| `otsu` | Upstream image-specific Otsu threshold with training-fitted orientation. |
| `adaptive` | Smooth with a one-pixel Gaussian and compare to an equal blend of the local mean and global Otsu threshold. |
| `gmm` | Fit two diagonal Gaussians on smoothed intensity and local texture, then assign every pixel to the higher posterior component. |

Both new methods use the Otsu orientation learned for that view on the
training specimens. They can still share a systematic polarity error.
The [segmenters](../src/sem_stop/segmentation.py) use a 65-pixel local
window for the adaptive threshold and a 9-pixel standard deviation for
texture. EM runs deterministically on a regular grid with a target of
16,384 samples. The final classification uses the full crop.

Each observation includes these diagnostics.

- **Noise and contrast.** Standard deviations of the high-frequency
  residual and normalized intensities, respectively. Fine structure
  can also contribute to the residual. A constant image cannot be accepted.
- **Sensitivity.** Change in estimated percentage points (pp) for ±0.04
  perturbations at the decision boundary. For the mixture, only the
  intensity coordinate shifts, leaving texture and mixture parameters fixed.
- **Morphology.** Eight-connected components per million pixels, fraction
  of segmented area in the largest component and fraction of horizontal
  or vertical neighbor pairs with different mask assignments. These describe
  the predicted mask in pixel units.
- **Agreement.** Fitted/Otsu fraction difference and predicted mask IoU,
  range across the four estimates and signed differences between every
  pair of acquired views. Agreement does not prove either mask is correct.

## How the policy estimates risk and acquisition value

[RiskModel](../src/sem_stop/uncertainty.py) fits each outer fold independently.
It fits the upstream predictors on training specimen A and records errors on
B, then reverses the roles. Each training region contributes one aligned row
with descriptors and errors across the four views. The outer predictors
are refitted on both training specimens. Only the evaluator reads held-out
labels after a decision.

For a new region, match the three nearest training rows by Euclidean distance
using training-standardized descriptors from acquired views only. Include
paired fraction differences when both views are available. Drop invariant
columns. All alternatives are compared on the same neighbors. Recompute
the matches when evidence changes.

| Report field | Interpretation |
| --- | --- |
| `hits` | Count of neighbors within 5 pp for this particular method and view. |
| `mae_pp` | Mean absolute fraction error among those neighbors. |
| `loss_pp` | Mean error after adding 5 pp for each error above 5 pp, before averaging. |
| `gain_pp` | Lowest current mean loss minus lowest forecast mean loss on the proposed new view. |
| `gain_per_million_cost` | Forecast gain divided by the incremental replay cost in millions of µs × pixels. |

The tolerance and miss penalty share the configured tolerance. For a possible
upgrade, use the training errors for that view, with neighbors chosen from
current evidence. Take the best **mean** across methods after averaging.
The gain is a one-step heuristic. It omits the informational benefit of
learning that a previous measurement was wrong. Three neighbors from only
two specimens cannot establish calibrated probabilities.

## Actions and stopping

[The smolagents bindings](../src/sem_stop/agent.py) supply all diagnostics
automatically and expose three decision tools.

- `acquire_view(view)` requests a permitted view through replay. Low BSE
  is charged initially and repeated reads use the cache.
- `accept_measurement(view, method, reason)` locks an existing prediction
  from an acquired view. The evaluator scores the cached fraction and mask.
- `abstain(reason)` ends the episode without an accepted measurement.

Only the first proposed call in a batch executes. A missing terminal call
at the step limit or an early free-text answer causes a fallback abstention.
Transport failures stop the run. Inspect `fallback_abstentions` separately.
Check model explanations against tool outputs, since arithmetic can be wrong.

The default deterministic policy accepts the lowest-loss nonconstant candidate
with at least two hits. Otherwise it requests the highest positive gain per
unit cost or abstains. Qwen sees the same diagnostics but can choose a
different action. The separate `legacy-pruned` control uses only the original
fitted and Otsu rule. It abstains early if both cross-view ranges exceed
tolerance. Neither range can shrink after another acquisition.

## Audit a run

Join `traces.jsonl` to `roi_results.csv` by region after evaluation. Each
acquisition event includes the complete state in `result`. Inspect
`observed[view].candidates[method]`, `change_pp` and `available` at the
time of the decision. Model requests round the diagnostics to five decimal
places and attach only acquired PNGs in visual mode. Scoring uses full
precision. Never feed traces, audit files or scored examples to a policy.

Run `python experiments/audit_measurements.py` separately to inspect all
16 method and view combinations per region. It writes `candidates.csv`
and `audit.json` under a new results directory. The audit uses reference
labels and can inspect unacquired views. Its hindsight counts describe
whether a candidate existed. They are **not achieved coverage**. Acquiring
every view on one region would exceed the default budget.

See the [experiment plan](measurement-plan.md) for fixed settings and the
[comparison](measurement-results.md) for successes and failures.
