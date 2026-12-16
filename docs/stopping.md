# Adaptive stopping with low-dwell BSE and SE

## Protocol specified before the v0.5.0 runs

Use the [v0.4.0 settings](../configs/fusion.yaml) for BSE ridge initially
and the SE forest mask after purchase. These choices were informed by
previous public results. This is an exploratory evaluation on three specimens.
The SE estimate replaces the BSE estimate. No high-dwell exposures are legal.

For each held-out specimen, swap the other two specimens as training and
validation groups. Collect eight paired absolute errors. Estimate reliability
from the three nearest validation regions after standardization on those
eight rows. For BSE use fraction, normalized contrast and fine residual
variation. After SE use BSE fraction, SE mask fraction and SE mean probability.
Report mean error and hits within 5 pp. Estimate gain before purchase by
averaging paired BSE minus SE errors among the BSE neighbors. These empirical
frequencies have no guaranteed calibration. Refit the estimators on both
training specimens for the outer predictions.

The primary rule accepts with two or more hits. Otherwise it acquires low
SE if predicted gain exceeds zero and the extra dwell fits the 0.5 µs/pixel
allowance. It abstains when neither action applies. Repeat with gain cutoffs
of 2 and 5 pp. Each Qwen model receives the same numerical evidence and legal
actions in both modes. Vision adds only acquired PNGs. A malformed response
is logged and ends in abstention. Every decision concerns one region.

Compare each policy with always BSE and always SE. To separate acquisition
from abstention, also score each locked acquisition plan at full coverage
and compare with random SE subsets at identical total extra dwell per
specimen (upstream sampler, seed 17 then all other seeds in 0–19).
Separately randomize acceptance with the same accepted count per specimen
for each random plan. Keep all costs, including purchases before abstention.
Report both wrong-stop denominators and omit empty folds from conditional
metrics. Random controls are retrospective comparisons, never policy inputs.

## Reading the output

The [launcher](../experiments/run_stopping.py) saves a new directory per run.
Each model runs numeric and visual decisions sequentially via structured
Ollama JSON. Python controls the legal actions, computes the fractions and
executes purchases. The model receives neither region identifiers nor labels.
At the second decision it sees the current SE estimate and its reliability.
Visual requests include BSE followed by SE when purchased. The control uses
the same estimates. There is no model fine-tuning.

- `settings.json` contains the measurement, reliability and inference settings.
- `traces.jsonl` records the training time and one sequence per policy and
  region. Each step logs evidence, action, reason and cumulative cost.
  Measurement timings include cached computations on repeated paths. Compare
  the recorded model request times separately from the dwell proxy.
- `roi_results.csv` includes the final available estimate even after rejection
  for offline diagnostics. Filter on `accepted` for reported outcomes.
- `summary.json` gives official macro and specimen-level metrics. Policy
  names ending in `/full` retain all predictions on the same paths. The
  `/random/` and `/random_full/` entries contain seed-level comparators.
  The two random distributions in each policy summary use all 20 seeds.
  The [report utility](../scripts/report_stopping.py) checks per-specimen
  costs and coverage and counts distinct sampled purchase plans.

## What happened to the deterministic rule?

All three gain thresholds produced identical actions. On AsCast, the rule
accepted all four BSE predictions. Every one missed the 5 pp tolerance.
For Detail Nital, three of three training neighbors were within tolerance,
yet the BSE estimate was 24.56% against a 62.05% reference. On Q980_0h_WC,
the rule bought SE four times and then abstained every time. On Q980_9h_AC,
it declined every region without buying SE. Only AsCast contributes to
the conditional MAE. The four purchases increased full-coverage error from
13.79 to 15.67 pp. The training reliability estimates transferred poorly
across specimens.

The exact-cost random comparator for this rule is degenerate. Within each
specimen the rule bought either all SE views or none. Every seed therefore
reproduces the same purchases. The same issue applies to randomized acceptance
where a specimen has zero or four accepted estimates.

## Qwen 4B

The numerical policy rejected every estimate. Vision accepted two SE
measurements on Q980_0h_WC, after the same four purchases as the numerical
policy. The two accepted errors were 0.13 pp (Overview Nital) and 7.20 pp
(Detail Nital). Their mean of 3.66 pp conceals a wrong stop in one of two
decisions. Both had only one training neighbor within tolerance. Randomly
accepting two regions from this specimen averaged 12.64 pp over 20 seeds,
with a range of 3.66–21.67 pp. There are only six possible pairs. This is
weak evidence for visual selection and gives no evidence of better acquisition.

## Comparison on all 12 regions

![Proxy cost, coverage and conditional error for each policy](figures/sem-stop-v0.5.0-stopping.png)

| Policy | SE purchases | Accepted | MAE (pp) | Wrong / all | Wrong / accepted | Mean cost (millions) |
|---|---:|---:|---:|---:|---:|---:|
| BSE ridge only | 0 | 12 | 13.79 | 10/12 | 10/12 | 0.419 |
| Always buy SE | 12 | 12 | 10.27 | 7/12 | 7/12 | 0.839 |
| Gain cutoff 0, 2 or 5 pp | 4 | 4 | 18.41 | 4/12 | 4/4 | 0.559 |
| 4B numerical | 4 | 0 | — | 0/12 | — | 0.559 |
| 4B vision | 4 | 2 | 3.66 | 1/12 | 1/2 | 0.559 |
| 9B numerical | 4 | 0 | — | 0/12 | — | 0.559 |
| 9B vision | 4 | 0 | — | 0/12 | — | 0.559 |

Both 9B modes abstained everywhere. No malformed responses triggered fallback
in either model. All adaptive policies bought the same four SE images from
Q980_0h_WC. Keeping all estimates on those paths gives 15.67 pp MAE, worse
than BSE alone despite spending more. Every cost-matched seed reproduces this
allocation. These runs do not demonstrate an adaptive acquisition advantage.

The [v0.4.0](fusion.md) always-SE control remains the lowest-error full-coverage
choice here. Only always SE and 4B vision have accepted masks throughout their
accepted subsets, with mean IoU 0.436 and 0.670 respectively. Those subsets
differ substantially. The next useful test would measure how often reliability
estimates transfer to genuinely new specimens before relying on them to stop.
