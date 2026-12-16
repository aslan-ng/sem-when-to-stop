# Can we identify which regions benefit from more dwell?

We gave each policy the same four low-dwell BSE crops of a held-out specimen
and asked it to choose two for high-dwell BSE. Every policy reports a fraction
on every region. This isolates acquisition from abstention. One ranking also
defines the zero-, one-, three- and four-upgrade comparisons.

## Protocol

- Use the [official split and score](evaluation.md). Hold out all four regions
  of one specimen. Repeat for all three specimens, averaging within each first.
  The same public data informed earlier experiments, so results are exploratory.
- Fit separate low and high pixel forests on the eight training regions. Sample
  8,192 aligned pixels per region without replacement. Use normalized intensity
  and Gaussian means, residuals, local standard deviations and Sobel gradient
  magnitudes at scales 1, 4 and 16 pixels. Use 48 trees, depth 14, minimum leaf
  size 8, seed 17 and a 0.5 probability threshold. The estimate is the mask area
  fraction. See [frozen settings](../configs/acquisition.yaml).
- Cross-fit between the two training specimens, training on one and predicting
  on the other in both directions. Fit standardized ridge regression (alpha 10)
  to the eight paired reductions in absolute error, in percentage points (pp).
  Inputs are low-view probability mass in the interval [0.4, 0.6), fine residual
  variation and normalized contrast. A positive prediction favors upgrading.
- The deterministic policy ranks by predicted gain. Qwen sees four anonymous
  reports with these features, predicted gains and fractions. Vision adds the
  four low BSE PNGs in order. Each model uses one structured Ollama JSON
  response per fold and mode with the same prompt and [options](../configs/agents.yaml).
  Python checks for a complete permutation before any upgrade. Invalid output
  stops the experiment. This single batch decision bypasses the sequential
  smolagents loop. An early tool-call attempt returned no call and was excluded
  before scoring. The paired runs use the same JSON schema throughout.
- Use the upstream cost-matched random comparator with seed 17 first, then
  the other seeds in 0–19. As in the starter, each seed is reused across folds,
  which can repeat the same subset indices. The offline audit independently
  enumerates every combination across folds to give the exact uniform mean
  and the best possible allocation given the labels. Neither enters a policy.
- Replay charges every low plus each selected high. An upgrade replaces that
  region's estimate with the high-view estimate. Only the evaluator reads
  held-out masks after plans are locked. See [run instructions](../README.md#run-the-supervised-acquisition-experiment).
  Each run saves settings, anonymized evidence and decisions with timing in
  `traces.jsonl`, per-region actions and cumulative costs in `roi_results.csv`,
  and fold metrics and random distributions in `summary.json`.

## Results on 12 public regions

All rows have full coverage. Wrong stops count errors above 5 pp, so the
denominators for all regions and accepted regions are both 12. Cost is mean
dwell proxy per region in millions. Each extra upgrade per four regions adds
0.25 observations per region and 2.62 million proxy units.

| Upgrades per four | Cost | Gain rule MAE (pp) | IoU | Wrong stops | Random MAE, 20 seeds | Exact uniform MAE | Best hindsight MAE |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.42 | 17.79 | 0.561 | 11 | 17.79 | 17.79 | 17.79 |
| 1 | 3.04 | 17.41 | 0.567 | 11 | 16.89 | 17.01 | 15.66 |
| 2 | 5.66 | 16.43 | 0.598 | 10 | 15.93 | 16.23 | 14.97 |
| 3 | 8.28 | 15.09 | 0.613 | 10 | 15.33 | 15.45 | 14.56 |
| 4 | 10.91 | 14.67 | 0.627 | 10 | 14.67 | 14.67 | 14.67 |

At two upgrades the random seed 17 MAE was 15.42 pp. Across seeds the
standard deviation was 0.44 pp and the range was 15.42–16.65 pp. The
216 possible allocations span 14.97–17.49 pp. Even the best choice with
access to labels would miss the [training mean of 14.26 pp](baseline-results.md).
The official Otsu gate reached 15.09 pp at this budget. The forest's
always-high error of 14.67 pp also exceeds Otsu's 14.41 pp. These comparisons
use the same full coverage. The [v0.2.0 sequential experiments](measurement-results.md)
allowed abstention and multiple estimators, so their conditional MAEs
answer a different question.

The biggest failure is AsCast Detail Nital. The low-view mask covers only
1.39% of pixels against a 62.05% reference, and the high-view error is still
60.85 pp. Conversely, upgrading Q980_9h_AC Detail Nital reduces error from
12.90 to 4.41 pp. A useful acquisition can rescue an individual estimate
even when systematic segmentation errors dominate the mean.

## Did the local models change the allocation?

![Cost and error for the forest, with paired Qwen results at half budget](figures/sem-stop-v0.3.0-acquisition.png)

Qwen3.5 4B and 9B produced identical rankings in numerical and vision modes
for every fold. Each visual request included four crops and used 4,103 more
input tokens than its numerical counterpart. This verifies image transport.
There was no measured advantage from adding images. The four matching runs
are correlated observations on the same three specimens.

| Two upgrades, full coverage | AsCast MAE | Q980_0h_WC MAE | Q980_9h_AC MAE | Macro MAE (pp) | IoU | Wrong stops |
|---|---:|---:|---:|---:|---:|---:|
| Predicted gain | 27.57 | 16.98 | 4.74 | 16.43 | 0.598 | 10/12 |
| Qwen, all four configurations | 27.57 | 14.87 | 4.74 | 15.72 | 0.604 | 10/12 |

At zero through four upgrades, Qwen MAE was 17.79, 17.55, 15.72, 15.23
and 14.67 pp. The advantage over predicted gain at two upgrades comes
entirely from Q980_0h_WC. Both models chose the two overview crops there.
The 4B numerical explanation interpreted a predicted gain of −4.12 pp as
a benefit even though the sign indicates predicted harm. The ordering happened
to help. This result offers weak evidence for reliable decision-making.
The next experiment should test whether a complementary low-dwell SE view
improves fraction estimation under the same held-out protocol before investing
in a more complex ranking policy.
