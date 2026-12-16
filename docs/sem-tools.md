# SEM tools and decisions

The agent decides whether another observation is worth its cost. It can
select a view and segmentation method, but it cannot enter a fraction.
Here, confidence refers to evidence of measurement
stability. There is no calibrated probability that an estimate is correct.

## Evidence from one observation

Each new image triggers all five scientific tools. They reuse
[ThresholdModel](../src/reliable_sem/core.py) and its features. Both polarities
and the fitted thresholds are estimated on training specimens for each view.
The Otsu threshold is recomputed from the acquired image. Intensities are
normalized using the image's 1st and 99th percentiles and clipped to [0, 1].

| Tool | Output and interpretation |
| --- | --- |
| `measure_carbide_fraction` | Fraction of pixels assigned to eutectic carbide by fitted and Otsu segmentation. Each value is in [0, 1]. |
| `estimate_image_noise` | Standard deviation of the residual after Gaussian smoothing with sigma 1 pixel. Fine structure can contribute as well as noise. |
| `estimate_image_contrast` | Standard deviation of normalized intensity. Zero contrast makes the residual-to-contrast ratio undefined. |
| `estimate_threshold_sensitivity` | Absolute change in area fraction in percentage points between thresholds 0.04 below and above the selected threshold. |
| `compare_segmentation_methods` | Disagreement in percentage points and IoU between the two predicted masks. Neither mask is a reference label. |

The tool code in [tools.py](../src/sem_stop/tools.py) is usable independently of
smolagents. [make_tools](../src/sem_stop/agent.py) binds all eight tools to
one episode. The default agent receives the complete report automatically.
It chooses among the three actions below, avoiding calls to recalculate
quantities already in the report.

## Actions and stopping

- `acquire_view(view)` requests an affordable view through upstream replay.
  The initial low BSE view is already charged. Repeated requests reuse cached
  measurements. Each new view updates the cross-view range per method.
- `accept_measurement(view, method, reason)` selects an acquired view and
  either `fitted` or `otsu`. The evaluator scores the cached prediction.
- `abstain(reason)` ends the episode without a reported estimate.

Only the first proposed call in a batch executes. After each step the model
receives all acquired measurements, updated costs and the remaining choices.
Six unsuccessful steps or an early free-text answer without a terminal tool
cause a recorded fallback abstention. Inspect `fallback_abstentions` separately
from deliberate refusals. Model explanations can contain arithmetic mistakes.
The tool outputs and recorded choices are authoritative.

The [uncertainty report](../src/sem_stop/uncertainty.py) uses the maximum of
method disagreement, threshold sensitivity and the available cross-view range
for each method. A missing second view supplies no agreement evidence.
The deterministic control accepts a measurement with instability at most
5 pp and noise/contrast at most 0.5. Otherwise it tries low SE, high BSE,
then high SE as the remaining budget allows. These are heuristic settings.
The model receives the same diagnostics and makes its own decision.

## How to audit a result

Join `traces.jsonl` and `roi_results.csv` by region after evaluation. The first
trace event records the mandatory low BSE observation. Each inference records
the names of attached images, tool proposals and elapsed seconds. Compare the
selected fraction with the original report. Check costs even for abstentions.
Only the evaluator receives the held-out mask.

A useful failure example from the public run is `AsCast_Detail_Nital`.
Low BSE gave about 11.15% fitted and 11.00% Otsu, yet the reference was
62.05%. The two methods can share a systematic bias. Do not use this example
to tune a threshold or place its label in a prompt. Use training specimens
for any future calibration and keep the three held-out folds intact.

On `Q980_9h_AC_Overview_Nital`, the 9B numerical policy requested low SE and
then high BSE. It accepted high BSE with Otsu. In the same fold, low BSE
with Otsu had 13.06 pp absolute error and high BSE had 1.92 pp. This was
a helpful upgrade even though the cross-view range was large. A large
difference tells us the predictions changed but cannot establish which one
was better. Both examples are post-decision diagnostics.
