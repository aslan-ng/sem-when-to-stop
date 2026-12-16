# Measurement and stopping results · 0.2.0 experiment

**The additional segmenters expanded the set of usable measurements. The
new decision policies failed to identify them reliably.** Keep v0.1.0 as
the reference for agent behavior. Treat the new risk scores as experimental.

## What changed

The [plan](measurement-plan.md) specifies how the four segmenters,
three-neighbor error estimate and acquisition forecast were evaluated.
Each run used the same 12 public HCCI regions in three held-out specimens.
Both Qwen sizes ran through local Ollama with a 5 pp tolerance, temperature
zero, seed 17 and a budget of 10.5 µs per pixel after low BSE. Visual runs
added the acquired PNGs. One run per condition was compared with completed
v0.1.0 runs. Multiple changes between versions prevent attribution of a
policy change to any single input. This is an exploratory comparison on
previously studied specimens.

## Measurement quality with a fixed input

Absolute fraction error in percentage points, with every region included.

| View | Fitted | Otsu | Adaptive | Gaussian mixture |
| --- | ---: | ---: | ---: | ---: |
| Low BSE | 20.06 | 15.67 | 15.87 | 14.99 |
| High BSE | 20.97 | 14.41 | 15.17 | 17.19 |
| Low SE | 28.61 | 22.87 | 24.84 | 30.31 |
| High SE | 20.41 | 30.78 | 28.53 | 18.75 |

On low BSE the mixture improved mean fraction error over Otsu by 0.68 pp.
Its mean mask IoU was lower (0.432 versus 0.480), and it met the 5 pp
target on two regions versus three for Otsu. No single fixed combination
beat the 14.26 pp training-mean control on mean fraction error.

The evaluator checked whether **any** candidate was within 5 pp for each
region. These counts require hindsight and cannot be used as policy scores.

| Views considered | Original two methods | All four methods |
| --- | ---: | ---: |
| Low BSE | 4/12 | 6/12 |
| Low BSE + low SE | 5/12 | 7/12 |
| Low BSE + high BSE | 5/12 | 8/12 |
| Both BSE + low SE | 6/12 | 9/12 |
| Low BSE + both SE | 6/12 | 9/12 |
| All four, beyond budget | 7/12 | 10/12 |

## Decisions on the public regions

Wrong stops are accepted measurements with error above 5 pp. Accepted
MAE averages within each specimen, then across nonempty specimens.
Mean cost includes abstentions in millions of µs × registered pixels.

| Policy | Version | Accepted | Wrong stops | Accepted MAE (pp) | Mean cost |
| --- | --- | ---: | ---: | ---: | ---: |
| Deterministic | 0.1 | 1/12 | 1 | 51.05 | 10.42 |
| Deterministic | 0.2 | 9/12 | 9 | 20.43 | 1.29 |
| Qwen 4B numerical | 0.1 | 1/12 | 1 | 50.90 | 0.42 |
| Qwen 4B numerical | 0.2 | 2/12 | 2 | 12.29 | 0.42 |
| Qwen 4B visual | 0.1 | 4/12 | 2 | 21.45 | 10.38 |
| Qwen 4B visual | 0.2 | 1/12 | 0 | 2.78 | 3.07 |
| Qwen 9B numerical | 0.1 | 4/12 | 2 | 17.92 | 9.55 |
| Qwen 9B numerical | 0.2 | 12/12 | 12 | 18.78 | 0.42 |
| Qwen 9B visual | 0.1 | 3/12 | 1 | 2.81 | 11.17 |
| Qwen 9B visual | 0.2 | 12/12 | 12 | 18.81 | 0.42 |

There were no fallback abstentions in the new runs. Both 9B runs accepted
the initial view on every region. In six cases a different method on that
same view met tolerance. The other six needed a different observation or
estimator to achieve a correct stop. The 4B visual run accepted one region
and skipped two entire specimens, so its 2.78 pp result describes one case.

### Why the risk estimates failed

A post-run diagnostic grouped all 48 initial predictions by how many of
their three matched training regions were within tolerance.

| Training hits | Held-out candidates | Within tolerance |
| ---: | ---: | ---: |
| 0 | 22 | 9 |
| 1 | 9 | 2 |
| 2 | 13 | 0 |
| 3 | 4 | 0 |

None of the 17 candidates with at least two hits met tolerance on the
held-out specimen. The groups contain repeated measurements of just 12
regions, so they provide no basis for reversing the rule. Similar image
statistics did not reliably identify similar errors here. The two training
specimens also limit the diversity of neighbors. Before relying on these
scores, test calibration on independent specimens.

### Examples from the traces

- **Shared bias.** On AsCast_Detail_Nital, fitted low BSE estimated 11.15%
  against a reference of 62.05%. Both new 9B runs accepted this measurement.
  In the offline audit, adaptive low SE estimated 62.049%, within 0.001 pp
  of the reference despite an IoU of just 0.596. Neither 9B run acquired SE.
- **Helpful upgrade.** On Q980_9h_AC_Detail_Nital the 4B visual policy
  selected high BSE with Otsu, reducing same-method error from 5.67 to
  2.78 pp. Its explanation incorrectly described an estimated 6.00 pp as
  within 5 pp. The result was accurate despite the arithmetic error.
- **Missed opportunity.** On Q980_9h_AC_Overview_Nital, 4B visual bought
  high BSE and low SE before abstaining. High BSE already had a fitted
  estimate within 1.10 pp. The prior 9B visual run had accepted it.

## Separate control for acquisition cost

The additional `legacy-pruned` control implements a logical shortcut to
the v0.1.0 deterministic rule. If the range across acquired views already
exceeds the tolerance for both original methods, the maximum-minus-minimum
range cannot shrink after another observation. An immediate abstention
preserves that rule's result.

It produced identical acceptance flags and accepted predictions on every
region while skipping seven high-dwell acquisitions. Observations fell from
34 to 27 and mean proxy cost fell from 10.42 to 4.31 million (58.7% less).
The single accepted estimate remained wrong. This control isolates a cost
saving from the separate reliability experiment.

## Reproduction

See the [run commands](../README.md#run-the-sequential-policies). Run
`python experiments/audit_measurements.py` for the fixed-view and training-hit
tables. Each completed policy run has a `summary.json` with per-specimen
outcomes and both wrong-stop denominators. The original settings and code
are in the `v0.1.0` tag. Keep the two result directories separate and pass
completed runs from both versions to `scripts/plot_comparison.py`.
