# Adaptive SE replay and measurement checks

This study keeps the previously selected MAE recipes and mask thresholds fixed.
A case starts from low-dwell BSE. With BSE alone, its estimate is the tuned
MicroNet mask. After a low-dwell SE request, its estimate comes from the
centered Forest + MicroNet blend, with 25% BSE and 75% SE detector weight.
Both saved endpoints are evaluated on the reference crop.

## Research basis

- **Measurement stability.** [Bouthillier et al.](https://arxiv.org/abs/2103.03098)
  distinguish variation due to training randomness from data variation.
  We reuse the seed 17 outer predictions and refit the locked outer recipes at
  seeds 41 and 73. The outer specimen groups stay fixed. Separately, we hold
  out both a specimen and the Zeiss Gemini instrument and use its registered
  10 kV BSE/SE pairs. The Zeiss images are excluded from refitting. Earlier
  recipe selection was conducted on the public corpus and could use Zeiss
  images from the training specimens in the extra-view arm.
  [Grouped validation](https://link.springer.com/article/10.1186/1471-2105-7-91)
  keeps selection separate from evaluation. The [HCCI archive](https://zenodo.org/records/21931379)
  supports the instrument shift on the same material states. The [RPV carbide
  dataset](https://rodare.hzdr.de/record/4124) documents SE/InLens pairs on different steels.
  The [16%-Cr HCCI archive](https://zenodo.org/records/17722651) lists BSE and ETD
  acquisitions in its README under separate image identifiers and preparation
  conditions. The README gives no registration manifest for paired low-dwell BSE/SE
  views or their common target masks.
  Independent BSE/SE pairs of new HCCI specimens remain the target for external validation.
- **Buying SE.** [SmartEM](https://www.nature.com/articles/s41592-025-02929-3)
  uses information from a first scan to guide selective rescanning. [Saar-Tsechansky
  et al.](https://pubsonline.informs.org/doi/abs/10.1287/mnsc.1080.0952) frame acquisition
  around expected improvement per cost, and the [IJCAI AFA survey](https://ijcai.org/proceedings/2026/860)
  describes one-step and sequential variants. Our two rules use either absolute
  BSE area disagreement between the models or a ridge estimate of the signed
  reduction in area error. Its three inputs are BSE disagreement, normalized
  contrast and fine residual variation. Ranking at a fixed quota uses predicted
  gain divided by SE cost. Pointwise rules instead apply fixed per-region thresholds.
- **Reporting a result.** [SelectiveNet](https://proceedings.mlr.press/v97/geifman19a.html)
  motivates reporting coverage alongside risk, and [regression with cost-based
  rejection](https://arxiv.org/abs/2311.04550) formalizes the reject action.
  We fit a small empirical absolute-error predictor for each acquisition state,
  using its model disagreement and share of pixels close to the mask boundary
  in score space. We evaluate ranked coverage and fixed score thresholds
  after locking acquisition. Any imaging cost incurred before an abstention is charged.

## Protocol

Each outer fold uses eight cross-fitted training-region predictions to fit the
gain and risk regressions. For each training specimen, the fixed endpoint
models train on the other training specimen, with any permitted archive
examples from that specimen. Prediction provenance is checked before fitting
the policy. Each held-out acquisition rule sees only BSE features and the
known price of SE. Held-out labels score the locked choices.

Compare full-coverage BSE-only and always-SE endpoints, ranking at 1/2/3 SE
requests per four regions, and pointwise rules. For each acquisition the
random reference enumerates all allocations matching both count and dwell cost,
either per specimen or pooled over the 12 cases. Per-specimen matches can be
degenerate with only four regions. The pooled reference also includes the
best attainable MAE and count with the labels revealed as separate retrospective
upper bounds on policy performance at that cost. Selective reporting keeps the imaging
allocation fixed, and compares ranked coverage to all equally large random
retained sets. The 5/10/15 pp risk thresholds are empirical cutoffs on expected
absolute error; the scores do not estimate a calibrated probability of a wrong stop.

## Reproduce

Run from the repository root with the prepared dataset, archived tuning results
and the verified HCCI ZIP and MicroNet checkpoint from the
[experiment handoff](experiment-report.md).

```sh
python experiments/prepare_adaptive_measurements.py --mode crossfit --seed 17 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/adaptive-crossfit-17
python experiments/run_adaptive_policy.py --prepared results/adaptive-crossfit-17 \
  --out results/adaptive-policy-17
python experiments/prepare_adaptive_measurements.py --mode replicate --seed 41 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/adaptive-replicate-41
python experiments/prepare_adaptive_measurements.py --mode replicate --seed 73 \
  --archive "$hcci_archive" --weights "$micronet_weights" --out results/adaptive-replicate-73
python experiments/run_adaptive_instrument_check.py --archive "$hcci_archive" \
  --weights "$micronet_weights" --out results/adaptive-zeiss
python experiments/run_adaptive_policy.py --prepared results/adaptive-crossfit-17 \
  --gain-target hits --out results/adaptive-hit-gain-check
```

## Results on 17 December 2026

### Fixed measurement

| Test | Forest + SE MAE | Forest within 5 pp | BSE-only MicroNet MAE | BSE within 5 pp | Two-view blend MAE | Blend within 5 pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Helios, seed 17 | 10.27 | 5/12 | 13.37 | 2/12 | 8.85 | 7/12 |
| Helios, seed 41 | 10.90 | 5/12 | 14.14 | 4/12 | 7.66 | 6/12 |
| Helios, seed 73 | 10.76 | 5/12 | 17.32 | 3/12 | 8.33 | 5/12 |
| Zeiss, seed 17 | 29.82 | 0/12 | 24.76 | 1/12 | 29.38 | 0/12 |

On Helios, the blend lowered MAE relative to the same-seed Forest reference in
all three runs. Its tolerance count was equal or higher. On Zeiss, the two-view
blend predicted less than 5% carbide in 7/12 regions and had a signed error
averaging −29.38 pp. The SE Forest exhibited a similar collapse. The Zeiss
overview pixel size is about 74.4 nm versus 104.2 nm in the Helios benchmark.
Contrast and physical scale are both plausible contributors and were not
isolated here.

[Raw endpoints by seed and instrument](../results/adaptive-policy-17/measurement_checks.json)

### SE acquisition

All rows report 12 estimates. Random scores below are exact means at matched
cost and request count **within each specimen**. The acquisition JSON also
contains the pooled matches and retrospective oracle.

| Rule | SE requests | Cost vs. always SE | MAE | Within 5 pp | Matched random MAE | Matched random within |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always BSE | 0 | 50.0% | 13.37 | 2/12 | — | — |
| Always SE, two-view blend | 12 | 100.0% | 8.85 | 7/12 | — | — |
| Disagreement, quota 2 per specimen | 6 | 72.9% | 9.56 | 2/12 | 10.57 | 3.50/12 |
| Predicted MAE gain, quota 1 per specimen | 3 | 61.5% | 10.56 | 4/12 | 11.42 | 4.50/12 |
| Predicted MAE gain, quota 2 per specimen | 6 | 75.0% | 11.23 | 3/12 | 11.11 | 4.50/12 |
| Predicted MAE gain, pointwise positive | 8 | 85.4% | 11.59 | 5/12 | 12.40 | 5.00/12 |

The two-view blend at full cost remains the reference for preserving correct
stops. The disagreement rule at quota 2 improved MAE against both random
references, while its count fell below both. At exactly that pooled cost and
six SE requests, retrospective enumeration reached **7/12** using reference
labels. This demonstrates headroom for acquisition selection on these data.

The **exploratory hit-gain check** changed the target to the difference between
the two within-tolerance indicators and kept the same inner split and BSE
features. Its pointwise-positive rule used **5 SE images**, **69.8% of the
always-SE acquisition cost**, and had **5/12** within tolerance at **10.45 pp
MAE**. The exact within-specimen random average was also **5/12** at **11.11 pp
MAE**, based on only two matching allocations.

[All acquisition rules and exact comparator results](../results/adaptive-policy-17/acquisition.json) ·
[Exploratory hit-gain outcomes](../results/adaptive-hit-gain-check/acquisition.json)

### Selective reporting

With acquisition fixed to always SE, reporting the six lowest-risk cases
gave **3/6** within tolerance at **9.17 pp** conditional MAE. Retaining all
12 gave **7/12** at **8.85 pp**, and uniformly retaining six averaged **3.5/6**
at **8.85 pp**. With the ridge-gain acquisition quota of two SE views per
specimen, reporting the six lowest-risk cases gave **2/6** within tolerance
and **14.35 pp** MAE. The exact random six-case comparison averaged **1.5/6**
and **11.23 pp**. These curves show why the learned score remains an
experimental ranking and should not be used as an automatic reporting rule.

[All coverage points and random comparisons](../results/adaptive-policy-17/selective_reporting.json) ·
[Acquisition and coverage curves](../results/adaptive-policy-17/replay-curves.png)
