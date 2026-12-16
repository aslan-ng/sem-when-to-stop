# Low-dwell detector fusion

## Protocol fixed before the v0.4.0 run

The primary comparison is fused ridge regression versus the mean fraction
of the eight training regions, using full-coverage macro MAE in percentage
points. The previous training-mean result was 14.26 pp. Test each specimen
once with both other specimens for training. These are exploratory results
on the same three specimens used in previous rounds.

Acquire low BSE first. For SE and paired methods buy low SE within an extra
0.5 microseconds per pixel. SE alone means the estimator ignores BSE pixels
after paying for them. No high views, adaptive decisions or abstention.
Use the recorded dwell and common crop, and count errors above 5 pp.
The [configuration](../configs/fusion.yaml) fixes the budget and model settings.

Compare BSE alone, SE alone and registered channel concatenation with three
estimators per input. Reuse the v0.3.0 pixel features and forest parameters.
The hard mask uses probability >= 0.5. The soft estimate averages pixel
probabilities. Only the hard mask has a segmentation IoU.

Direct ridge regression uses one observation per region. Summarize each
normalized intensity and multiscale feature channel by its mean and standard
deviation. Include intensity deciles and, for paired images, the correlation
of corresponding feature channels. Standardize using training rows only.
Set ridge alpha to feature count to keep regularization comparable as the
number of channels changes. Clip predicted fractions to [0, 1].
Record inner validation MAE by swapping the two training specimens, without
using this diagnostic to select models or adjust predictions.

## Public HCCI results

The primary fused ridge estimate improved on the training mean on all three
held-out specimens. Macro MAE fell by 2.43 pp (17%). It also improved on
BSE-only ridge by 1.95 pp. The SE-only ridge estimate had lower macro error
than the paired estimate, so these data do not establish an advantage from
combining detectors over using SE alone.

![Macro MAE and the primary comparison by specimen](figures/sem-stop-v0.4.0-fusion.png)

Each specimen column reports MAE in percentage points. Coverage is 100%,
so both wrong-stop denominators are 12. The mean cost proxy per region was
0.419 million for one view (training mean and BSE) and 0.839 million for
two views (SE and fused). These costs exclude computation.

| Estimator | AsCast | Q980_0h_WC | Q980_9h_AC | Macro MAE | IoU | Wrong stops |
|---|---:|---:|---:|---:|---:|---:|
| Training mean | 17.91 | 8.33 | 16.53 | 14.26 | — | 12 |
| BSE ridge | 18.41 | 7.02 | 15.93 | 13.79 | — | 10 |
| SE ridge | 18.04 | 6.90 | 8.79 | 11.25 | — | 9 |
| Fused ridge | 15.83 | 6.82 | 12.84 | 11.83 | — | 10 |
| BSE mask | 27.35 | 18.76 | 7.25 | 17.79 | 0.561 | 11 |
| SE mask | 12.98 | 12.67 | 5.18 | 10.27 | 0.436 | 7 |
| Fused mask | 27.09 | 14.20 | 6.31 | 15.87 | 0.588 | 9 |
| BSE mean probability | 23.00 | 20.79 | 7.90 | 17.23 | — | 11 |
| SE mean probability | 12.38 | 11.36 | 8.07 | 10.60 | — | 9 |
| Fused mean probability | 22.12 | 15.15 | 5.76 | 14.35 | — | 10 |

The SE mask achieved the lowest observed fraction MAE in this comparison,
but had the lowest mask IoU. False positives and false negatives can cancel
in an area estimate. Seven of its twelve errors exceeded 5 pp. Fused ridge
exceeded that tolerance ten times, including a 35.10 pp miss on AsCast Detail
Nital. These errors limit the case for accepting measurements automatically.

The BSE mask reproduced all twelve [v0.3.0](acquisition.md) low-view predictions.
Acquiring SE for every region costs about 7.7% of the proxy for always
upgrading to high BSE. This comparison tests fixed measurement paths only.
A future stopping experiment should compare selective SE purchases against
always buying SE and cost-matched random choices. Because these results have
already been inspected, any method selected from this table needs independent
validation before claiming generalization.

