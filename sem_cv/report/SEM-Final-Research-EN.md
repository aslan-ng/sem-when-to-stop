# Better measurement, weak stopping rules: carbide area fraction from fast SEM images

Final research report of the two approaches in `sem_cv/` and `sem_policy/`. Microscopy Hackathon 3, challenge 3.19, "Know When to Stop". December 2026.

## Abstract

After one fast scanning electron microscope (SEM) image, an operator has to accept the measurement, take another image, or hand the region to an expert. We study this decision on archived images of high-chromium cast iron, where the quantity is the area fraction of eutectic carbide. Twelve regions from three specimens are used, and one complete specimen is held out at a time.

The original method reads a backscattered (BSE) and a secondary electron (SE) image with one model. Its mean error is 15.00 percentage points (pp), worse than the 14.26 pp of a guess that ignores the image. Separate models for the two detectors lower the error to 10.68 pp at the same scan cost. Replacing the classical SE models in this fusion by a fine-tuned MicroNet network lowers it to 7.70 pp, with a lower error in all three specimens. The network alone was our locked primary test. It improves the area by only 0.85 pp, below the limit of 1 pp that we had set, although its masks are much better. The two kinds of model make different mistakes, and averaging their scores removes part of them.

A better measurement lowers the error of nearly every way to spend a fixed budget. The rules that choose where to spend it do not improve: buying by predicted gain or by predicted risk is worse than the average of all equal-cost plans with each of the 45 new measurements we tried. Handing back the region with the highest predicted risk does not make the accepted values reliable either. With the recommended fusion, 7 of 12 accepted values are still off by more than 5 pp. All methods were developed and compared on the same three specimens, so every result here is exploratory.

## 1. Research questions

1. How accurately can fast SEM images give the carbide area fraction of a specimen that the model has never seen?
2. What does a second detector add, and does it matter how the two images are combined?
3. Does a network pretrained on other microscopy images add information that classical pixel models miss?
4. If only half of the regions can get a second image, can a rule choose them better than chance?
5. Can a predicted risk tell which values should not be accepted?

Questions 1 to 3 belong to approach A (`sem_cv/`), which compares measurements for fixed imaging plans. Questions 4 and 5 belong to approach B (`sem_policy/`), which decides where to spend a budget and which region to hand back.

## 2. Background

High-chromium cast iron is used where parts have to resist wear. Its hard phase is eutectic carbide, and the share of the surface covered by it is a common quality number. In an SEM, the backscattered signal follows the mean atomic number, so phases of different composition differ in brightness. The secondary electron signal comes from a thin surface layer and follows the topography, which depends on how the specimen was etched. The two images therefore carry different information about the same spot.

Scan time buys image quality. A fast scan spends 0.3 or 0.5 µs on a pixel and is noisy. A slow scan spends 10 µs and is cleaner, at 20 to 33 times the cost. The practical question is when a fast image is enough.

A measurement can fail in two ways that look alike to the operator. The image can be too noisy, and then more scan time helps. Or the model can misread a new specimen, and then a cleaner image of the same kind changes little. Much of this report is about the second case.

## 3. Dataset and grouping

We use 48 images of the [HCCI dataset v1](https://doi.org/10.5281/zenodo.21931379) by Bachmann, Stiefel, Müller and Mücklich (CC BY 4.0), selected by the challenge starter. There are three specimens, named `AsCast`, `Q980_0h_WC` and `Q980_9h_AC` in the dataset. Each has four regions: an overview and a detail magnification, each after etching with Nital and with Vilella. Every region has four registered images: fast and slow, BSE and SE. All were taken on the same microscope, a Helios NanoLab, at 10 kV.

The central 1024 × 1024 pixels of every image are used. The reference is one binary carbide mask per region, taken from the published label images. The reference fraction runs from 19.3% to 62.0%. The authors made the masks with a trainable segmentation tool and expert correction, using both detectors. They are a good reference, not an exact truth.

**The specimen is the unit of independence.** Four regions of one specimen share composition, heat treatment, preparation and imaging conditions. All images, regions and pixels of a specimen therefore stay on the same side of every split. The sample size that matters is three, not twelve and not twelve million pixels.

## 4. Evaluation protocol

One specimen is held out, all models are fitted on the other two, and the four held-out regions are predicted. This is repeated for each specimen. The labels of the held-out specimen are opened only after all predictions and decisions of that round are final.

**Cost.** Every region starts with a fast BSE image, which is always charged, even if a method does not use it. Every further image is charged once. The cost is the recorded dwell time per pixel. Averaged over the regions, fast BSE costs 0.4 µs, fast BSE and fast SE 0.8 µs, and fast and slow BSE 10.4 µs per pixel. Compute time is reported separately.

**Error.** The absolute error of the area fraction is averaged within each specimen first, then over the specimens:

```math
\mathrm{MAE} = \frac{1}{3}\sum_{s=1}^{3} \frac{1}{n_s}\sum_{r \in s} 100\,\lvert \hat f_r - f_r \rvert
```

Here $f_r$ is the reference fraction, $\hat f_r$ the prediction and $n_s$ the number of accepted regions of specimen $s$. The unit is percentage points.

**Wrong stop.** Accepting a value ends the measurement. An accepted value that is off by more than 5 pp is a wrong stop. If nothing is accepted, the error is undefined and not zero.

**Overlap.** Mask quality is the intersection over union (IoU). It is reported only where a real mask exists, not for averages of area values.

**Rule for comparisons.** Before scoring, we fixed when a change counts. It *helped* if the mean error fell by at least 1 pp and the error was lower in at least two specimens. It *hurt* if the mean error rose by at least 1 pp. Everything else is *unclear*. This is a reading rule, not a significance test. Three specimens do not support one.

## 5. From pixels to an area

The diagram shows the final measurement. Section 6 covers the decision at the dashed arrow.

```mermaid
flowchart LR
    BSE["Fast BSE image"] --> EB["Classical models<br/>trained on BSE"]
    SE["Fast SE image"] --> ES["Classical models<br/>trained on SE"]
    SE --> NET["MicroNet U-Net<br/>fine-tuned on SE"]
    EB -->|"25%"| F["Weighted mean<br/>of the scores"]
    ES -->|"75%, no PyTorch"| F
    NET -->|"75%, PyTorch"| F
    F --> AREA["Mask and<br/>area fraction"]
    AREA -.-> STOP["Approach B:<br/>accept, buy SE<br/>or hand back?"]
```

### 5.1 ExtraTrees on six features

The original model ([`run.py`](../run.py)) describes every pixel by six numbers: the intensity scaled to the 1st and 99th percentile of its own image, Gaussian averages with widths of 1.5 and 6 pixels, their difference, the local standard deviation in a 9 × 9 window, and the gradient magnitude. With two images, the twelve numbers are joined into one vector. An ensemble of 24 extremely randomized trees [1] learns the carbide mask from 4096 pixels per training region and returns a score $P(x)$ between 0 and 1 for every pixel $x$.

### 5.2 Random Forest on multiscale features

The second classical model is a Random Forest [2] with 48 trees. It sees 13 numbers per pixel: the intensity and, for Gaussian widths of 1, 4 and 16 pixels, the local mean, the difference to it, the local standard deviation and the gradient. The wide filter lets the model see whether a pixel lies inside a large grey area or next to an edge. It is trained on 8192 pixels per region.

### 5.3 Separate detectors and late fusion

Joining the features of both images before training is early fusion. The trees may then learn rules that hold only for the brightness combinations of the training specimens. In late fusion, each detector gets its own models, and only their scores are averaged:

```math
P = 0.25\,\frac{E_B + F_B}{2} + 0.75\,\frac{E_S + F_S}{2}
```

$E$ and $F$ are the scores of the two model families, $B$ and $S$ the BSE and SE image. The weights were fixed before scoring. They follow the idea that SE should lead and BSE should support it, which an earlier study on these specimens had suggested (section 14). We did not search for better weights.

### 5.4 MicroNet and transfer learning

A segmentation network needs more labeled images than eight regions. Transfer learning starts from a network that has already learned to describe other images. MicroNet [3] is a set of encoders trained on more than 100,000 microscopy images of many materials. We use two of them in a U-Net [4], a network that compresses the image to a description and then expands it to a full-resolution mask, with direct links that carry fine detail across.

| | Fine-tuned network | Frozen network |
| --- | --- | --- |
| Encoder | ResNet-50 [5], MicroNet v1.1 | ResNet-18, ImageNet then MicroNet |
| What is trained | All layers | Only the decoder |
| Training | 400 steps, three networks per round, scores averaged | 96 steps, one network per round |
| Loss | 0.7 cross-entropy + 0.3 Dice | Cross-entropy + Dice |
| Optimizer | Adam, $2\cdot10^{-4}$, then $10^{-5}$ | AdamW, $10^{-3}$ |
| Input | Fast SE image, random 256-pixel crops | The same |

The recipe of the fine-tuned network follows the defaults of the MicroNet authors, adapted so that it runs on a processor. The number of steps was set by a written rule from the training loss of one spare network, trained on the two training specimens of the first round. No held-out score was looked at, but these two specimens are held out in the other two rounds, so the step count is not fully independent of the test data. The fine-tuned network is used alone, and as the SE part of the late fusion:

```math
P = 0.25\,\frac{E_B + F_B}{2} + 0.75\,N_S
```

A third form, the mixed fusion, splits the SE part equally between the classical models and the network: 25% BSE, 37.5% classical SE and 37.5% network.

### 5.5 Three ways to read an area

A score map can be turned into an area in three ways:

```math
\hat f_{\mathrm{mask}} = \frac{1}{N}\sum_x \big[P(x) \ge 0.5\big], \qquad \hat f_{\mathrm{mean}} = \frac{1}{N}\sum_x P(x), \qquad \hat f_{\mathrm{hybrid}} = \frac{\hat f_{\mathrm{mask}} + \hat f_{\mathrm{mean}}}{2}
```

The mask area (hard readout) belongs to a mask that can be inspected. The mean score (soft readout) also counts undecided pixels in part, which helps when a model is unsure but unbiased. The original method used the mean score. For the later methods, the mask area was declared as the main readout before scoring, and we keep it as such, although the mean score often has the lower error.

### 5.6 Why a good area and a good mask are different things

Let FP be the area marked by mistake and FN the carbide that was missed, both as fractions of the image. Then

```math
\hat f - f = \mathrm{FP} - \mathrm{FN}, \qquad \mathrm{FP} + \mathrm{FN} = \lvert \hat f - f \rvert + 2\min(\mathrm{FP}, \mathrm{FN})
```

The area error only sees the difference. A mask can miss half of the carbide, mark the same amount of matrix instead, and still report a perfect area. The second term is this cancelled part. It is invisible in the area error and visible in the IoU. The classical SE models show the effect: in `Q980_9h_AC_Detail_Vilella` their area is off by only +1.8 pp, but the overlap is 0.19. With MicroNet, the overlap in this region is 0.97.

## 6. From a measurement to a decision

```mermaid
flowchart LR
    A["Fast BSE image<br/>of 4 regions"] --> B["Predict error<br/>and gain"]
    B --> C["Buy SE for<br/>2 regions"]
    C --> D["Measure again and<br/>predict the error left"]
    D --> E["Accept all 4, or hand<br/>the riskiest back"]
```

### 6.1 Predicting error and gain

Approach B starts with a fast BSE image of all four held-out regions and can pay for two fast SE images. It needs a guess of how wrong each value is, without a reference. Two numbers come from the score map. The ambiguity $u$ is 0 when every pixel is decided and 1 when every score is 0.5. The gap $g$ is the difference between the two readouts:

```math
u = \frac{1}{N}\sum_x 4P(x)\big(1 - P(x)\big), \qquad g = \lvert \hat f_{\mathrm{mean}} - \hat f_{\mathrm{mask}} \rvert
```

Ridge regression [6] turns them into a predicted error. With standardized inputs $z_i$ and outcomes $y_i$, it minimizes

```math
\sum_{i=1}^{8} \big(y_i - \beta_0 - \beta^{\top} z_i\big)^2 + 8\,\lVert \beta \rVert^2
```

The penalty keeps the coefficients small, because there are only eight rows per round: the pixel models are trained on one training specimen and tested on the other, then the roles are swapped. Three such models predict the error with BSE alone, the gain from adding SE, and the error after the purchase.

### 6.2 The rules

- **Risk** buys SE where the predicted error is highest.
- **Gain** buys SE where the predicted improvement is highest.
- **Disagreement** buys SE where the two BSE models report the most different areas. It needs no regression.

Each rule buys one SE image per scan speed, so two per specimen. The choice is locked before any SE image is requested. The average cost is 0.6 µs per pixel.

### 6.3 An exact control instead of random draws

Each specimen has two regions at each of the two scan speeds. Buying one SE image per speed gives 2 × 2 = 4 possible choices per specimen, and 4 × 4 × 4 = 64 plans for the three specimens, all at the same cost. We compute all of them. A rule is compared with their average, and we count how many plans it beats. The rule's own choice is one of the 64, so one tie is always expected. The 64 plans use the same twelve regions again and again. They describe the range of luck and are not 64 independent trials.

### 6.4 Handing a region back

With 75% coverage, the region with the highest predicted final error in each specimen is handed back. Its scan cost still counts. The fair control is to hand back one region per specimen at random, which leaves the expected error exactly at its value for full coverage. So a lower error at 75% coverage means something only if it falls below the full-coverage error of the same plan.

## 7. From the first version to the final one

| Version | What changed | Public program | Effect on the area error |
| --- | --- | --- | --- |
| V1 | Joined features, ExtraTrees, Risk and Gain rules | `run.py` in both folders | 17.28 pp with BSE, 15.00 pp with both images |
| V2 to V5 | Signed errors, exact controls, faster features. Four modeling ideas tested on training specimens and dropped | `run.py` in both folders | None. Every prediction stayed the same |
| V6 | Separate detector models, second model family, late fusion, refitted rules | `detector_models.py`, `detector_policy.py` | 10.68 pp |
| V7 | MicroNet networks and fixed ensembles | `micronet.py`, `micronet_frozen.py`, `ensembles.py` | 7.70 pp for the recommended fusion |

Up to V5, ideas were tested only inside the training specimens. None of them held up there, so the original model stayed. V6 and V7 tested ideas from outside, with all settings fixed in writing before the held-out specimens were scored. This was our own written plan, not a public preregistration. The ideas themselves came from results on the same three specimens, so the outer test was no longer fresh.

## 8. Accuracy with every region accepted

![Error, hits within 5 pp and overlap of every approach](figures/accuracy.png)

*Figure 1. Mean area error of every approach at the same scan cost of 0.8 µs per pixel.*

| Method | MAE (pp) | Within 5 pp | Wrong stops | Bias (pp) | IoU | Role |
| --- | --- | --- | --- | --- | --- | --- |
| Training mean, no image | 14.26 | 0/12 | 12 | +0.0 | – | control |
| Joined features, mean score | 15.00 | 2/12 | 10 | −1.5 | 0.58 | original declared method |
| SE only, ExtraTrees, mean score | 9.76 | 6/12 | 6 | +0.3 | 0.47 | component |
| SE only, both classical models, mask area | 10.75 | 5/12 | 7 | −8.1 | 0.44 | reference of the primary test |
| Classical late fusion, mask area | 10.68 | 5/12 | 7 | −8.5 | 0.52 | recommended without PyTorch |
| Classical late fusion, mean score | 8.86 | 5/12 | 7 | −1.3 | 0.52 | secondary readout |
| MicroNet on SE, mask area | 9.89 | 6/12 | 6 | +2.1 | 0.62 | locked primary test |
| 25% BSE + 75% MicroNet, mask area | 7.70 | 5/12 | 7 | +1.9 | 0.66 | recommended with PyTorch |
| 25% BSE + 75% MicroNet, mean score | 6.08 | 6/12 | 6 | +1.4 | 0.66 | secondary readout |
| Mixed fusion, mask area | 6.77 | 7/12 | 5 | −5.6 | 0.66 | strongest secondary analysis |
| Mean of two areas: late fusion and MicroNet | 5.65 | 5/12 | 7 | +0.6 | – | lowest error seen |
| Frozen ResNet-18 on SE, mask area | 15.16 | 4/12 | 8 | +8.2 | 0.57 | failed alone |

The IoU always belongs to the mask of the same score map.

**The locked primary test is unclear.** It asked whether the fine-tuned network beats both classical models on the same SE images. The error fell from 10.75 to 9.89 pp, which is less than the required 1 pp. The masks did improve: the IoU rose from 0.44 to 0.62.

**The planned fusion passed.** With the network as the SE part, the error of the late fusion fell by 2.98 pp with the mask area and by 2.79 pp with the mean score. It fell in all three specimens with both readouts. Wrong stops did not increase and the IoU rose from 0.52 to 0.66.

**The best number is not the result.** 5.65 pp is the lowest of 32 readouts that were scored on the same 12 regions. 7 of 12 regions within 5 pp is the highest count, reached by the mixed fusion and by one more ensemble. Such extremes are partly luck. We recommend the fusion that was written into the main plan and passed all its checks, and we name the mixed fusion as the candidate to test next to it.

## 9. Cost, error and coverage

![Error against scan cost, and correct and wrong stops](figures/tradeoff.png)

*Figure 2. Left: error against scan time. Right: correct and wrong stops at two levels of coverage, with the classical late fusion.*

Adding the slow BSE image raises the scan cost 26-fold and lowers the error of the original model from 17.28 to 13.41 pp. The classical late fusion of two fast images is more accurate at a thirteenth of that cost. On these specimens, a second detector and a better way to read it were worth more than a cleaner image of the same kind.

The number in brackets is how many regions are accepted.

| Purchase rule | Cost | Original (12) | Original (9) | Late fusion (12) | Late fusion (9) | With MicroNet (12) | With MicroNet (9) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No SE image | 0.4 | 17.28 | 18.11 | 17.28 | 18.11 | 17.28 | 18.11 |
| Average of 64 plans | 0.6 | 16.14 | 16.98 | 13.98 | 15.03 | 12.49 | 13.31 |
| Gain | 0.6 | 15.88 | 17.87 | 15.55 | 17.93 | 14.64 | 17.25 |
| Risk | 0.6 | 16.29 | 18.53 | 16.03 | 18.56 | 15.50 | 18.40 |
| Disagreement | 0.6 | – | – | 12.87 | 12.52 | 11.40 | 10.56 |
| SE everywhere | 0.8 | 15.00 | 10.96 | 10.68 | 10.60 | 7.70 | 8.05 |

*Mean errors in pp. The last two columns are a check in hindsight: every purchase and every handed-back region stays as saved for the late fusion, and only the measurement after a purchase is replaced by 25% BSE + 75% MicroNet. Nothing was trained or decided again.*

**Better measurement helps the plans, not the rules.** The late fusion lowers the error of 61 of the 64 equal-cost plans, the MicroNet fusion that of all 64. Against the average plan, Gain moves from −0.26 pp with the original measurement to +1.57 and +2.15 pp with the better ones.

Plans of equal cost that each rule beats, ties and loses to, with all 12 regions accepted:

| Rule | Original | Late fusion | With MicroNet |
| --- | --- | --- | --- |
| Gain | 51 / 1 / 12 | 12 / 1 / 51 | 8 / 1 / 55 |
| Risk | 21 / 1 / 42 | 6 / 1 / 57 | 2 / 1 / 61 |
| Disagreement | – | 46 / 1 / 17 | 37 / 1 / 26 |

Over all 45 measurements that we put under the saved decisions, Gain and Risk are never better than the average plan. Disagreement is better in 42 of them. Its advantage is uneven: with the MicroNet fusion it is −4.8 pp in AsCast, −0.1 pp in Q980_0h_WC and +1.6 pp in Q980_9h_AC. We read this as a lead for a later test, not as a working rule.

**Handing back the "riskiest" region is not a safety net.** With SE everywhere, it lowers the error of the original method by 4.04 pp, and 85% of this comes from one specimen. With the late fusion the change is −0.09 pp and with the MicroNet fusion +0.35 pp. The wrong stops tell the same story: 6 of 9 accepted values are still wrong with the MicroNet fusion, against 7 of 12 without handing anything back.

## 10. Specimens and regions

![Error per specimen, and predicted against reference](figures/specimens.png)

*Figure 3. Each method with the readout that was declared for it.*

| Mean error in pp (signed mean in brackets) | AsCast | Q980_0h_WC | Q980_9h_AC |
| --- | --- | --- | --- |
| Training mean | 17.9 (−17.9) | 8.3 (+1.4) | 16.5 (+16.5) |
| Joined features, original | 22.3 (−22.3) | 17.4 (+17.4) | 5.4 (+0.5) |
| Classical late fusion | 14.6 (−13.4) | 10.4 (−7.5) | 7.0 (−4.7) |
| MicroNet on SE | 17.9 (+17.9) | 7.2 (−6.8) | 4.6 (−4.6) |
| 25% BSE + 75% MicroNet | 14.1 (+14.1) | 3.9 (−3.3) | 5.1 (−5.1) |
| Mixed fusion | 10.2 (−7.0) | 4.8 (−4.4) | 5.3 (−5.3) |

The original model is wrong about whole specimens. It reads every AsCast region too low and every Q980_0h_WC region too high. These errors cancel in the overall bias of −1.5 pp, which looks harmless for that reason only. Late fusion removes most of the error in Q980_0h_WC, but pays with a slightly higher error in Q980_9h_AC (5.4 to 7.0 pp).

| Region | Reference (%) | Original | Late fusion | MicroNet | BSE + MicroNet | Mixed | IoU, late fusion | IoU, BSE + MicroNet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AsCast_Detail_Nital | 62.0 | −53.2 | −28.5 | +16.8 | +12.3 | −20.0 | 0.54 | 0.66 |
| AsCast_Detail_Vilella | 45.8 | −7.4 | +2.4 | +17.0 | +14.8 | +6.5 | 0.42 | 0.59 |
| AsCast_Overview_Nital | 41.1 | −20.1 | −22.4 | +22.2 | +17.7 | −13.4 | 0.45 | 0.45 |
| AsCast_Overview_Vilella | 32.5 | −8.3 | −5.2 | +15.5 | +11.5 | −1.1 | 0.31 | 0.27 |
| Q980_0h_WC_Detail_Nital | 41.7 | +17.0 | +5.8 | −3.9 | −0.9 | +0.5 | 0.76 | 0.85 |
| Q980_0h_WC_Detail_Vilella | 40.0 | +15.0 | −21.0 | −20.8 | −12.5 | −13.9 | 0.30 | 0.62 |
| Q980_0h_WC_Overview_Nital | 21.8 | +23.3 | −0.7 | +0.8 | +1.3 | +0.3 | 0.70 | 0.72 |
| Q980_0h_WC_Overview_Vilella | 26.5 | +14.2 | −14.2 | −3.3 | −1.1 | −4.5 | 0.33 | 0.81 |
| Q980_9h_AC_Detail_Nital | 27.8 | −7.4 | −15.5 | −12.9 | −12.9 | −13.9 | 0.34 | 0.53 |
| Q980_9h_AC_Detail_Vilella | 19.3 | +11.2 | +4.6 | −0.1 | −0.2 | −0.4 | 0.68 | 0.97 |
| Q980_9h_AC_Overview_Nital | 20.9 | −2.4 | −3.2 | −4.9 | −5.9 | −4.0 | 0.70 | 0.59 |
| Q980_9h_AC_Overview_Vilella | 21.6 | +0.6 | −4.6 | −0.7 | −1.3 | −2.8 | 0.74 | 0.82 |

*Signed errors in pp. A negative value means that carbide was missed.*

## 11. What each part contributed

Each row changes one thing and keeps the rest. Negative values mean a lower error.

| Change | Mask area (pp) | Verdict | Mean score (pp) | Verdict |
| --- | --- | --- | --- | --- |
| SE alone with its own model, instead of joined features | −4.55 | helped | −5.24 | helped |
| Multiscale forest instead of ExtraTrees, on SE | −0.70 | unclear | +0.67 | unclear |
| Both model families instead of ExtraTrees, on SE | −0.63 | unclear | −0.16 | unclear |
| 25% BSE instead of none | −0.06 | unclear | −0.74 | unclear |
| 25% BSE instead of 50% | −3.53 | helped | −1.09 | helped |
| MicroNet instead of both classical models, on SE | −0.85 | unclear | −0.67 | unclear |
| MicroNet as the SE part of the late fusion | −2.98 | helped | −2.79 | helped |
| Classical SE models added to the MicroNet fusion | −0.93 | unclear | +0.10 | unclear |
| Frozen ResNet-18 instead of both classical models, on SE | +4.41 | hurt | +4.31 | hurt |

- **Reading SE with its own model was the largest single step.** It did not help everywhere: with the mean score, the error in Q980_9h_AC rose from 5.4 to 11.6 pp.
- **The second model family and the wide filters added little** that we can separate from noise.
- **The detector weight matters.** Half BSE brings the BSE bias back. A quarter hardly changes the area compared with no BSE, but it raises the IoU from 0.44 to 0.52.
- **The readout matters as much as many model changes.** For the late fusion, the mean score is 1.82 pp better than the mask area. We report both and did not switch, because that would be a choice made on the test specimens.

### Ideas that did not work

Four ideas were tested on training specimens only. They failed there and are not in the programs:

- **Correcting for the class balance** made the error worse in all nine development cases. The mean score of a carbide pixel itself differs between specimens, so a fixed correction does not transfer.
- **Filters with a fixed physical width** instead of a width in pixels never improved a round by 1 pp.
- **Pulling estimates toward the training mean** helped a lot in two rounds and hurt in the third. The best strength ranged from none to all.
- **A jackknife estimate of the risk**, the spread when training regions are left out, beat random handing back in one of three rounds.

Two more were part of the experiments and failed on the held-out specimens:

- **Refitting the Gain and Risk rules** on the better measurement made Gain worse: 14.19 pp with the old purchases, 15.55 pp with the refitted ones.
- **The frozen ResNet-18** marked far too much carbide in AsCast, with a mean error of 31.9 pp. Inside an ensemble it was still useful.

## 12. Why the fusion works, and where it fails

![Signed errors of both model kinds, and the rules against all equal-cost plans](figures/complementarity.png)

*Figure 4. Left: signed errors on the same SE images. Right: rules against the 64 plans for four measurements.*

**The mistakes are different.** On the mask area, the network and the classical SE models err in opposite directions in 7 of 12 regions. The correlation of their signed errors is weak (+0.16). Averaging their score maps is 2.5 pp better than the better of the two. Most of this happens in AsCast, where the network reads all four regions too high and the classical models read two of them far too low.

**What the fusion changes in the mask.** The table splits the wrongly marked area into the part that shows up as area error and the part that cancels.

| Mask | Wrong area (pp) | Cancelled (pp) | Area error (pp) |
| --- | --- | --- | --- |
| Both classical SE models | 23.7 | 12.9 | 10.7 |
| MicroNet on SE | 18.6 | 8.7 | 9.9 |
| Classical late fusion | 19.4 | 8.7 | 10.7 |
| 25% BSE + 75% MicroNet | 16.7 | 9.0 | 7.7 |
| Mixed fusion | 14.4 | 7.6 | 6.8 |

MicroNet alone has 5.1 pp less wrong area than the classical SE models, but its area error is only 0.9 pp lower, because less of it cancels. This is why the primary test is unclear although the masks are clearly better. The fusions do not win by more cancellation. They have less wrong area.

![One success and one failure on real images](figures/examples.jpg)

*Figure 5. Top: the fusion with MicroNet recovers carbides that the classical models break into fragments. Bottom: in AsCast it marks large smooth areas of matrix. Images and masks: HCCI dataset v1, CC BY 4.0, cropped, contrast-stretched and tinted.*

**The informative failure is AsCast.** In `AsCast_Overview_Vilella` the fusion with MicroNet is worse than the classical one: the error goes from −5.2 to +11.5 pp. It takes large areas of matrix for carbide. The classical models make the same kind of mistake on a smaller area and miss carbides elsewhere, so their area looks better than their mask.

The reference masks suggest why ([`contrast.py`](contrast.py), measured after the experiments). In the eight regions of the two Q980 specimens, the matrix is 1.2 to 2.5 times as rough as the carbide, and it is brighter by 0.08 to 0.22 on a scale from 0 to 1. In AsCast the matrix is about as smooth as the carbide (factor 0.8 to 1.1). In its two Vilella regions, even the brightness is nearly the same (a difference of −0.04 to 0.02). What a model learns from the Q980 specimens does not hold here.

**Certainty is misleading.** The BSE model is the most certain in `AsCast_Detail_Nital`, where it is the most wrong: it reads 7.7% instead of 62.0%. After scaling, the carbide of this region (0.64) is as bright as the matrix of the two training specimens (0.53 to 0.78). The model takes it for matrix and gives it low scores, not undecided ones. Every rule that reads uncertainty from the score map inherits this blind spot. This is a likely reason why a better measurement did not make the rules better.

## 13. Compute

Times are for training and prediction over all three rounds on the processor of a laptop. They are separate from the scan cost.

| Method | Time |
| --- | --- |
| Joined features, original | 8 s |
| Classical late fusion | 41 s |
| Frozen ResNet-18 | 8 min |
| Fine-tuned MicroNet, nine networks | 131 min |
| 25% BSE + 75% MicroNet | 131 min |

Nearly all of the MicroNet time is fine-tuning on eight processor threads.

## 14. Related work on the same data

The idea of separate detector models was not ours. [Nezhadinho](https://github.com/aslan-ng/sem-when-to-stop/tree/f23ff251614caaf8aa11b0adbf4deb0ecfc48ab4) studied independent detectors and ensembles on this dataset first, which motivated V6 and V7. That study reports 9.66 pp for MicroNet on SE, 8.57 pp after tuning, 9.31 pp for a forest with MicroNet, and 8.85 pp with 7 of 12 regions within 5 pp for an ensemble of two detectors. These are externally reported numbers. Training data and settings differ, we did not reproduce them, and we used none of that code.

The challenge starter publishes threshold baselines on the same crops and splits: 15.67 pp for Otsu's method on the fast BSE image and 14.41 pp on the slow one. Our original model on the fast BSE image was worse than this simple threshold.

## 15. Limitations

- **Three specimens.** One specimen carries a third of every average. Most comparisons would change if one specimen were replaced.
- **The outer test was used repeatedly.** V6 and V7 were designed with knowledge of earlier results on the same specimens. The step count of the network came from the training loss on two specimens that are held out in the other rounds. These numbers are probably too optimistic for new material.
- **Many readouts.** V7 scored 32 readouts. Their order within about 1 pp should not be trusted.
- **No test of the pretraining.** The plan included the same network from random weights only if the primary test had passed. It did not, so we cannot separate the pretraining from the architecture.
- **The reference is approximate** and was made with both detectors.
- **One microscope, one voltage, one alloy family.** The dataset has other microscopes and voltages for the same three specimens. They could test transfer between instruments, not to new material.
- **Replay, not control.** Cost is recorded dwell time. Stage movement, focusing, beam damage and the operator's time are not included. The replay charges both detectors separately, although some microscopes record them in one scan. Nothing ran on a microscope.
- **The transfer to the rules is in hindsight.** No rule was trained on the MicroNet measurement.

## 16. Conclusions

1. **Lowest error seen:** 5.65 pp, from averaging the area of the classical late fusion and that of MicroNet. It is the best of 32 readouts and gives no mask.
2. **Most values within 5 pp:** 7 of 12, with the mixed fusion (mask area) and with an equal mix of forest and MicroNet (hybrid readout).
3. **Best overlap:** 0.66 for the mixed fusion and for 25% BSE + 75% MicroNet, with no meaningful difference between them.
4. **Best practical choice:** 25% BSE + 75% MicroNet, read as mask area. It was fixed in advance, passed all planned checks and is lower in every specimen. Without PyTorch, the classical late fusion gets a good part of the gain in about one minute.
5. **The separate SE model** brought the largest single improvement, 4.6 to 5.2 pp depending on the readout.
6. **The other parts:** the detector weight matters when BSE gets half of the vote, multiscale features and a second model family have no clear effect, the readout changes the late fusion by 1.8 pp, and MicroNet as the SE part adds about 3 pp.
7. **The pretrained network adds complementary information** on these regions. Its errors often point the other way than those of the classical models. We did not test how much of this is due to the pretraining.
8. **Better measurement improves the result of almost every purchase plan.** It does not improve the choice between plans.
9. **No rule beat equal-cost random buying consistently.**
10. **Handing back the region with the highest predicted risk did not improve reliability** once the measurement was good.
11. **Stopping is still unsolved.** A rule needs a signal that notices a specimen unlike the training set. Uncertainty from the score map does not give that signal.

The most useful next experiment is small and strict: freeze the two recommended methods and the mixed fusion, and score them once on a specimen that nobody has used, with at least four annotated regions. The dataset has no fourth specimen, so this needs new images.

## 17. Reproducing the results

The [README](../README.md) lists the commands. All programs run from the repository root. The order is `run.py`, `detector_models.py`, `micronet.py`, `micronet_frozen.py`, `ensembles.py` in `sem_cv/`, and `run.py`, `detector_policy.py` in `sem_policy/`. Every program has a self-test on synthetic images and stores settings, versions and fingerprints of code and input in a `summary.json`. Programs that build on earlier results first check that they reproduce them. The published results were produced with Python 3.14.10, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0 and PyTorch 2.13.0 on Windows 11. Other versions can give slightly different numbers.

## 18. Data, software and use of AI

- **Data:** HCCI SEM dataset v1, Bachmann, Stiefel, Müller and Mücklich, [doi:10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0. Our changes: selection of 48 images, central crop, binary mask, and contrast stretching and tinting in Figure 5.
- **Starter code:** replay, splits, normalization and metrics from [DL4EM](https://github.com/DL4EM/michack3-reliable-sem), MIT license (`LICENSE.upstream`), unchanged.
- **Weights:** [MicroNet](https://github.com/nasa/pretrained-microscopy-models), NASA, MIT license. They are not included here. The README gives sources and checksums.
- **AI:** Claude Code (Anthropic) wrote the code of both approaches, ran the experiments, and drafted this report and its figures. It followed the instructions of the team member responsible for this part. ChatGPT (OpenAI) helped with planning, prompts and review. Codex (OpenAI) was also used in the project, but not for the code in these two folders.

## References

1. P. Geurts, D. Ernst, L. Wehenkel. Extremely randomized trees. *Machine Learning* 63, 3–42 (2006). [doi:10.1007/s10994-006-6226-1](https://doi.org/10.1007/s10994-006-6226-1)
2. L. Breiman. Random forests. *Machine Learning* 45, 5–32 (2001). [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
3. J. Stuckner, B. Harder, T. M. Smith. Microstructure segmentation with deep learning encoders pre-trained on a large microscopy dataset. *npj Computational Materials* 8, 200 (2022). [doi:10.1038/s41524-022-00878-5](https://doi.org/10.1038/s41524-022-00878-5)
4. O. Ronneberger, P. Fischer, T. Brox. U-Net: convolutional networks for biomedical image segmentation. *MICCAI 2015*, 234–241. [doi:10.1007/978-3-319-24574-4_28](https://doi.org/10.1007/978-3-319-24574-4_28)
5. K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. *CVPR 2016*, 770–778. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90)
6. A. E. Hoerl, R. W. Kennard. Ridge regression: biased estimation for nonorthogonal problems. *Technometrics* 12, 55–67 (1970). [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
