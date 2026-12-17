# Where is a second SEM image worth its cost?

Every region starts with one fast BSE image. There is money for a fast SE image on only two of four new regions. Small regressions choose which two. Then they choose one region to hand back without a value. The quantity is the area fraction of eutectic carbide in high-chromium cast iron.

The programs run offline on a processor and do not need `sem_cv/`. For the whole project, start with the [overview](../sem_cv/README.md).

**The short answer.** A better measurement after the purchase lowered the error of 61 of the 64 possible purchase plans. Their average fell from 16.14 to 13.98 percentage points (pp). The rules that choose a plan did not get better. Buying by predicted gain went from slightly better than random to clearly worse. Handing back the region with the highest predicted risk did not make the accepted values reliable.

## Results

Mean error in pp over the accepted regions, averaged within each specimen and then over three specimens. Each specimen is held out once. Scan cost is in µs per pixel.

| Who gets the SE image? | Cost | Original: error, 12 accepted | 9 accepted | New: error, 12 accepted | 9 accepted | New: wrong stops, 12 accepted | 9 accepted |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `low_only`: nobody | 0.4 | 17.28 | 18.11 | 17.28 | 18.11 | 10 | 8 |
| `risk`: highest predicted error | 0.6 | 16.29 | 18.53 | 16.03 | 18.56 | 9 | 6 |
| `gain`: highest predicted improvement | 0.6 | 15.88 | 17.87 | 15.55 | 17.93 | 9 | 6 |
| `disagreement`: two BSE models disagree | 0.6 | – | – | 12.87 | 12.52 | 8 | 6 |
| Average of all 64 equal-cost plans | 0.6 | 16.14 | 16.98 | 13.98 | 15.03 | 8.5 | 6.2 |
| `paired_everywhere`: everybody | 0.8 | 15.00 | 10.96 | 10.68 | 10.60 | 7 | 5 |

"Original" is `run.py`, where one model reads both images. "New" is `detector_policy.py`, where separate models read each image and the rules are fitted again. A wrong stop is an accepted value that is off by more than 5 pp.

**How good are the rules?** There are exactly 64 ways to buy two SE images per specimen at the same cost, so luck can be measured directly. Wins, ties and losses against these plans, with all 12 regions accepted:

| Rule | Original | New |
| --- | --- | --- |
| `gain` | 51 / 1 / 12 | 12 / 1 / 51 |
| `risk` | 21 / 1 / 42 | 6 / 1 / 57 |
| `disagreement` | – | 46 / 1 / 17 |

- One tie per rule is the rule's own choice, which is one of the 64 plans.
- The advantage of `disagreement` depends on the specimen. Against the average plan it is −4.1 pp for AsCast, −1.3 pp for Q980_0h_WC and +2.1 pp for Q980_9h_AC.
- The best plan reaches 10.99 pp, but it is only known after scoring. No rule could have chosen it.

**Does handing back help?** Handing back one region per specimen at random leaves the average error unchanged. Handing back the one with the highest predicted risk changed it by −4.04 pp in the original program when every region had an SE image, and most of that came from one specimen. With the new measurement the change is only −0.09 pp.

## Run it

In PowerShell, from the root folder of the repository, with Python 3.10 or newer:

```powershell
python -m pip install -r sem_policy/requirements.txt pillow openpyxl
```

```powershell
python sem_policy/run.py --self-test
```

```powershell
python sem_policy/detector_policy.py --self-test
```

The self-tests use synthetic images. They check the software and say nothing about accuracy.

Prepare the real images once. The extracted [HCCI dataset](https://doi.org/10.5281/zenodo.21931379) has to be in `data/HCCI Dataset`, with `Images/`, `Masks/`, `Classes.txt` and `Metadata_All_Samples.xlsx` directly inside. This writes about 60 MB to a folder that Git ignores and downloads nothing.

```powershell
$env:PYTHONPATH = "src"; python -B scripts/download_data.py --prepare-only --raw "data/HCCI Dataset" --output "sem_policy/.cache/processed"
```

Then run both programs in this order. They took 37 and 84 seconds on a laptop with 32 threads.

```powershell
python sem_policy/run.py
```

```powershell
python sem_policy/detector_policy.py
```

The second program uses the saved decisions of the first one and stops if it cannot reproduce them. `--data` and `--out` accept other folders.

## How it works

```mermaid
flowchart LR
    A["Fast BSE image<br/>of 4 regions"] --> B["Predict error<br/>and gain"]
    B --> C["Buy SE for<br/>2 regions"]
    C --> D["Measure again and<br/>predict the error left"]
    D --> E["Accept all 4, or hand<br/>the riskiest back"]
```

1. **Learn from training specimens only.** Train the pixel models on one training specimen and measure their errors on the other, then swap. This gives eight rows per round. The gain of a region is its error with BSE minus its error with both images.
2. **Fit three small ridge regressions** (`StandardScaler` and `Ridge(alpha=8)`): predicted error before the purchase, predicted gain, and predicted error after it. Each sees two numbers that need no reference: how undecided the pixel scores are, and the gap between the mean score and the mask area.
3. **Choose, then buy.** Train the pixel models on both training specimens and measure all four held-out regions on BSE. Choose one region per SE scan speed, lock the choice, and only then request the SE images.
4. **Score twice:** with all regions accepted, and with the region of highest final risk handed back. Its scan cost still counts.

This is a decision for a batch of four regions with a fixed budget. It is not a rule that stops a running scan.

| | `run.py`, the original | `detector_policy.py` |
| --- | --- | --- |
| Before the purchase | ExtraTrees on six BSE features, mean score | The same |
| After the purchase | ExtraTrees on 12 joined features, mean score | 25% BSE models + 75% SE models, area of the mask |
| Models per image | ExtraTrees | ExtraTrees and a Random Forest with 13 features at three scales |
| Rules | Risk, Gain | Risk, Gain, Disagreement |

## Output

- `results/roi_results.csv` and `results/detector_policy/roi_results.csv`: one row per region, policy and coverage, with the requested images, cost, prediction, reference, errors, the inputs and outputs of the regressions, `accepted` and `wrong_stop`. `random_1` to `random_4` are the four possible purchases in one round.
- `matched_random.csv`: all 64 plans at both coverages.
- `summary.json`: settings, fingerprints of code and input, metrics and all comparisons.

In `detector_policy/`, the column `comparison` separates three cases: `1 run.py` (the original), `2 run.py decisions` (the original purchases with the new measurement) and `3 refitted rules` (everything new, shown above).

## Limits

- Twelve regions from three specimens, and only eight rows per regression. One region can dominate an average when nine are accepted.
- The 64 plans use the same observations again. They are not independent trials.
- The new measurement was designed after the results of the original one were known on the same specimens. The comparison is exploratory.
- The predicted errors are used for ranking only. They are not calibrated probabilities.
- The reference masks are approximate and were drawn using both detectors.

## Sources and use of AI

- **Data:** [HCCI SEM dataset v1](https://doi.org/10.5281/zenodo.21931379) by Bachmann, Stiefel, Müller and Mücklich, CC BY 4.0. We use 48 images, a central crop and a binary carbide mask.
- **Evaluation code:** replay, splits, normalization and metrics come unchanged from the [DL4EM starter](https://github.com/DL4EM/michack3-reliable-sem) (MIT, see `LICENSE.upstream`).
- **Idea of separate detector models:** [Nezhadinho](https://github.com/aslan-ng/sem-when-to-stop/tree/f23ff251614caaf8aa11b0adbf4deb0ecfc48ab4) studied this on the same dataset first. We used none of that code.
- **AI:** Claude Code (Anthropic) wrote this code, ran the experiments and drafted this text, following the instructions of the team member responsible for it. ChatGPT (OpenAI) helped with planning, prompts and review. Codex (OpenAI) was also used in the project, but not for this code.
