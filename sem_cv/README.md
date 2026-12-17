# When is an SEM measurement good enough to stop?

Two methods without any language-model agent, for Microscopy Hackathon 3, challenge 3.19, "Know When to Stop". Both estimate how much of a cast iron image is eutectic carbide. Both ask whether the estimate can be trusted, or whether another image is worth its scan time.

**The short answer.** A better measurement helped a lot. Deciding when to stop is still unsolved.

- The original method was off by 15.00 percentage points (pp) on average. Guessing the training mean, without looking at the image, is off by only 14.26 pp.
- Separate models for the two detectors, without any neural network, reach 10.68 pp in about one minute.
- With a pretrained MicroNet network as the second model, the error falls to 7.70 pp. It is lower in all three specimens.
- Even then, 7 of 12 accepted values are wrong by more than 5 pp, and no rule we tested finds them reliably.

All results come from 12 regions of three specimens, and every version was tested on the same three. Treat them as exploratory, not as proof of how the method does on new material.

![Error of every approach](report/figures/accuracy.png)

**Reports:** [full research report](report/SEM-Final-Research-EN.md) ([PDF](report/SEM-Final-Research-EN.pdf)) · [two-page summary](report/SEM-Hackathon-EN.pdf) · [README of the acquisition method](../sem_policy/README.md)

## The problem

High-chromium cast iron gets its wear resistance from hard carbides. A common quality number is the area fraction: the share of the image that is carbide. A fast scan is noisy and a slow one is expensive. After each image, someone has to decide to accept the value, take another image, or hand the region to an expert.

The data are archived images from the [HCCI dataset](https://doi.org/10.5281/zenodo.21931379). Each region has a fast and a slow image from two detectors. BSE (backscattered electrons) mostly shows composition. SE (secondary electrons) mostly shows surface shape, which the etching changes.

## The two approaches

| | Approach A, this folder | Approach B, [`sem_policy/`](../sem_policy/README.md) |
| --- | --- | --- |
| Question | How good is the measurement for a fixed imaging plan? | Which regions should get the second image, and which should be handed back? |
| Decision | None. Every region gets the same images | Small regressions rank the regions by predicted error or predicted gain |
| Control | The training mean, which uses no image | All 64 purchase plans with the same cost |

Each folder runs on its own and does not need the other.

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

## Results

Each specimen is held out once, and the models are trained on the other two. The error is averaged within each specimen, then over the three specimens. Scan cost is in µs per pixel. Compute time covers training and prediction for all three rounds on a laptop processor.

| Method | Error (pp) | Within 5 pp | Mask overlap (IoU) | Scan cost | Compute time | Role |
| --- | --- | --- | --- | --- | --- | --- |
| Training mean, no image | 14.26 | 0/12 | – | 0.4 | – | control |
| Fast BSE only | 17.28 | 2/12 | 0.54 | 0.4 | seconds | original |
| Fast BSE + fast SE, joined features | 15.00 | 2/12 | 0.58 | 0.8 | 8 s | original |
| Slow BSE | 13.41 | 3/12 | 0.64 | 10.4 | seconds | original |
| Classical late fusion, mask area | 10.68 | 5/12 | 0.52 | 0.8 | 41 s | **recommended without PyTorch** |
| MicroNet on SE, mask area | 9.89 | 6/12 | 0.62 | 0.8 | 131 min | locked primary test, result unclear |
| 25% BSE + 75% MicroNet, mask area | 7.70 | 5/12 | 0.66 | 0.8 | 131 min | **recommended with PyTorch** |
| 25% BSE, 37.5% classical SE, 37.5% MicroNet, mask area | 6.77 | 7/12 | 0.66 | 0.8 | 132 min | strongest secondary analysis |
| Mean of two areas: late fusion and MicroNet | 5.65 | 5/12 | – | 0.8 | 132 min | lowest error seen |

"Mask area" counts the pixels with a score of at least 0.5. The original methods use the mean score instead.

**Why the lowest number is not the recommendation.** 5.65 pp is the best of 32 readouts scored on the same 12 regions, so part of it is luck. The recommended fusion was written into a locked plan before any network was scored. It passed all three checks of that plan: at least 1 pp less error, no more wrong stops, and no worse overlap.

**Classical or neural?** The network draws better masks: the overlap rises from 0.44 to 0.62 on the same SE images. Alone, it lowers the area error by only 0.85 pp, which is below our limit of 1 pp. It marks too much carbide in all four AsCast regions, where the classical models mostly mark too little. Averaging both kinds of model removes part of these errors. If two hours of processor time are too much, use the classical version.

### Acquisition, coverage and stopping

![Error against cost, and correct and wrong stops](report/figures/tradeoff.png)

Approach B may buy the SE image for only two of four regions. The table shows the mean error in pp when all 12 regions are accepted. The last column keeps every saved purchase and only changes the measurement, so it is a check in hindsight.

| Who gets the SE image? | Scan cost | Original measurement | Classical late fusion | 25% BSE + 75% MicroNet |
| --- | --- | --- | --- | --- |
| Nobody | 0.4 | 17.28 | 17.28 | 17.28 |
| Average of all 64 equal-cost plans | 0.6 | 16.14 | 13.98 | 12.49 |
| Gain: highest predicted improvement | 0.6 | 15.88 | 15.55 | 14.64 |
| Risk: highest predicted error | 0.6 | 16.29 | 16.03 | 15.50 |
| Disagreement of the two BSE models | 0.6 | – | 12.87 | 11.40 |
| Everybody | 0.8 | 15.00 | 10.68 | 7.70 |

- **The measurement helped almost every plan.** The classical fusion lowered the error of 61 of the 64 equal-cost plans, and the MicroNet fusion that of all 64.
- **No rule beat equal-cost random buying consistently.** Gain was slightly better with the original measurement and clearly worse with the new ones. Disagreement was better on average, mostly because of one specimen.
- **Handing back the "riskiest" quarter did not help.** With the MicroNet fusion for every region, the error went from 7.70 to 8.05 pp.

## Run it

You need Python 3.10 or newer. All commands are for Windows PowerShell and start in the root folder of the repository. The numbers above come from Python 3.14 on Windows 11.

### 1. Install and test

```powershell
python -m pip install -r sem_cv/requirements.txt pillow openpyxl
```

```powershell
python sem_cv/run.py --self-test
```

The self-tests use synthetic images. They check the software and say nothing about accuracy. Every program has one.

### 2. Prepare the images once

Put the extracted [HCCI dataset](https://doi.org/10.5281/zenodo.21931379) into `data/HCCI Dataset`, with `Images/`, `Masks/`, `Classes.txt` and `Metadata_All_Samples.xlsx` directly inside. The starter's tool checks the files and writes about 60 MB to a folder that Git ignores.

```powershell
$env:PYTHONPATH = "src"; python -B scripts/download_data.py --prepare-only --raw "data/HCCI Dataset" --output "sem_cv/.cache/processed"
```

The same tool can also download the 48 images (see `data/README.md`). We did not test that path.

### 3. Run the classical methods

```powershell
python sem_cv/run.py
```

```powershell
python sem_cv/detector_models.py
```

This takes about one and a half minutes in total. Keep the order: each program checks that it reproduces the saved results it builds on, and stops if it does not.

### 4. Optional: run the MicroNet experiments

```powershell
python -m pip install -r sem_cv/requirements-micronet.txt
```

The weights are not part of this repository. Download both files into `sem_cv/.cache/micronet/`. The programs check them before use.

```powershell
New-Item -ItemType Directory -Force "sem_cv/.cache/micronet" | Out-Null
```

```powershell
Invoke-WebRequest "https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/resnet50_pretrained_microscopynet_v1.1.pth.tar" -OutFile "sem_cv/.cache/micronet/resnet50_pretrained_microscopynet_v1.1.pth.tar"
```

```powershell
Invoke-WebRequest "https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/resolve/bed9ea4ebde26528ec5820a589b3dd9f4892adff/resnet18_imagenet-micronet_weights.pth" -OutFile "sem_cv/.cache/micronet/resnet18_imagenet-micronet_weights.pth"
```

| File | Size | SHA-256 |
| --- | --- | --- |
| `resnet50_pretrained_microscopynet_v1.1.pth.tar` | 103 MB | `866d748420c99ccdd2ab988f2dcba12a5070b7c909d26bb3897a1ef65dca7402` |
| `resnet18_imagenet-micronet_weights.pth` | 45 MB | `f9ba47f142a81585f8980bd08c85da807f46dcf2db449c439954adbeb44ba82d` |

```powershell
python sem_cv/micronet.py
```

```powershell
python sem_cv/micronet_frozen.py
```

```powershell
python sem_cv/ensembles.py
```

The first program trains nine networks and took 131 minutes on eight processor threads. Finished networks are kept, so an interrupted run goes on where it stopped. The second took 8 minutes and the third under one minute.

### 5. Approach B and the figures

`sem_policy/` has its own copy of everything it needs. See [its README](../sem_policy/README.md). When both folders have results, these two commands rebuild the comparison in hindsight and the figures:

```powershell
python sem_cv/report/policy_transfer.py
```

```powershell
python sem_cv/report/figures.py
```

## What you get

| Program | Writes | What is in it |
| --- | --- | --- |
| `run.py` | `results/` | The four original imaging plans |
| `detector_models.py` | `results/detector_models/` | Separate models per detector, two model families, three fusion weights |
| `micronet.py` | `results/micronet/` | The fine-tuned network, alone and fused with BSE |
| `micronet_frozen.py` | `.cache/micronet/resnet18-maps/` | Score maps of the small frozen network. `ensembles.py` scores them |
| `ensembles.py` | `results/ensembles/` | All fixed ensembles, and how the errors relate |
| `report/policy_transfer.py` | `report/policy_transfer.csv` | The rules of approach B with the new measurements |
| `report/figures.py` | `report/figures/` | The five figures |
| `report/contrast.py` | `report/contrast.csv` | Brightness and roughness of carbide and matrix, to explain the failure in AsCast |

Every `results/` folder has `roi_results.csv`, with one row per region and method, and `summary.json`, with metrics, settings, checks and fingerprints. Fractions run from 0 to 1. A positive `signed_error_pp` means too much carbide.

In the result files, a method name ends with its readout: `/hard` is the mask area, `/soft` the mean score and `/half` the mean of both.

| Name | Meaning |
| --- | --- |
| `early_fusion` | Joined BSE and SE features, the original model |
| `se_extratrees`, `se_forest`, `se_ensemble` | SE only: ExtraTrees, multiscale Random Forest, both |
| `equal_detectors`, `late_fusion` | Both detectors, with 50% or 25% BSE |
| `micronet`, `micronet_fused` | The fine-tuned network on SE, and 25% BSE + 75% network |
| `resnet18` | The frozen ResNet-18 network |
| `mixed_se`, `mixed_fusion`, `forest_half`, `area_...` | Ensembles of classical models and one network, named after the dot |

## Limits

- **Three specimens.** Twelve regions are not twelve independent tests. One specimen can decide an average, so read [the values per specimen](report/figures/specimens.png) too.
- **Reused test data.** Later methods were designed after the results of earlier ones on the same specimens were known. This makes the progress look better than it may be.
- **Approximate reference.** The masks were drawn with machine help and corrected by experts, using both detectors.
- **No test of the pretraining itself.** We did not train the same network from random weights, so we cannot say how much of the gain comes from MicroNet's pretraining.
- **Replay only.** Cost is scan time from the records. Nothing ran on a microscope.

**Next step.** Freeze the two recommended methods and the mixed fusion, then score them once on a specimen that nobody has used. The dataset has no fourth specimen, so this needs new annotated images.

## Sources and credit

- **Images and masks:** [HCCI SEM dataset v1](https://doi.org/10.5281/zenodo.21931379) by Bachmann, Stiefel, Müller and Mücklich, CC BY 4.0. We use 48 images, a central crop and one binary carbide mask per region. The example figure shows cropped, contrast-stretched and tinted images.
- **Evaluation code:** the [DL4EM starter](https://github.com/DL4EM/michack3-reliable-sem) (MIT, see `LICENSE.upstream`). We use its replay, splits, normalization and metrics unchanged.
- **Pretrained weights:** [MicroNet](https://github.com/nasa/pretrained-microscopy-models) by Stuckner, Harder and Smith, NASA (MIT). [Paper](https://doi.org/10.1038/s41524-022-00878-5).
- **Idea of separate detector models:** [Nezhadinho](https://github.com/aslan-ng/sem-when-to-stop/tree/f23ff251614caaf8aa11b0adbf4deb0ecfc48ab4) studied independent detectors and ensembles on this dataset first, which motivated our follow-up. We used none of that code, and those results are not ours.

We did not add a license of our own to this folder.

## Use of AI

Claude Code (Anthropic) wrote the code in `sem_cv/` and `sem_policy/`, ran the experiments, and drafted the documents and figures. It followed the instructions of the team member responsible for this part. ChatGPT (OpenAI) helped with planning, prompts and review. Codex (OpenAI) was also used in the project, but not for the code in these two folders.
