# Public data and reproducibility

Source: [HCCI SEM dataset v1, Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379), published 14 August 2026. Authors: Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution and identify our selected subset and crop as changes when sharing derived data.

`source.json` pins the record, original archive name, exact size and published MD5. `selection.csv` explicitly lists the 48 public file IDs with region, specimen, detector and numeric dwell. Metadata is rechecked against the source workbook during preparation. The source description refers to 777 images; the available archive has 774 image/mask pairs. This selected subset has 48 complete pairs.

## Selection and labels

- Microscope: Helios NanoLab; accelerating voltage 10,000 V; SE and BSE detectors.
- Three sample states/specimens: AsCast, Q980_0h_WC, Q980_9h_AC.
- Four ROIs per specimen: Overview/Detail × Nital/Vilella etching.
- Four acquisitions per ROI: SE/BSE × low/high dwell.
- **Low dwell is 0.3 or 0.5 microseconds**, depending on acquisition; high is 10 microseconds. Never replace all low values with one constant.
- Target: `EutecticCarbides_all`, magenta RGB `(255, 0, 255)` in `Classes.txt`.

The original seven-class RGB mask is checked against the known palette; unexpected colors cause an error. It becomes one binary carbide mask. All four source masks must be identical, and every source image must have the same frame shape as the mask. Only then is the exact same central crop applied to every view and label. The default 1024-pixel crop defines a crop-level area fraction. `--crop 0` retains full frames. Images retain their uint8 grayscale values; model normalization is per image.

## Output layout

```text
raw/
  Classes.txt
  Metadata_All_Samples.xlsx
  Images/<public_file_id>.png
  Masks/<public_file_id>_Mask.png
  checksums.json
processed/
  index.json                  ROI/specimen, crop, source IDs, numeric dwell
  images/<roi>__<view>.npy      four arrays per ROI
  labels/<roi>.npy             one common binary reference per ROI
```

All these directories are gitignored. `checksums.json` records SHA256 of the retrieved members and ZIP CRC32. ZIP CRC checks catch transfer corruption; they are not an independently published cryptographic digest. For an original local ZIP, the entire archive must match its published MD5 before members are read. HTTPS and the pinned record/size identify the partial-download source.

An interrupted member download can be restarted by running the same command; current implementation refetches the selected files. After successful fetching, `--prepare-only` reruns metadata checks and preprocessing without network access. The selected raw files may still take hundreds of MB; allow at least 1 GB of free disk space. The full ZIP option needs >4.3 GB plus extracted/processed data.

## Scientific limits

There are **12 annotations across only three specimens**, not 48 independent labeled specimens. Labels were created using WEKA segmentation and expert correction, with SE and BSE contrast; this can favor a detector. Detail/Overview spatial nesting is not established, so all regions of a specimen remain in the same fold. Registered-frame pixel calibration is unspecified; fractions are valid but physical dimensions and electron-dose calculations are not supported here. The order/simultaneity of paired detector captures is unknown; replay treats every requested image as a separate charged observation.
