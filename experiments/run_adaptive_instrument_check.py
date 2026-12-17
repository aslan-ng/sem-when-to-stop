"""Stress-test locked estimators on a second SEM, holding out each specimen."""

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from PIL import Image

from reliable_sem.core import Dataset
from sem_stop.adaptive_measurement import BSE, SE, FixedEstimators, endpoints, record
from sem_stop.segmentation_study import center_crop


def paired_views(archive, workbook, instrument):
    pairs = defaultdict(dict)
    book = load_workbook(workbook, read_only=True, data_only=True)
    records = iter(book.active.values)
    headers = next(records)
    for row in records:
        r = dict(zip(headers, row))
        if (r["SEM"] != instrument or r["Voltage"] != 10000
                or r["Dwell Time cat"] != "low" or r["Detector"] not in ("SE", "BSE")):
            continue
        roi = "_".join(str(r[k]) for k in ("Sample", "Kind", "Etching"))
        view = r["Detector"].lower() + "_low"
        if view in pairs[roi]:
            raise ValueError(f"Ambiguous {instrument} acquisition for {roi}/{view}")
        pairs[roi][view] = (r["File Name"], r["Dwell Time"])
    book.close()
    with ZipFile(archive) as z:
        result = {}
        for roi, pair in pairs.items():
            if pair.keys() != {BSE, SE}:
                continue
            images, masks, costs = {}, {}, {}
            for view, (fid, dwell) in pair.items():
                with Image.open(BytesIO(z.read(f"Images/{fid}.png"))) as im, Image.open(
                    BytesIO(z.read(f"Masks/{fid}_Mask.png"))
                ) as mask:
                    if im.size != mask.size:
                        raise ValueError(f"Unregistered {roi}/{view}")
                    images[view] = center_crop(im.convert("L"))
                    rgb = center_crop(mask.convert("RGB"))
                    masks[view] = np.all(rgb == (255, 0, 255), axis=-1)
                    costs[view] = float(dwell * 1e6 * images[view].size)
            if not np.array_equal(masks[BSE], masks[SE]):
                raise ValueError(f"{roi} has different BSE and SE reference masks")
            result[roi] = (images, costs, masks[BSE])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--instrument", default="Zeiss Gemini")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset("data/processed")
    study = FixedEstimators(dataset, Path("results"), args.archive, args.weights,
                            args.threads, (args.instrument,))
    test_views = paired_views(
        args.archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", args.instrument
    )
    rows = []
    for held, (train, test) in study.folds.items():
        print(f"{args.instrument}: hold out {held}", flush=True)
        functions, members = study.fit(held, train, 17, include_baseline=True)
        for r in test:
            roi = r["roi"]
            images, costs, target = test_views[roi]
            key = f"{args.instrument}:{roi}"
            maps = {pair: predict(key, images[pair[1]]) for pair, predict in functions.items()}
            rows.append(record(roi, held, held, members, images, costs,
                               endpoints(maps, maps["reference", SE]), target))
    (args.out / "endpoints.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
