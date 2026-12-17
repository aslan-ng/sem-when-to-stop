"""Evaluate predeclared blends of the two outer-holdout probability maps."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, Replay
from sem_stop.segmentation_study import measurements

VIEWS = ("bse_low", "se_low")


def predictions(path):
    with (path / "roi_results.csv").open() as f:
        return {(r["policy"], r["roi"]): r for r in csv.DictReader(f)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forest", type=Path, required=True)
    parser.add_argument("--micronet", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset(args.data)
    rows = []
    with ExitStack() as stack:
        families = {"forest": args.forest, "micronet": args.micronet}
        tables = {name: predictions(path) for name, path in families.items()}
        maps = {
            (name, view): stack.enter_context(np.load(path / f"{view}_probabilities.npz"))
            for name, path in families.items()
            for view in VIEWS
        }

        for r in dataset.regions:
            roi = r["roi"]
            target = dataset.label(roi)
            for objective in ("hits", "mae"):
                def margin(name, view):
                    row = tables[name][f"{name}_{objective}_{view}", roi]
                    return maps[name, view][f"{objective}/{roi}"] - float(row["threshold"])

                bse = (margin("forest", "bse_low") + margin("micronet", "bse_low")) / 2
                se = (margin("forest", "se_low") + margin("micronet", "se_low")) / 2
                blends = {
                    "same_bse": (bse, "bse_low"),
                    "same_se": (se, "se_low"),
                    "dual_equal": ((bse + se) / 2, "se_low"),
                    "dual_se75": (0.25 * bse + 0.75 * se, "se_low"),
                    "rf_se_smooth": (gaussian_filter(margin("forest", "se_low"), 1), "se_low"),
                    "se_blend_smooth": (gaussian_filter(se, 1), "se_low"),
                }
                for name, (score, last_view) in blends.items():
                    replay = Replay(r, dataset.image)
                    replay.request("bse_low")
                    obs = replay.request(last_view)
                    error, iou = measurements(score, target, 0)
                    policy = f"blend_{objective}_{name}"
                    directory = args.out / policy
                    directory.mkdir(exist_ok=True)
                    Image.fromarray(score >= 0).save(directory / f"{roi}.png")
                    rows.append(dict(
                        roi=roi, specimen=r["specimen"], policy=policy, accepted=True,
                        reference_fraction=float(target.mean()),
                        prediction_fraction=float((score >= 0).mean()),
                        error_pp=error, iou=iou, requested=";".join(replay.requested),
                        observations=len(replay.requested), cost_proxy=obs.accumulated_cost,
                    ))
    with (args.out / "roi_results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(
        summarize(rows, 5), indent=2, allow_nan=False
    ))


if __name__ == "__main__":
    main()
