"""Test fixed averaging of two independently trained spatial refiners."""

import argparse
from pathlib import Path

import numpy as np
import torch

from reliable_sem.core import Dataset, iou
from run_area_calibration import csv_write, load_index, verify_split
from run_fusion_refinement import summarize
from run_spatial_refinement import inputs, load_views
from sem_stop.spatial_refinement import SpatialRefiner


def load_refiner(path):
    model = SpatialRefiner(cross_modal=True)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, nargs=3, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs=2, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    dataset = Dataset("data/processed")
    holdouts = {held for held, _, _ in dataset.folds()}
    data = load_views(dataset)
    records = {}
    keys = None
    for folder in args.test:
        index = load_index(folder)
        verify_split(index["records"], holdouts)
        assert index["instrument"] == "Helios NanoLab"
        assert keys is None or index["score_keys"] == keys
        keys = index["score_keys"]
        records[index["seed"]] = (folder, {r["roi"]: r for r in index["records"] if r["role"] == "test"})
    assert set(records) == {17, 41, 73} and args.checkpoints[0] != args.checkpoints[1]

    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for held, _, test in dataset.folds():
        models = [load_refiner(path / f"{held}--cross_tail.pth") for path in args.checkpoints]
        for region in test:
            roi = region["roi"]
            images, cost, truth = data[roi]
            target = float(truth.mean())
            locked, predictions = {}, {}
            for seed, (folder, index) in records.items():
                assert index[roi]["held"] == held
                sample = inputs(folder, index[roi], images)
                locked[seed] = sample.locked.numpy()
                tensors = [t[None] for t in (sample.features, sample.locked, sample.detector_difference)]
                predictions[seed] = [model(*tensors)[0][0].numpy() for model in models]

            def append(trial, method, margin, baseline):
                mask = margin >= 0
                estimate = float(mask.mean())
                error = 100 * abs(estimate - target)
                control = 100 * abs((baseline >= 0).mean() - target)
                rows.append(dict(
                    trial=trial, specimen=held, roi=roi, method=method, estimate=estimate,
                    reference_fraction=target, error_pp=error, delta_pp=error-control,
                    gained=error <= 5 < control, lost=control <= 5 < error, iou=iou(mask, truth), cost=cost,
                ))

            for seed, margins in predictions.items():
                trial = f"Helios seed {seed}"
                append(trial, "locked", locked[seed], locked[seed])
                append(trial, "refiner_mean", (margins[0] + margins[1]) / 2, locked[seed])
            stack = np.stack([margin for pair in predictions.values() for margin in pair])
            append("Helios multiple base fits", "locked_seed_17", locked[17], locked[17])
            append("Helios multiple base fits", "locked_mean", np.mean(list(locked.values()), axis=0), locked[17])
            append("Helios multiple base fits", "refiner_mean", stack.mean(axis=0), locked[17])
            append("Helios multiple base fits", "refiner_majority", (stack >= 0).sum(axis=0) - 3.5, locked[17])
    csv_write(args.out / "roi_results.csv", rows)
    csv_write(args.out / "summary.csv", summarize(rows))
    csv_write(args.out / "specimen_summary.csv", summarize(rows, per_specimen=True))


if __name__ == "__main__":
    main()
