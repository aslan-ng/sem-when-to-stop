"""Train and ablate spatial fusion on specimen-cross-fitted, paired SEM crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reliable_sem.core import Dataset, iou
from run_adaptive_instrument_check import paired_views
from run_area_calibration import csv_write, load_index, verify_split
from run_fusion_refinement import summarize
from sem_stop.adaptive_measurement import BSE, SE
from sem_stop.spatial_refinement import (
    ARMS, CHECKPOINT_EPOCHS, PREPROCESSING, SpatialRefiner, prepare_inputs, train_refiner,
)


def load_views(dataset):
    views = {}
    for row in dataset.regions:
        roi = row["roi"]
        images = {view: dataset.image(roi, view) for view in (BSE, SE)}
        cost = sum(row["views"][view]["dwell_s"] * 1e6 * images[view].size for view in images)
        views[roi] = (images, cost, dataset.label(roi))
    return views


def inputs(path, row, images):
    margins = np.load(path / row["scores"], allow_pickle=False)
    return prepare_inputs(margins, images[BSE], images[SE])


@torch.no_grad()
def score(arms, examples, out_rows, trial, held):
    for roi, cost, truth, example in examples:
        target = float(truth.mean())
        locked = example.locked.numpy() >= 0
        locked_error = 100 * abs(locked.mean() - target)
        features, anchor, difference = [t[None] for t in (example.features, example.locked, example.detector_difference)]

        def append(method, mask, mean_share):
            fraction = float(mask.mean())
            error = 100 * abs(fraction - target)
            out_rows.append(dict(
                trial=trial, specimen=held, roi=roi, method=method, estimate=fraction, error_pp=error,
                reference_fraction=target, delta_pp=error - locked_error, gained=error <= 5 < locked_error,
                lost=locked_error <= 5 < error, iou=iou(mask, truth), cost=cost, mean_se_share=mean_share,
            ))

        append("locked", locked, 0.75)
        for name, model in arms.items():
            margin, share = model(features, anchor, difference)
            append(name, margin[0].numpy() >= 0, float(share.mean()) + 0.75)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--preprocessing-ablation", action="store_true", help="Compare cross-tail appearance augmentation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)

    dataset = Dataset("data/processed")
    folds = {held: train for held, train, _ in dataset.folds()}
    calibration = load_index(args.calibration)
    verify_split(calibration["records"], set(folds))
    if calibration["instrument"] != "Helios NanoLab" or calibration["seed"] != 17:
        raise ValueError("Training expects the locked seed-17 Helios cross-fitted cache")
    views = {"Helios NanoLab": load_views(dataset)}
    trials = []
    for path in args.test:
        index = load_index(path)
        verify_split(index["records"], set(folds))
        if index["score_keys"] != calibration["score_keys"]:
            raise ValueError("Unexpected score layout")
        instrument = index["instrument"]
        if instrument not in views:
            pairs = paired_views(args.archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", instrument)
            views[instrument] = {roi: (images, sum(costs.values()), truth)
                                 for roi, (images, costs, truth) in pairs.items()}
        trials.append((path, index))

    if args.preprocessing_ablation:
        arms = {f"appearance_{mode}": (True, "tail", mode) for mode in PREPROCESSING}
    else:
        arms = {name: (*recipe, "affine") for name, recipe in ARMS.items()}
    (args.out / "protocol.json").write_text(json.dumps(dict(
        seed=args.seed, threads=args.threads, arms=arms, checkpoints=CHECKPOINT_EPOCHS,
        training_cache=str(args.calibration), test_caches=list(map(str, args.test)),
    ), indent=2))
    rows, history = [], []
    for held, train in folds.items():
        cached = [r for r in calibration["records"] if r["held"] == held and r["role"] == "calibration"]
        assert len(cached) == 8 and {r["roi"] for r in cached} == {r["roi"] for r in train}
        examples, specimens, models = [], [], {}
        for r in cached:
            images, _, truth = views["Helios NanoLab"][r["roi"]]
            examples.append((inputs(args.calibration, r, images), torch.from_numpy(truth.astype(np.float32))))
            specimens.append(r["specimen"])
        for name, (architecture, objective, preprocessing) in arms.items():
            snapshots, trace = train_refiner(examples, specimens, architecture, objective, args.seed, preprocessing)
            history.extend(dict(specimen=held, method=name, **row) for row in trace)
            for epoch, state in snapshots.items():
                model = SpatialRefiner(architecture)
                model.load_state_dict(state)
                models[f"{name}@{epoch}"] = model.eval()
            torch.save(snapshots[CHECKPOINT_EPOCHS[-1]], args.out / f"{held}--{name}.pth")
            print(f"Trained {held}, {name}", flush=True)
        for path, index in trials:
            instrument = index["instrument"]
            test = [r for r in index["records"] if r["held"] == held and r["role"] == "test"]
            examples = []
            for r in test:
                images, cost, truth = views[instrument][r["roi"]]
                examples.append((r["roi"], cost, truth, inputs(path, r, images)))
            score(models, examples, rows, f"{instrument} seed {index['seed']}", held)
    csv_write(args.out / "roi_results.csv", rows)
    csv_write(args.out / "summary.csv", summarize(rows))
    csv_write(args.out / "specimen_summary.csv", summarize(rows, per_specimen=True))
    csv_write(args.out / "training_trace.csv", history)


if __name__ == "__main__":
    main()
