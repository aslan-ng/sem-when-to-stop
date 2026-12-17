"""Evaluate guided filtering, learned fusion weights, and area stacking."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from reliable_sem.core import Dataset, iou
from run_adaptive_instrument_check import paired_views
from run_area_calibration import csv_write, load_index, load_scores, verify_split
from sem_stop.adaptive_measurement import BSE, SE
from sem_stop.area_calibration import blend
from sem_stop.fusion_refinement import (
    GUIDED_EPSILON, GUIDED_RADII, LOCKED_WEIGHTS, STACK_PRIOR, STACK_SHRINKAGE, WEIGHT_GRID,
    area_inputs, fit_tolerance_stack, guided_margin, tolerance_loss, weighted_margin,
)


def learn(training, folder, views):
    grid_areas, guided_areas, inputs, targets = [], [], [], []
    for row in training:
        margins, raw = load_scores(folder, row)
        images, _, truth = views[row["roi"]]
        locked = blend(margins, "dual")
        grid_areas.append([(weighted_margin(margins, *w) >= 0).mean() for w in WEIGHT_GRID])
        guided_areas.append([(guided_margin(locked, images[SE], r) >= 0).mean() for r in GUIDED_RADII])
        inputs.append(area_inputs(margins, raw))
        targets.append(truth.mean())
    target = np.array(targets)
    grid_error = 100 * np.abs(np.array(grid_areas) - target[:, None])
    guided_error = 100 * np.abs(np.array(guided_areas) - target[:, None])
    penalty = [2 * abs(se - 0.75) + abs(forest - 0.5) for se, forest in WEIGHT_GRID]
    mae, tol = [
        min(range(len(WEIGHT_GRID)), key=lambda i: objective(grid_error[:, i]) + penalty[i])
        for objective in (np.mean, tolerance_loss)
    ]
    guide = min(range(len(GUIDED_RADII)),
                key=lambda i: tolerance_loss(guided_error[:, i]) + 0.05 * GUIDED_RADII[i])
    return dict(mae_weights=WEIGHT_GRID[mae], tolerance_weights=WEIGHT_GRID[tol],
                guided_radius=GUIDED_RADII[guide],
                stack_weights=fit_tolerance_stack(np.array(inputs), target).tolist())


def predictions(margins, raw, images, learned):
    locked = weighted_margin(margins, *LOCKED_WEIGHTS)
    tolerance = weighted_margin(margins, *learned["tolerance_weights"])
    radius = learned["guided_radius"]
    maps = {
        "hard_reference": locked,
        "weight_mae": weighted_margin(margins, *learned["mae_weights"]),
        "weight_tolerance": tolerance,
        "box_fixed": uniform_filter(locked, 15),
        "guided_fixed": guided_margin(locked, images[SE], 7),
        "guided_selected": guided_margin(locked, images[SE], radius),
        "weight_tolerance_guided": guided_margin(tolerance, images[SE], radius),
    }
    for name, margin in maps.items():
        mask = margin >= 0
        yield name, float(mask.mean()), mask
    estimates = area_inputs(margins, raw)
    yield "raw_hybrid_half", float(estimates[:2].mean()), None
    yield "area_stack_tolerance", float(estimates @ learned["stack_weights"]), None


def summarize(rows, per_specimen=False):
    keys = ["trial", "method"] + (["specimen"] if per_specimen else [])
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    summary = []
    for key, group in groups.items():
        assert len({r["roi"] for r in group}) == len(group) == (4 if per_specimen else 12)
        errors = np.array([r["error_pp"] for r in group])
        overlap = [r["iou"] for r in group if r["iou"] is not None]
        n = len(group)
        hits = int((errors <= 5).sum())
        summary.append(dict(zip(keys, key, strict=True)) | dict(
            answered=n, coverage=1, within_5=hits, wrong=n - hits, mae_pp=float(errors.mean()),
            max_pp=float(errors.max()), mean_iou=float(np.mean(overlap)) if overlap else None,
            mean_cost=float(np.mean([r["cost"] for r in group])),
            delta_mae_pp=float(np.mean([r["delta_pp"] for r in group])),
            gained_hits=sum(r["gained"] for r in group), lost_hits=sum(r["lost"] for r in group),
        ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset("data/processed")
    calibration = load_index(args.calibration)
    folds = {held: train for held, train, _ in dataset.folds()}
    verify_split(calibration["records"], set(folds))
    assert calibration["instrument"] == "Helios NanoLab" and calibration["seed"] == 17

    canonical = {}
    for r in dataset.regions:
        roi = r["roi"]
        images = {view: dataset.image(roi, view) for view in (BSE, SE)}
        cost = sum(r["views"][view]["dwell_s"] * 1e6 * images[view].size for view in images)
        canonical[roi] = (images, cost, dataset.label(roi))

    parameters = {}
    for held, train in folds.items():
        records = [r for r in calibration["records"] if r["held"] == held and r["role"] == "calibration"]
        assert len(records) == 8 and {r["roi"] for r in records} == {r["roi"] for r in train}
        parameters[held] = learn(records, args.calibration, canonical)
    (args.out / "parameters.json").write_text(json.dumps(parameters, indent=2))
    (args.out / "protocol.json").write_text(json.dumps(dict(
        fixed_weights=LOCKED_WEIGHTS, weight_grid=WEIGHT_GRID, guided_radii=GUIDED_RADII,
        guided_epsilon=GUIDED_EPSILON, stack_prior=STACK_PRIOR.tolist(), stack_shrinkage=STACK_SHRINKAGE,
        calibration=str(args.calibration), tests=list(map(str, args.test)),
    ), indent=2))

    rows = []
    for folder in args.test:
        index = load_index(folder)
        verify_split(index["records"], set(folds))
        assert index["score_keys"] == calibration["score_keys"]
        instrument = index["instrument"]
        trial = f"{instrument} seed {index['seed']}"
        views = canonical
        if instrument != "Helios NanoLab":
            pairs = paired_views(args.archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", instrument)
            views = {roi: (images, sum(costs.values()), truth) for roi, (images, costs, truth) in pairs.items()}
        for r in index["records"]:
            if r["role"] != "test":
                continue
            margins, raw = load_scores(folder, r)
            images, cost, truth = views[r["roi"]]
            assert margins.shape == (4, 1024, 1024) and truth.shape == (1024, 1024)
            target = float(truth.mean())
            hard_error = 100 * abs((blend(margins, "dual") >= 0).mean() - target)
            for name, estimate, mask in predictions(margins, raw, images, parameters[r["held"]]):
                error = 100 * abs(estimate - target)
                rows.append(dict(
                    trial=trial, specimen=r["held"], roi=r["roi"], method=name, estimate=estimate,
                    reference_fraction=target, error_pp=error, delta_pp=error - hard_error,
                    gained=error <= 5 < hard_error, lost=hard_error <= 5 < error,
                    iou=iou(mask, truth) if mask is not None else None, cost=cost,
                ))
        print(f"Scored {trial}", flush=True)
    csv_write(args.out / "roi_results.csv", rows)
    csv_write(args.out / "summary.csv", summarize(rows))
    csv_write(args.out / "specimen_summary.csv", summarize(rows, per_specimen=True))


if __name__ == "__main__":
    main()
