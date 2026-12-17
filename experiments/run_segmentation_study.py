"""Screen settings on training specimens and score full-size held-out masks."""

import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import yaml

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, Replay
from sem_stop.segmentation_study import (
    extra_views, forest_fit, forest_probability, measurements, ranking,
)


def run_view(dataset, view, family, recipes, weights, study, training, archive, out):
    originals = {
        r["roi"]: (r["roi"], dataset.image(r["roi"], view), dataset.label(r["roi"]))
        for r in dataset.regions
    }
    groups = {
        specimen: [r["roi"] for r in test]
        for specimen, _, test in dataset.folds()
    }
    expanded = extra_views(archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", view)
    print(f"{family}/{view}: archive training examples by group = "
          f"{ {specimen: len(rows) for specimen, rows in expanded.items()} }", flush=True)
    stride = study["inner_stride"]
    cached_features = {}
    screened = {}
    rows = []
    saved = {}
    audit = {}

    def fit_recipe(name, specimens, inner=False):
        recipe = recipes[name]
        standard = [originals[roi] for g in specimens for roi in groups[g]]
        extra = [sample for g in specimens for sample in expanded.get(g, ())]
        if not recipe.get("extra_views"):
            extra = []
        if family == "forest":
            final = forest_fit(
                standard + extra, recipe, training["seed"], training["threads"], cached_features
            )
            return lambda roi, step: forest_probability(
                final, roi, originals[roi][1], recipe, cached_features, stride=step
            )
        from sem_stop.micronet import fit, predict_probability
        import torch
        effective = dict(recipe)
        if inner:
            effective["steps"] = training["screen_steps"]
        final = fit(
            [x[1:] for x in standard], weights, effective, torch.device("cpu"),
            [x[1:] for x in extra],
        )
        return lambda roi, step: predict_probability(
            final, originals[roi][1], effective
        )[::step, ::step]

    # Reuse a single-specimen fit across outer folds. Score only the other
    # training specimen when deciding settings for an outer holdout.
    for name in recipes:
        print(f"Screening {family}/{view}/{name}", flush=True)
        for learned in groups:
            model = fit_recipe(name, (learned,), inner=True)
            for evaluated in groups.keys() - {learned}:
                for roi in groups[evaluated]:
                    p = model(roi, stride)
                    target = originals[roi][2][::stride, ::stride]
                    for threshold in study["thresholds"]:
                        key = name, threshold, learned, evaluated
                        screened.setdefault(key, []).append(measurements(p, target, threshold))

    for held, _, test in dataset.folds():
        specimen_a, specimen_b = sorted(groups.keys() - {held})
        candidates = {
            (name, threshold): screened[name, threshold, specimen_a, specimen_b]
            + screened[name, threshold, specimen_b, specimen_a]
            for name, threshold in product(recipes, study["thresholds"])
        }
        finalists = {"reference": ("baseline", 0.5)}
        audit[held] = {}
        for objective in ("hits", "mae"):
            finalists[objective] = min(
                candidates,
                key=lambda option: ranking(candidates[option], training["tolerance_pp"], objective),
            )
        combo = "extra_texture" if family == "forest" else "combined"
        finalists["combined"] = min(
            (k for k in candidates if k[0] == combo),
            key=lambda k: ranking(candidates[k], training["tolerance_pp"], "hits"),
        )
        audit[held]["selected"] = finalists
        audit[held]["inner_scores"] = [
            {"recipe": key[0], "threshold": key[1],
             "hits": sum(err <= training["tolerance_pp"] for err, _ in scores),
             "mae_pp": float(np.mean([err for err, _ in scores])),
             "iou": float(np.mean([iou for _, iou in scores]))}
            for key, scores in candidates.items()
        ]
        print(f"Outer {family}/{view}/{held}: {finalists}", flush=True)
        maps = {}
        for name in dict.fromkeys(name for name, _ in finalists.values()):
            model = fit_recipe(name, (specimen_a, specimen_b))
            maps[name] = {r["roi"]: model(r["roi"], 1) for r in test}
        for label, (name, threshold) in finalists.items():
            for r in test:
                roi = r["roi"]
                replay = Replay(r, dataset.image)
                replay.request("bse_low")
                obs = replay.request(view)
                p = maps[name][roi]
                y = originals[roi][2]
                error, iou = measurements(p, y, threshold)
                rows.append(dict(
                    specimen=held, roi=roi, policy=f"{family}_{label}_{view}",
                    recipe=name, threshold=threshold, accepted=True,
                    prediction_fraction=float((p >= threshold).mean()),
                    reference_fraction=float(y.mean()), error_pp=error, iou=iou,
                    requested=";".join(replay.requested), observations=len(replay.requested),
                    cost_proxy=obs.accumulated_cost,
                ))
                if label in ("hits", "mae"):
                    saved[f"{label}/{roi}"] = p
    (out / f"{view}_selection.json").write_text(json.dumps(audit, indent=2))
    np.savez(out / f"{view}_probabilities.npz", **saved)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("forest", "micronet"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    training = yaml.safe_load(Path("configs/micronet.yaml").read_text())
    study = yaml.safe_load(Path("configs/segmentation-study.yaml").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    weights = None
    if args.family == "micronet":
        import torch
        with args.weights.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != training["weights_sha256"]:
                raise ValueError("Unexpected MicroNet weights")
        weights = torch.load(args.weights, map_location="cpu", weights_only=True)
        torch.set_num_threads(training["threads"])
        defaults = training
    else:
        defaults = study["forest_defaults"]
    recipes = {name: defaults | options for name, options in study[args.family].items()}
    (args.out / "settings.json").write_text(json.dumps(
        {"family": args.family, "training": training, "study": study}, indent=2
    ))
    dataset = Dataset(args.data)
    rows = []
    for view in training["views"]:
        rows.extend(run_view(
            dataset, view, args.family, recipes, weights, study, training, args.archive, args.out
        ))
    with (args.out / "roi_results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(
        summarize(rows, training["tolerance_pp"]), indent=2, allow_nan=False
    ))


if __name__ == "__main__":
    main()
