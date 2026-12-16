"""Full-coverage, specimen-held-out evaluation with fixed acquisition paths."""

import csv
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import sklearn

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, Replay, iou

from .fusion import INPUTS, LOW, SE, fit_measurements
from .supervised import pixel_features


def evaluate_fold(
    dataset: Dataset, held: str, train: list, test: list, config: dict
) -> tuple[list, dict]:
    if any(r["specimen"] == held for r in train) or any(
        r["specimen"] != held for r in test
    ):
        raise ValueError("Invalid outer split")
    start = perf_counter()
    mean, models = fit_measurements(train, dataset.image, dataset.label, config)
    trace = {
        "specimen": held,
        "fit_s": perf_counter() - start,
        "inner_ridge_mae_pp": {k: m.validation_mae_pp for k, m in models.items()},
        "regions": [],
    }
    pending = []
    for region in test:
        roi = region["roi"]
        replay = Replay(region, dataset.image)
        features, history = {}, []
        record = {"roi": roi, "steps": []}
        for view in (LOW, SE):
            tick = perf_counter()
            obs = replay.request(view)
            if view == LOW:
                replay.budget = replay.cost + config["extra_dwell_us"] * obs.image.size
            history.append(float(obs.accumulated_cost))
            features[view] = pixel_features(obs.image, config["forest"]["scales"])
            predictions = {"training_mean": mean} if view == LOW else {}
            masks = {}
            for name, views in INPUTS.items():
                if views[-1] != view:
                    continue
                estimates, mask = models[name].predict(
                    [features[v] for v in views], obs.image.shape
                )
                predictions.update(
                    {f"{name}_{method}": value for method, value in estimates.items()}
                )
                masks[f"{name}_hard"] = mask
            record["steps"].append(
                {
                    "view": view,
                    "cost_proxy": history[-1],
                    "elapsed_s": perf_counter() - tick,
                    "predictions": predictions,
                }
            )
            for policy, value in predictions.items():
                row = {
                    "specimen": held,
                    "roi": roi,
                    "policy": policy,
                    "accepted": True,
                    "prediction_fraction": value,
                    "requested": ";".join(replay.requested),
                    "observations": len(history),
                    "cost_proxy": history[-1],
                    "cumulative_costs": json.dumps(history),
                }
                pending.append((row, masks.get(policy)))
        trace["regions"].append(record)
    # All measurements for this fold are locked before accessing reference masks.
    truth = {r["roi"]: dataset.label(r["roi"]) for r in test}
    rows = []
    for row, mask in pending:
        target = truth[row["roi"]]
        ref = float(target.mean())
        row.update(
            reference_fraction=ref,
            error_pp=100 * abs(row["prediction_fraction"] - ref),
            iou=None if mask is None else iou(mask, target),
        )
        rows.append(row)
    return rows, trace


def run(data: Path, results: Path, config: dict) -> Path:
    dataset = Dataset(data)
    source = "synthetic" if dataset.synthetic else "hcci"
    path = results / f"{source}-v0.4.0-fusion-{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    print(path, flush=True)
    settings = {
        **config,
        "source": source,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
    }
    (path / "settings.json").write_text(json.dumps(settings, indent=2))
    rows = []
    with (path / "traces.jsonl").open("x") as traces:
        for held, train, test in dataset.folds():
            print("Evaluating", held, flush=True)
            batch, trace = evaluate_fold(dataset, held, train, test, config)
            rows.extend(batch)
            print(json.dumps(trace, allow_nan=False), file=traces, flush=True)
    with (path / "roi_results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, config["tolerance_pp"])
    (path / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for policy in (config["primary"], "training_mean"):
        print(f"{policy}: {summary[policy]['mae_pp']:.3f} pp")
    return path
