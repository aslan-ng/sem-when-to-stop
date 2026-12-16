"""Compare locked batch allocations with equal-cost random upgrades."""

import csv
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import sklearn

from reliable_sem.benchmark import budget_matched_random, summarize
from reliable_sem.core import Dataset, Replay, iou

from .ranking import rank, validate
from .supervised import HIGH, LOW, PixelForest, fit_gain


def allocations(orders: dict, costs: list[float], config: dict) -> dict:
    """Freeze every counterfactual before the first high observation."""
    if len(costs) != 4 or len(set(costs)) != 1:
        raise ValueError("Requires four equal-cost upgrades")
    plans = {}
    for count in config["budgets"]:
        if type(count) is not int or not 0 <= count <= 4:
            raise ValueError("Invalid upgrade budget")
        for name, order in orders.items():
            plans[count, name] = set(validate(list(order))[:count])
        for seed in config["random_seeds"]:
            plans[count, f"random_{seed}"] = budget_matched_random(
                costs, plans[count, "gain"], seed
            )
    return plans


def decide(
    reports: list[dict], images: list[np.ndarray], models: list[str], options: dict
) -> dict:
    decisions = {
        "gain": {"order": sorted(range(4), key=lambda i: -reports[i]["gain_pp"])}
    }
    for name in models:
        from .models import ollama

        try:
            for mode in ("numeric", "vision"):
                decisions[f"{name}_{mode}"] = rank(
                    reports, images if mode == "vision" else [], name, options
                )
        finally:
            ollama({"model": name, "messages": [], "keep_alive": 0})
    return decisions


def fold(
    dataset: Dataset, held: str, train: list, test: list, config: dict
) -> tuple[list, dict]:
    if len(test) != 4 or any(r["specimen"] == held for r in train):
        raise ValueError("Invalid specimen split")
    start = perf_counter()
    gain = fit_gain(train, dataset.image, dataset.label, config)
    forest = PixelForest.fit(train, dataset.image, dataset.label, **config["forest"])
    fitted = perf_counter()
    costs = [
        float(r["views"][HIGH]["dwell_s"] * 1e6 * np.prod(r["crop_yxhw"][-2:]))
        for r in test
    ]
    images, reports, cache = [], [], {}
    for i, r in enumerate(test):
        obs = Replay(r, dataset.image).request(LOW)
        images.append(obs.image)
        pred = forest.predict(obs.image, LOW)
        cache[i, LOW] = pred
        sensitivity, noise, contrast = pred.features
        reports.append(
            {
                "index": i,
                "fraction": pred.fraction,
                "sensitivity": sensitivity,
                "noise": noise,
                "contrast": contrast,
                "gain_pp": float(gain.predict([pred.features])[0]),
            }
        )
    measured = perf_counter()
    decisions = decide(reports, images, config["models"], config["options"])
    plans = allocations({k: v["order"] for k, v in decisions.items()}, costs, config)
    locked = perf_counter()
    # Each arm pays independently. Cache only pixel computation across identical requests.
    rows = []
    for (count, policy), selected in plans.items():
        for i, r in enumerate(test):
            replay = Replay(r, dataset.image)
            low = replay.request(LOW)
            history = [float(low.accumulated_cost)]
            if i in selected:
                replay.budget = replay.cost + costs[i]
                obs = replay.request(HIGH)
                history.append(float(obs.accumulated_cost))
                if (i, HIGH) not in cache:
                    cache[i, HIGH] = forest.predict(obs.image, HIGH)
            pred = cache[i, replay.requested[-1]]
            rows.append(
                {
                    "specimen": held,
                    "roi": r["roi"],
                    "index": i,
                    "policy": policy,
                    "upgrades": count,
                    "accepted": True,
                    "prediction_fraction": pred.fraction,
                    "requested": ";".join(replay.requested),
                    "observations": len(history),
                    "cumulative_costs": json.dumps(history),
                    "cost_proxy": float(replay.cost),
                }
            )
    truth = [dataset.label(r["roi"]) for r in test]
    for row in rows:
        i = row["index"]
        ref = float(truth[i].mean())
        pred = cache[i, HIGH if row["observations"] == 2 else LOW]
        row.update(
            reference_fraction=ref,
            error_pp=100 * abs(row["prediction_fraction"] - ref),
            iou=iou(pred.mask, truth[i]),
        )
    return rows, {
        "specimen": held,
        "reports": reports,
        "decisions": decisions,
        "fit_s": fitted - start,
        "low_s": measured - fitted,
        "decision_s": locked - measured,
        "replay_and_scoring_s": perf_counter() - locked,
    }


def aggregate(rows: list, config: dict) -> dict:
    results = {}
    for k in config["budgets"]:
        stats = summarize(
            [r for r in rows if r["upgrades"] == k], config["tolerance_pp"]
        )
        random = [stats[f"random_{s}"] for s in config["random_seeds"]]
        distribution = {}
        for metric in ("mae_pp", "iou", "wrong_stop_fraction_of_all", "cost_proxy"):
            x = [r[metric] for r in random]
            distribution[metric] = {
                "mean": float(np.mean(x)),
                "sd": float(np.std(x)),
                "min": min(x),
                "max": max(x),
            }
        results[k] = {
            "mean_observations": 1 + k / 4,
            "policies": stats,
            "random_distribution": distribution,
        }
    return results


def run(data: Path, results: Path, config: dict) -> Path:
    dataset = Dataset(data)
    source = "synthetic" if dataset.synthetic else "hcci"
    path = results / f"{source}-v0.3.0-batch-{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    print(path, flush=True)
    (path / "settings.json").write_text(
        json.dumps(
            dict(
                **config,
                source=source,
                sklearn=sklearn.__version__,
                numpy=np.__version__,
            ),
            indent=2,
        )
    )
    rows = []
    with (path / "traces.jsonl").open("x") as traces:
        for held, train, test in dataset.folds():
            print("Evaluating", held, flush=True)
            batch, trace = fold(dataset, held, train, test, config)
            rows.extend(batch)
            print(json.dumps(trace), file=traces, flush=True)
    with (path / "roi_results.csv").open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path / "summary.json").write_text(
        json.dumps(aggregate(rows, config), indent=2, allow_nan=False)
    )
    return path
