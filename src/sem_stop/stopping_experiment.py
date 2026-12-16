"""Matched replay controls for sequential acceptance and acquisition."""

import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np

from reliable_sem.benchmark import budget_matched_random, summarize
from reliable_sem.core import Dataset, Replay, iou

from .stopping import LOW, SE, Estimators, Reliability, episode, rule
from .stopping_agent import choose


def controls(plans: dict, costs: list, seeds: list) -> dict:
    """Allocation and acceptance are randomized separately with fixed fold totals."""
    result = {}
    n = len(costs)
    all_ids = set(range(n))
    result["always_bse"] = (set(), all_ids)
    result["always_se"] = (all_ids, all_ids)
    for name, (selected, accepted) in plans.items():
        result[name] = (selected, accepted)
        result[name + "/full"] = (selected, all_ids)
        for seed in seeds:
            subset = budget_matched_random(costs, selected, seed)
            keep = set(
                np.random.default_rng([seed, 1]).choice(n, len(accepted), replace=False)
            )
            result[f"{name}/random/{seed}"] = (subset, keep)
            result[f"{name}/random_full/{seed}"] = (subset, all_ids)
    return result


def fold(
    ds: Dataset, held: str, train: list, test: list, config: dict
) -> tuple[list, dict]:
    if (
        len(test) != 4
        or any(r["specimen"] == held for r in train)
        or any(r["specimen"] != held for r in test)
    ):
        raise ValueError("Invalid specimen split")
    start = perf_counter()
    risk = Reliability.fit(train, ds, config)
    model = Estimators.fit(train, ds, config)
    trace = {"specimen": held, "fit_s": perf_counter() - start, "episodes": []}
    policies = {}
    for cutoff in config["gain_thresholds_pp"]:
        policies[f"gain_{cutoff}"] = lambda report, images, c=cutoff: rule(
            report, config["min_hits"], c
        )
    if config.get("study") == "consistency":
        from .consistency import policies as study_policies

        policies.update(study_policies(config))
    elif config["model"]:
        for vision in (False, True):
            policies["vision" if vision else "numeric"] = partial(
                choose, model=config["model"], vision=vision, options=config["options"]
            )
    plans = {}
    cache = {}
    for name, policy in policies.items():
        selected, accepted = set(), set()
        for i, r in enumerate(test):
            replay = Replay(r, ds.image)

            def measure(image: np.ndarray, low, index: int = i):
                key = (index, low is not None)
                if key not in cache:
                    cache[key] = model.measure(image, low)
                return cache[key]

            _, steps = episode(replay, measure, risk, policy, config["extra_dwell_us"])
            if SE in replay.requested:
                selected.add(i)
            if steps[-1]["action"] == "accept":
                accepted.add(i)
            trace["episodes"].append({"roi": r["roi"], "policy": name, "steps": steps})
        plans[name] = (selected, accepted)
    costs = [
        float(r["views"][SE]["dwell_s"] * 1e6 * np.prod(r["crop_yxhw"][-2:]))
        for r in test
    ]
    frozen = controls(plans, costs, config["random_seeds"])
    # Only now complete the always-SE arm. Replay each endpoint once and reuse
    # its recorded cost and measurement for policies with that exact path.
    endpoints = {}
    for i, r in enumerate(test):
        replay = Replay(r, ds.image)
        low = replay.request(LOW)
        endpoints[i, False] = (cache[i, False], [float(low.accumulated_cost)])
        replay.budget = replay.cost + config["extra_dwell_us"] * low.image.size
        se = replay.request(SE)
        if (i, True) not in cache:
            cache[i, True] = model.measure(se.image, cache[i, False])
        endpoints[i, True] = (
            cache[i, True],
            [float(low.accumulated_cost), float(se.accumulated_cost)],
        )
    truth = [ds.label(r["roi"]) for r in test]
    rows = []
    for name, (selected, accepted) in frozen.items():
        for i, r in enumerate(test):
            pred, history = endpoints[i, i in selected]
            ref = float(truth[i].mean())
            rows.append(
                {
                    "specimen": held,
                    "roi": r["roi"],
                    "policy": name,
                    "accepted": i in accepted,
                    "prediction_fraction": pred.fraction,
                    "reference_fraction": ref,
                    "error_pp": 100 * abs(pred.fraction - ref),
                    "iou": None if pred.mask is None else iou(pred.mask, truth[i]),
                    "requested": LOW + ";" + SE if i in selected else LOW,
                    "observations": len(history),
                    "cost_proxy": history[-1],
                    "cumulative_costs": json.dumps(history),
                }
            )
    return rows, trace


def aggregate(rows: list, config: dict) -> dict:
    stats = summarize(rows, config["tolerance_pp"])
    for name, s in stats.items():
        group = [r for r in rows if r["policy"] == name]
        s.update(
            accepted=sum(r["accepted"] for r in group),
            upgrades=sum(r["observations"] - 1 for r in group),
            wrong=sum(
                r["accepted"] and r["error_pp"] > config["tolerance_pp"] for r in group
            ),
        )
    for name, s in stats.items():
        if "/" in name or name.startswith("always_"):
            continue
        for arm in ("random", "random_full"):
            values = [
                stats[f"{name}/{arm}/{seed}"]["mae_pp"]
                for seed in config["random_seeds"]
            ]
            s[arm + "_mae_pp"] = (
                None
                if values[0] is None
                else {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values)),
                    "min": min(values),
                    "max": max(values),
                }
            )
    return stats


def run(data: Path, results: Path, config: dict) -> Path:
    ds = Dataset(data)
    source = "synthetic" if ds.synthetic else "hcci"
    model = config["model"] or "cpu"
    version = "v0.7.0" if config.get("study") == "consistency" else "v0.5.0"
    path = results / f"{source}-{version}-{model.replace(':', '-')}-{uuid4().hex[:8]}"
    path.mkdir(parents=True)
    print(path, flush=True)
    (path / "settings.json").write_text(
        json.dumps({**config, "source": source}, indent=2)
    )
    rows = []
    with (path / "traces.jsonl").open("x") as f:
        for held, train, test in ds.folds():
            print(held, flush=True)
            batch, trace = fold(ds, held, train, test, config)
            rows.extend(batch)
            print(json.dumps(trace, allow_nan=False), file=f, flush=True)
    with (path / "roi_results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path / "summary.json").write_text(
        json.dumps(aggregate(rows, config), indent=2, allow_nan=False)
    )
    return path
