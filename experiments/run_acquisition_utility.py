"""Compare acquisition utilities across fixed, exactly matched SE dwell budgets."""

import argparse
from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from run_area_calibration import csv_write
from sem_stop.adaptive_policy import acquisition_evidence, evaluate, validate_folds

BUDGETS = {3: (1, 0), 6: (1, 1), 9: (2, 1)}
WRONG_STOP_PENALTY = 5.0
KERNEL_PRIOR = 2.0
RIDGE_ALPHA = 10.0


def fit_scores(training, evidence):
    """Use only training outcomes and BSE-only evidence for new regions."""
    train_features = [r["bse_features"] for r in training]
    scale = StandardScaler().fit(train_features)
    x = scale.transform(train_features)
    query = scale.transform([e.bse_features for e in evidence])
    bse, dual = (np.array([r["estimates"][state]["error_pp"] for r in training]) for state in ("bse", "dual"))
    mae_gain = bse - dual
    hit_gain = (dual <= 5).astype(float) - (bse <= 5)
    utility_gain = mae_gain + WRONG_STOP_PENALTY * hit_gain
    scores = {
        "bse_disagreement": [e.bse_features[0] for e in evidence],
        "ridge_mae": Ridge(alpha=RIDGE_ALPHA).fit(x, mae_gain).predict(query),
        "ridge_hits": Ridge(alpha=RIDGE_ALPHA).fit(x, hit_gain).predict(query),
        "ridge_joint": Ridge(alpha=RIDGE_ALPHA).fit(x, utility_gain).predict(query),
    }
    weights = np.exp(-0.5 * ((query[:, None] - x[None, :]) ** 2).mean(axis=-1))
    specimens = np.array([r["specimen"] for r in training])
    shrinkage = []
    for specimen in sorted(set(specimens)):
        idx = specimens == specimen
        values = utility_gain[idx]
        local = weights[:, idx]
        shrinkage.append((local @ values + KERNEL_PRIOR * values.mean()) / (local.sum(1) + KERNEL_PRIOR))
    scores["kernel_joint"] = np.mean(shrinkage, axis=0)
    return {name: dict(zip((e.roi for e in evidence), values, strict=True)) for name, values in scores.items()}


def tiers(evidence):
    by_cost = defaultdict(list)
    for e in evidence:
        by_cost[e.se_extra_cost].append(e.roi)
    if sorted(map(len, by_cost.values())) != [2, 2]:
        raise ValueError("Expected two regions per dwell tier within each specimen")
    return [tuple(by_cost[cost]) for cost in sorted(by_cost)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    training = json.loads((args.prepared / "endpoints.json").read_text())
    heldout = json.loads((args.prepared / "held_out_endpoints.json").read_text())
    validate_folds(training, heldout)
    args.out.mkdir(parents=True, exist_ok=False)
    fitting, evidence, scores = {}, {}, {}
    for held in sorted({r["held"] for r in heldout}):
        fitting[held] = [r for r in training if r["held"] == held]
        evidence[held] = [acquisition_evidence(r) for r in heldout if r["held"] == held]
        scores[held] = fit_scores(fitting[held], evidence[held])
    summary, purchases = [], []
    full_dual_cost = evaluate(heldout, {r["roi"] for r in heldout})["cost_total"]
    methods = tuple(next(iter(scores.values())))
    for budget, limits in BUDGETS.items():
        per_tier = [tuple(combinations(tier, quota)) for group in evidence.values()
                    for tier, quota in zip(tiers(group), limits, strict=True)]
        plans = [frozenset().union(*parts) for parts in product(*per_tier)]
        outcomes = [evaluate(heldout, plan) for plan in plans]
        cost = outcomes[0]["cost_total"]
        assert all(r["upgrades"] == budget and np.isclose(r["cost_total"], cost) for r in outcomes)
        random_mae = mean(r["mae_pp"] for r in outcomes)
        random_hits = mean(r["hits"] for r in outcomes)
        for method in methods:
            bought = set()
            for held, group in evidence.items():
                score = scores[held][method]
                for tier, quota in zip(tiers(group), limits, strict=True):
                    bought.update(sorted(tier, key=lambda roi: (-score[roi], roi))[:quota])
            assert bought in plans
            measured = evaluate(heldout, bought)
            summary.append(dict(
                budget=budget, method=method, **measured, cost_fraction=cost / full_dual_cost,
                random_plans=len(plans), random_mae_pp=random_mae, random_hits=random_hits,
                oracle_lowest_mae_pp=min(r["mae_pp"] for r in outcomes),
                oracle_highest_hits=max(r["hits"] for r in outcomes),
            ))
            for held, group in evidence.items():
                for e in group:
                    purchases.append(dict(budget=budget, method=method, specimen=held, roi=e.roi,
                                          purchased=e.roi in bought, predicted_score=float(scores[held][method][e.roi]),
                                          extra_dwell_cost=e.se_extra_cost))
    csv_write(args.out / "summary.csv", summary)
    csv_write(args.out / "purchases.csv", purchases)
    (args.out / "protocol.json").write_text(json.dumps(dict(
        dwell_tier_quotas=BUDGETS, wrong_stop_penalty_pp=WRONG_STOP_PENALTY,
        kernel_pseudocount_per_specimen=KERNEL_PRIOR, ridge_alpha=RIDGE_ALPHA,
        input_directory=str(args.prepared),
    ), indent=2))


if __name__ == "__main__":
    main()
