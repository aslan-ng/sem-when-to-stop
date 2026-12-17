"""Evaluate selective SE acquisition and selective reporting on the fixed HCCI endpoints."""

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path

from sem_stop.adaptive_policy import (
    acquisition_evidence, acquisition_scores, chosen_state, evaluate, fit_rules,
    matched_plans, random_summary, validate_folds,
)


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(inner, test, out, gain_target):
    validate_folds(inner, test)
    alpha = 10.0
    folds = sorted({r["held"] for r in test})
    groups = {held: [r for r in test if r["held"] == held] for held in folds}
    predictions, group_scores = {}, {}
    decisions = []
    cost = {r["roi"]: r["se_extra_cost"] for r in test}
    for held, group in groups.items():
        training = [r for r in inner if r["held"] == held]
        gain, risk = fit_rules(training, alpha, gain_target)
        available = [acquisition_evidence(r) for r in group]
        scores = acquisition_scores(gain, available)
        group_scores[held] = scores
        for row in group:
            roi = row["roi"]
            predictions[roi] = risk
            decisions.append(dict(
                specimen=held, roi=roi, disagreement_pp=scores["disagreement"][roi],
                gain_target=gain_target, predicted_gain=scores["ridge_gain"][roi], se_cost=cost[roi],
            ))
    write_csv(out / "bse_decision_scores.csv", decisions)

    def evaluate_policy(name, bought, random=True):
        result = dict(policy=name, **evaluate(test, bought))
        if random:
            for label, per_specimen in (("fold_matched", True), ("pooled_matched", False)):
                plans = matched_plans(test, groups.values(), bought, per_specimen)
                result[label] = random_summary(test, plans)
                if label == "pooled_matched":
                    outcomes = [evaluate(test, plan) for plan in plans]
                    result["retrospective_oracle"] = dict(
                        lowest_mae_pp=min(x["mae_pp"] for x in outcomes),
                        highest_hits=max(x["hits"] for x in outcomes),
                    )
        result["requested_se"] = sorted(bought)
        return result

    base = {"always_bse": set(), "always_dual": {r["roi"] for r in test}}
    reports, routes = [], dict(base)
    for name, bought in base.items():
        reports.append(evaluate_policy(name, bought, random=False))
    gain_cutoffs = (0, 2, 5) if gain_target == "mae" else (0, 0.1, 0.25)
    for method in ("disagreement", "ridge_gain"):
        for n in (1, 2, 3):
            selected = set()
            for scores in group_scores.values():
                score = scores[method]
                rank = (lambda roi: (-score[roi] / cost[roi], roi)) if method == "ridge_gain" else (
                    lambda roi: (-score[roi], roi)
                )
                selected.update(sorted(score, key=rank)[:n])
            name = f"{method}_batch_{n}"
            reports.append(evaluate_policy(name, selected))
            routes[name] = selected
        boundaries = (5, 10, 20) if method == "disagreement" else gain_cutoffs
        for boundary in boundaries:
            selected = {
                roi for scores in group_scores.values()
                for roi, score in scores[method].items() if score > boundary
            }
            name = f"{method}_pointwise_gt_{boundary}"
            reports.append(evaluate_policy(name, selected))
            routes[name] = selected

    def predicted_risk(row, bought):
        state = chosen_state(row["roi"], bought)
        evidence = row["estimates"][state]["risk_features"]
        return max(0.0, float(predictions[row["roi"]][state].predict([evidence])[0]))

    coverage = []
    for name in ("always_bse", "always_dual", "disagreement_batch_2", "ridge_gain_batch_2"):
        bought = routes[name]
        risk = {r["roi"]: predicted_risk(r, bought) for r in test}
        order = sorted(risk, key=lambda roi: (risk[roi], roi))
        for n in (3, 6, 9, 12):
            keep = set(order[:n])
            comparator = list(combinations(order, n))
            coverage.append(dict(route=name, criterion=f"rank_{n}", **evaluate(test, bought, keep),
                                 random_coverage=random_summary(test, comparator, bought),
                                 retained=sorted(keep)))
        for threshold in (5, 10, 15):
            keep = {roi for roi, value in risk.items() if value <= threshold}
            coverage.append(dict(route=name, criterion=f"pointwise_le_{threshold}",
                                 **evaluate(test, bought, keep), retained=sorted(keep)))
    detailed = []
    for name, bought in routes.items():
        for row in test:
            roi = row["roi"]
            state = chosen_state(roi, bought)
            measurement = row["estimates"][state]
            detailed.append(dict(
                policy=name, roi=roi, specimen=row["specimen"], se_requested=roi in bought,
                predicted_fraction=measurement["fraction"], reference_fraction=row["reference_fraction"],
                error_pp=measurement["error_pp"], iou=measurement["iou"],
                cost=row["bse_cost"] + (row["se_extra_cost"] if roi in bought else 0),
            ))
    write_csv(out / "acquisition_roi_results.csv", detailed)
    (out / "acquisition.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    (out / "selective_reporting.json").write_text(json.dumps(coverage, indent=2, allow_nan=False))
    (out / "settings.json").write_text(json.dumps(dict(
        ridge_alpha=alpha, gain_target=gain_target,
        batch_upgrades_per_fold=[1, 2, 3], gain_cutoffs=gain_cutoffs,
        disagreement_cutoffs_pp=[5, 10, 20], risk_cutoffs_pp=[5, 10, 15],
        ranked_coverage=[3, 6, 9, 12],
    ), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gain-target", choices=("mae", "hits"), default="mae")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inner = json.loads((args.prepared / "endpoints.json").read_text())
    test = json.loads((args.prepared / "held_out_endpoints.json").read_text())
    run(inner, test, args.out, args.gain_target)


if __name__ == "__main__":
    main()
