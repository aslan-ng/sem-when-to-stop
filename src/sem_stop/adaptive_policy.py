"""Label-free SEM acquisition rules and exact retrospective comparators."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TOLERANCE_PP = 5.0
STATES = ("bse", "dual")


@dataclass(frozen=True)
class AcquisitionEvidence:
    roi: str
    bse_features: tuple[float, ...]
    se_extra_cost: float


def acquisition_evidence(row):
    """The rule gets BSE-only evidence and the advertised cost of acquiring SE."""
    return AcquisitionEvidence(row["roi"], tuple(row["bse_features"]), row["se_extra_cost"])


def validate_folds(crossfit, test):
    holdouts = {r["held"] for r in test}
    if {r["held"] for r in crossfit} != holdouts:
        raise ValueError("Inner and outer folds differ")
    for held in sorted(holdouts):
        training = holdouts - {held}
        inner = [r for r in crossfit if r["held"] == held]
        outer = [r for r in test if r["held"] == held]
        if (
            {r["specimen"] for r in inner} != training
            or len({r["roi"] for r in inner}) != len(inner)
            or any(set(r["trained"]) != training - {r["specimen"]} for r in inner)
            or any(r["specimen"] != held or set(r["trained"]) != training for r in outer)
            or {r["roi"] for r in inner} & {r["roi"] for r in outer}
        ):
            raise ValueError(f"Invalid specimen provenance in fold {held}")


def fit_rules(training, alpha, gain_target="mae"):
    """Fit signed expected acquisition gain and post-acquisition risks."""
    def ridge(x, y):
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y)

    targets = []
    for r in training:
        bse = r["estimates"]["bse"]["error_pp"]
        dual = r["estimates"]["dual"]["error_pp"]
        targets.append(
            bse - dual if gain_target == "mae"
            else int(dual <= TOLERANCE_PP) - int(bse <= TOLERANCE_PP)
        )
    gain = ridge([r["bse_features"] for r in training], targets)
    risk = {
        state: ridge(
            [r["estimates"][state]["risk_features"] for r in training],
            [r["estimates"][state]["error_pp"] for r in training],
        )
        for state in STATES
    }
    return gain, risk


def acquisition_scores(estimator, evidence):
    """Return scores without opening SE or reading annotations."""
    return {
        "disagreement": {e.roi: e.bse_features[0] for e in evidence},
        "ridge_gain": {
            e.roi: float(score)
            for e, score in zip(
                evidence, estimator.predict([e.bse_features for e in evidence]), strict=True
            )
        },
    }


def chosen_state(roi, bought):
    return "dual" if roi in bought else "bse"


def evaluate(rows, bought, retained=None):
    """Reveal held-out measurement errors only after actions and retention are locked."""
    selected = [r for r in rows if retained is None or r["roi"] in retained]
    errors = [r["estimates"][chosen_state(r["roi"], bought)]["error_pp"] for r in selected]
    # Include the imaging cost for declined answers as well.
    total = sum(r["bse_cost"] + (r["se_extra_cost"] if r["roi"] in bought else 0) for r in rows)
    hit = int(sum(e <= TOLERANCE_PP for e in errors))
    return dict(
        upgrades=len(bought), cost_total=total, n_answered=len(errors),
        coverage=len(errors) / len(rows), hits=hit, wrong=len(errors) - hit,
        wrong_per_answer=(len(errors) - hit) / len(errors) if errors else None,
        mae_pp=float(np.mean(errors)) if errors else None,
    )


def subset_cost(rows, subset):
    return sum(r["se_extra_cost"] for r in rows if r["roi"] in subset)


def matched_plans(rows, groups, bought, match_each_specimen):
    """Enumerate the complete random comparison distribution at identical cost."""
    subgroups = [
        tuple(r["roi"] for r in group) for group in groups
    ]
    n_by_group = [sum(roi in bought for roi in group) for group in subgroups]
    if match_each_specimen:
        candidates = [
            [
                frozenset(ids) for ids in combinations(group_ids, n)
                if np.isclose(subset_cost(group, ids), subset_cost(group, bought),
                              rtol=0, atol=1e-5)
            ]
            for group, group_ids, n in zip(groups, subgroups, n_by_group, strict=True)
        ]
        return [frozenset().union(*parts) for parts in product(*candidates)]
    target = subset_cost(rows, bought)
    return [
        frozenset(ids) for ids in combinations((r["roi"] for r in rows), len(bought))
        if np.isclose(subset_cost(rows, ids), target, rtol=0, atol=1e-5)
    ]


def random_summary(rows, plans, bought=None):
    results = [
        evaluate(rows, plan if bought is None else bought, plan if bought is not None else None)
        for plan in plans
    ]
    mae = [r["mae_pp"] for r in results if r["mae_pp"] is not None]
    hits = [r["hits"] for r in results]
    return dict(
        plans=len(results), mae_mean=float(np.mean(mae)) if mae else None,
        mae_min=min(mae) if mae else None, mae_max=max(mae) if mae else None,
        hits_mean=float(np.mean(hits)), hits_min=min(hits), hits_max=max(hits),
    )
