import copy

import pytest

from sem_stop.adaptive_policy import (
    acquisition_evidence, acquisition_scores, evaluate, fit_rules, matched_plans,
    random_summary, validate_folds,
)


def endpoint(error):
    return {"error_pp": error, "risk_features": [error / 2, 0.1]}


def row(roi, specimen, held, trained, cost):
    return dict(
        roi=roi, specimen=specimen, held=held, trained=trained, bse_cost=3, se_extra_cost=cost,
        bse_features=[4, 0.2, 0.04], estimates={"bse": endpoint(8), "dual": endpoint(3)},
    )


def test_acquisition_projection_excludes_reference_and_unacquired_scores():
    rows = [row("a", "A", "B", ["C"], 3), row("c", "C", "B", ["A"], 5)]
    gain, _ = fit_rules(rows, 10)
    original = acquisition_scores(gain, [acquisition_evidence(r) for r in rows])
    modified = copy.deepcopy(rows)
    for r in modified:
        r["estimates"]["dual"] = endpoint(99)
        r["reference_fraction"] = 0.99
    assert acquisition_scores(gain, [acquisition_evidence(r) for r in modified]) == original
    assert original["ridge_gain"] == {"a": 5, "c": 5}


def test_group_provenance_rejects_outer_specimen_in_crossfit_training():
    groups = {"A", "B", "C"}
    outer = [row(s, s, s, list(groups - {s}), 3) for s in sorted(groups)]
    inner = [
        row(s, s, held, list(groups - {held, s}), 3)
        for held in sorted(groups) for s in sorted(groups - {held})
    ]
    validate_folds(inner, outer)
    inner[0]["trained"].append(inner[0]["held"])
    with pytest.raises(ValueError, match="provenance"):
        validate_folds(inner, outer)


def test_hit_gain_treats_crossing_the_error_tolerance_as_an_event():
    rows = [row("a", "A", "B", ["C"], 3), row("c", "C", "B", ["A"], 5)]
    gain, _ = fit_rules(rows, 10, "hits")
    assert acquisition_scores(gain, [acquisition_evidence(r) for r in rows])[
        "ridge_gain"
    ] == {"a": 1, "c": 1}


def test_matching_respects_actual_dwell_and_rejection_retains_spent_cost():
    group = [row("a", "A", "A", ["B", "C"], 3),
             row("b", "A", "A", ["B", "C"], 5),
             row("c", "A", "A", ["B", "C"], 3)]
    plans = matched_plans(group, (group,), {"a"}, match_each_specimen=True)
    assert set(plans) == {frozenset({"a"}), frozenset({"c"})}
    all_report = evaluate(group, {"a"})
    selective = evaluate(group, {"a"}, {"b"})
    assert all_report["cost_total"] == selective["cost_total"] == 12
    assert selective["coverage"] == pytest.approx(1 / 3)
    assert random_summary(group, plans)["plans"] == 2
