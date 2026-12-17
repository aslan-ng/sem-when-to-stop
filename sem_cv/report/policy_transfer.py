"""Track B in hindsight: the new measurements of track A under B's saved decisions.

Reads saved tables of both tracks, fits nothing and imports neither track. Purchases and
deferrals stay exactly as B saved them, so this shows how much the measurement alone changes.
No acquisition rule or risk model is trained, and no decision sees a new prediction.
"""

from __future__ import annotations

import csv
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "reliable_sem" / "core.py").is_file())
SAVED_B = ROOT / "sem_policy" / "results" / "detector_policy"
NEW_A = ROOT / "sem_cv" / "results" / "ensembles" / "roi_results.csv"
DECISIONS = "3 refitted rules"  # B's decisions in detector_policy.py
SAVED_MEASUREMENT = "late_fusion/hard"  # what B measured after buying SE
LEGAL = ("random_1", "random_2", "random_3", "random_4")  # one SE view per dwell group
RULES = ("gain", "risk", "disagreement")
TOLERANCE_PP = 5.0


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["prediction"], row["reference"] = float(row["prediction"]), float(row["reference"])
        row["accepted"] = row["accepted"] == "True"
    return rows


def se_was_bought(row: dict) -> bool:
    return "se_low" in row["requested"].split(";")  # whole tokens: "bse_low" contains "se_low"


def measure(decisions: list[dict], areas: dict[str, float]) -> list[dict]:
    """B's decisions with another area wherever SE was bought. BSE-only regions stay as saved."""
    result = []
    for row in decisions:
        area = areas[row["roi"]] if se_was_bought(row) else row["prediction"]
        signed = 100 * (area - row["reference"])
        wrong = row["accepted"] and abs(signed) > TOLERANCE_PP
        result.append({**row, "prediction": area, "signed_pp": signed, "wrong": wrong})
    return result


def describe(rows: list[dict]) -> dict:
    """Metrics of the accepted regions, averaged within and then across specimens."""
    groups = defaultdict(list)
    for row in rows:
        if row["accepted"]:
            groups[row["specimen"]].append(row)
    errors = {s: mean(abs(r["signed_pp"]) for r in g) for s, g in sorted(groups.items())}
    accepted, wrong = sum(map(len, groups.values())), sum(r["wrong"] for r in rows)
    return {
        "mae_pp": mean(errors.values()),
        "mae_pp_by_specimen": errors,
        "bias_pp": mean(mean(r["signed_pp"] for r in g) for g in groups.values()),
        "accepted": accepted,
        "wrong_stops": wrong,
        "within_tolerance": accepted - wrong,
        "cost_us_per_px": mean(float(r["cost_us_per_px"]) for r in rows),
    }


def evaluate(decisions: list[dict], areas: dict[str, float]) -> dict:
    """All rules and the 64 matched purchase plans, at one coverage and with one measurement."""
    by_policy = defaultdict(list)
    for row in measure(decisions, areas):
        by_policy[row["policy"]].append(row)
    specimens = sorted({r["specimen"] for r in decisions})
    parts = {(p, s): [r for r in by_policy[p] if r["specimen"] == s] for p in LEGAL for s in specimens}
    plans = [
        describe([r for p, s in zip(plan, specimens) for r in parts[p, s]])
        for plan in itertools.product(LEGAL, repeat=len(specimens))
    ]
    errors, wrong = [p["mae_pp"] for p in plans], [p["wrong_stops"] for p in plans]
    by_specimen = [p["mae_pp_by_specimen"] for p in plans]
    random = {
        "plans": len(plans),
        "mean_mae_pp": mean(errors),
        "min_mae_pp": min(errors),
        "max_mae_pp": max(errors),
        "mean_mae_pp_by_specimen": {s: mean(p[s] for p in by_specimen) for s in specimens},
        "mean_bias_pp": mean(p["bias_pp"] for p in plans),
        "accepted": plans[0]["accepted"],
        "mean_wrong_stops": mean(wrong),
        "min_wrong_stops": min(wrong),
        "max_wrong_stops": max(wrong),
        "wrong_stop_distribution": {str(k): v for k, v in sorted(Counter(wrong).items())},
        "cost_us_per_px": mean(p["cost_us_per_px"] for p in plans),
    }
    policies = {p: describe(g) for p, g in by_policy.items() if p not in LEGAL}
    for rule in RULES:
        own = policies[rule]["mae_pp"]
        tied = sum(abs(e - own) < 1e-9 for e in errors)
        better = sum(e > own for e in errors if abs(e - own) >= 1e-9)
        policies[rule] |= {
            "against_random_pp": own - random["mean_mae_pp"],
            "plans_beaten": better,
            "plans_tied": tied,
            "plans_lost_to": len(errors) - better - tied,
        }
    return {"policies": policies, "random": random}


def check_saved(result: dict, saved: dict) -> None:
    """With B's own measurement, every number must equal the one that B saved."""
    for policy, ours in result["policies"].items():
        theirs = saved["policies"][policy]
        for key in ("mae_pp", "bias_pp", "accepted", "wrong_stops", "cost_us_per_px"):
            assert abs(ours[key] - theirs[key]) < 1e-9, (policy, key, ours[key], theirs[key])
    for key, value in saved["random_allocations"].items():
        own = result["random"]["plans" if key == "combinations" else key]
        assert abs(own - value) < 1e-9, (key, own, value)


def run(new_rows: Path = NEW_A, out: Path = HERE) -> dict:
    rows_b = [r for r in read(SAVED_B / "roi_results.csv") if r["comparison"] == DECISIONS]
    saved = json.loads((SAVED_B / "summary.json").read_text(encoding="utf-8"))
    endpoints = defaultdict(dict)
    reference = {r["roi"]: r["reference"] for r in rows_b}
    for row in read(new_rows):
        if se_was_bought(row) and row["requested"].split(";") == ["bse_low", "se_low"]:
            assert row["reference"] == reference[row["roi"]], "the tracks disagree on a reference"
            endpoints[row["policy"]][row["roi"]] = row["prediction"]
    assert all(a.keys() == reference.keys() for a in endpoints.values()), "regions differ"
    assert len(reference) == 12 and not se_was_bought({"requested": "bse_low"})
    for rule in RULES:
        full = [r for r in rows_b if r["policy"] == rule and r["coverage_target"] == "1.0"]
        assert sum(map(se_was_bought, full)) == 6, "a rule buys one SE view per matched pair"

    result = {}
    for name in (SAVED_MEASUREMENT, *(e for e in endpoints if e != SAVED_MEASUREMENT)):
        result[name] = {}
        for coverage in ("1.0", "0.75"):
            decisions = [r for r in rows_b if r["coverage_target"] == coverage]
            key = f"coverage_{100 * float(coverage):.0f}"
            entry = evaluate(decisions, endpoints[name])
            if name == SAVED_MEASUREMENT:
                check_saved(entry, saved["comparisons"][DECISIONS][key])
            result[name][key] = entry
    table = []
    for name, by_coverage in result.items():
        for key, entry in by_coverage.items():
            old = result[SAVED_MEASUREMENT][key]
            random = entry["random"]
            base = {"measurement": name, "coverage_pct": key.split("_")[1]}
            for policy, d in entry["policies"].items():
                change = d["mae_pp"] - old["policies"][policy]["mae_pp"]
                table.append({**base, "policy": policy, "mae_pp": d["mae_pp"], "change_pp": change,
                              **{k: d.get(k) for k in COLUMNS}})  # fmt: skip
            table.append({**base, "policy": "64 matched plans", "mae_pp": random["mean_mae_pp"],
                          "change_pp": random["mean_mae_pp"] - old["random"]["mean_mae_pp"],
                          "bias_pp": random["mean_bias_pp"], "accepted": random["accepted"],
                          "wrong_stops": random["mean_wrong_stops"],
                          "cost_us_per_px": random["cost_us_per_px"],
                          **{k: random[k] for k in SPREAD}})  # fmt: skip
    fields = ["measurement", "coverage_pct", "policy", "mae_pp", "change_pp", *COLUMNS, *SPREAD]
    with (out / "policy_transfer.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table)
    return result


COLUMNS = ("bias_pp", "accepted", "wrong_stops", "within_tolerance", "cost_us_per_px",
           "against_random_pp", "plans_beaten", "plans_tied", "plans_lost_to")  # fmt: skip
SPREAD = ("min_mae_pp", "max_mae_pp", "min_wrong_stops", "max_wrong_stops")

if __name__ == "__main__":
    for measurement, entry in run().items():
        full = entry["coverage_100"]
        rules = "  ".join(f"{r} {full['policies'][r]['mae_pp']:5.2f}" for r in RULES)
        print(f"{measurement:<32} random {full['random']['mean_mae_pp']:5.2f}  {rules}")
