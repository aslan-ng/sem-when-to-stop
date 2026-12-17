"""Track B, experiment: a better measurement after the purchase, with the same kind of rules.

Before the purchase a region is measured on BSE alone, as in `run.py`. After it, separate BSE and
SE models are fused late. The risk and gain regressions are fitted again on the new measurement,
and a third rule buys where two BSE models disagree. Every policy, weight and threshold was fixed
before scoring. Run `run.py` first: its saved decisions are replayed with the new measurement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.ndimage import gaussian_filter, sobel
from sklearn.ensemble import ExtraTreesRegressor, RandomForestClassifier

TRACK = Path(__file__).resolve().parent
STARTER = TRACK.parent / "src" / "reliable_sem"
sys.path[:0] = [str(TRACK), str(STARTER.parent)]
sys.dont_write_bytecode = True
import run as base  # noqa: E402
from reliable_sem.core import Dataset, Replay, normalize  # noqa: E402

SEED, TOLERANCE_PP = base.SEED, base.TOLERANCE_PP
FULL = base.COVERAGES[0]
SIGMAS = (1, 4, 16)
FOREST = {
    "n_estimators": 48,
    "max_depth": 14,
    "min_samples_leaf": 8,
    "max_features": "sqrt",
}
FOREST_PIXELS = 8192
CHUNK = 2**17  # pixels scored at once, which bounds the memory of the tree votes
MODEL_WEIGHT, BSE_WEIGHT, SE_WEIGHT = 0.5, 0.25, 0.75

BSE, SE = "bse_low", "se_low"
E_B, F_B, E_S, F_S = ("E", BSE), ("F", BSE), ("E", SE), ("F", SE)
COMPONENTS = (E_B, F_B, E_S, F_S)

RULES = ("risk", "gain", "disagreement")
LEGAL = ("random_1", "random_2", "random_3", "random_4")  # one SE view per dwell group
COSTS = {**base.STANDARD_COSTS, "disagreement": 0.6}
SAVED, REPLAYED, REFITTED = "1 run.py", "2 run.py decisions", "3 refitted rules"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"CHECK FAILED: {message}")


# ---------------------------------------------------------------------------
# Pixel models
# ---------------------------------------------------------------------------
def multiscale_features(image: np.ndarray) -> np.ndarray:
    """13 float32 features per pixel: the intensity, then four at each Gaussian scale."""
    a = normalize(image)  # own 1st/99th percentiles; a constant image becomes zeros

    def at_scale(sigma: float) -> tuple[np.ndarray, ...]:
        smooth = gaussian_filter(a, sigma)
        variance = gaussian_filter(a * a, sigma) - smooth * smooth
        gradient = np.hypot(sobel(smooth, axis=0), sobel(smooth, axis=1))
        return smooth, a - smooth, np.sqrt(np.maximum(variance, 0)), gradient

    features = np.empty((a.size, 1 + 4 * len(SIGMAS)), np.float32)
    features[:, 0] = a.ravel()
    for k, group in enumerate(base.POOL.map(at_scale, SIGMAS)):
        for j, column in enumerate(group):
            features[:, 1 + 4 * k + j] = column.ravel()
    features.flags.writeable = False  # shared by every later use of the same image
    return features


FAMILIES = {  # family -> (features, sampled pixels per region, new model)
    "E": (
        base.compute_features,
        base.PIXELS_PER_ROI,
        lambda: ExtraTreesRegressor(**base.FOREST, random_state=SEED, n_jobs=-1),
    ),
    "F": (
        multiscale_features,
        FOREST_PIXELS,
        lambda: RandomForestClassifier(**FOREST, random_state=SEED, n_jobs=-1),
    ),
}


def score_pixels(model, x: np.ndarray) -> np.ndarray:
    """Carbide score of every row, averaged over the trees in a fixed order."""
    if isinstance(model, RandomForestClassifier):
        classes = list(model.classes_)
        if 1 not in classes:  # no carbide pixel in the training sample
            return np.zeros(len(x))
        carbide = classes.index(1)

        def vote(tree, rows):
            return tree.predict_proba(rows, check_input=False)[:, carbide]
    else:

        def vote(tree, rows):
            return tree.predict(rows, check_input=False)

    trees, score = model.estimators_, np.empty(len(x))
    for start in range(0, len(x), CHUNK):
        rows = x[start : start + CHUNK]
        votes = base.POOL.map(lambda tree: vote(tree, rows), trees)
        score[start : start + CHUNK] = sum(votes) / len(trees)
    return np.clip(score, 0, 1)


def fingerprint(model) -> str:
    """Hash of every split and leaf of a fitted forest."""
    digest = hashlib.sha256()
    for tree in model.estimators_:
        for part in (tree.tree_.feature, tree.tree_.threshold, tree.tree_.value):
            digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()[:16]


class Pixels:
    """Features, training samples and model fits, each made once and timed.

    Features are filed under the image's own content. Only a caller that already holds a
    view can look them up, so a view that was never requested stays out of reach. They are
    kept during the run, because every region is measured again in each of the three folds.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.order = {r["roi"]: k for k, r in enumerate(dataset.regions)}
        self.features, self.samples = {}, {}
        self.models, self.uses = {}, defaultdict(list)
        self.seconds = defaultdict(float)

    def describe(self, family: str, image: np.ndarray) -> np.ndarray:
        key = family, image.shape, hashlib.sha256(np.ascontiguousarray(image)).digest()
        if key not in self.features:
            start = time.perf_counter()
            self.features[key] = FAMILIES[family][0](image)
            self.seconds[f"features {family}"] += time.perf_counter() - start
        return self.features[key]

    def sample(self, family: str, roi: str, view: str | None = None) -> np.ndarray:
        """Sampled features of one training view, or sampled labels without a view."""
        if (family, roi, view) not in self.samples:
            values = (
                self.dataset.label(roi).ravel()
                if view is None
                else self.describe(family, self.dataset.image(roi, view))
            )
            rng = np.random.default_rng([SEED, self.order[roi]])  # same pixels in all views
            picks = rng.choice(len(values), FAMILIES[family][1], replace=False)
            self.samples[family, roi, view] = values[picks]
        return self.samples[family, roi, view]

    def model(self, component: tuple[str, str], regions: list[dict], use: str):
        """One fit per detector, family and set of training specimens, with its uses logged."""
        family, view = component
        key = component, tuple(sorted({r["specimen"] for r in regions}))
        if key not in self.models:
            x = np.vstack([self.sample(family, r["roi"], view) for r in regions])
            y = np.concatenate([self.sample(family, r["roi"]) for r in regions])
            y = y.astype(float if family == "E" else int)
            start = time.perf_counter()
            with warnings.catch_warnings():  # its threads can lose the global warning filters
                self.models[key] = FAMILIES[family][2]().fit(x, y)
            self.seconds[f"fit {family}"] += time.perf_counter() - start
        self.uses[key].append(use)
        return self.models[key]

    def score_map(self, model, component: tuple[str, str], image: np.ndarray) -> np.ndarray:
        x = self.describe(component[0], image)
        start = time.perf_counter()
        score = score_pixels(model, x)
        self.seconds[f"predict {component[0]}"] += time.perf_counter() - start
        return score.reshape(image.shape)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Endpoint:
    area: float  # the reported carbide fraction
    signals: list[float]  # regression inputs, always from the raw score map
    mask: np.ndarray  # used for IoU only


def map_signals(score: np.ndarray) -> list[float]:
    """Ambiguity mean 4P(1 - P), and the gap between mean score and thresholded area."""
    soft = float(np.clip(score.mean(), 0, 1))
    return [float(np.mean(4 * score * (1 - score))), abs(soft - float((score >= 0.5).mean()))]


def before_purchase(e_b: np.ndarray) -> Endpoint:
    """The BSE endpoint of run.py, unchanged: ExtraTrees, mean score as area."""
    return Endpoint(float(np.clip(e_b.mean(), 0, 1)), map_signals(e_b), e_b >= 0.5)


def after_purchase(e_b, f_b, e_s, f_s) -> Endpoint:
    """Two detectors fused late, 25% BSE and 75% SE. The area is that of the mask M >= 0."""
    bse = MODEL_WEIGHT * e_b + (1 - MODEL_WEIGHT) * f_b
    se = MODEL_WEIGHT * e_s + (1 - MODEL_WEIGHT) * f_s
    mask = BSE_WEIGHT * (bse - 0.5) + SE_WEIGHT * (se - 0.5) >= 0
    return Endpoint(float(mask.mean()), map_signals(BSE_WEIGHT * bse + SE_WEIGHT * se), mask)


def disagreement_pp(e_b: np.ndarray, f_b: np.ndarray) -> float:
    """Difference between the areas that the two BSE models report, in percentage points."""
    return 100 * abs(float((e_b >= 0.5).mean()) - float((f_b >= 0.5).mean()))


# ---------------------------------------------------------------------------
# One fold: regressions on training specimens, then locked decisions
# ---------------------------------------------------------------------------
def out_of_fold_rows(
    dataset: Dataset, pixels: Pixels, held_out: str, train: list[dict]
) -> list[dict]:
    """Fit on one training specimen, measure the other with the new endpoint, then swap."""
    rows = []
    for specimen in sorted({r["specimen"] for r in train}):
        fit_on = [r for r in train if r["specimen"] != specimen]
        use = f"held out {held_out}, inner rows of {specimen}"
        models = {c: pixels.model(c, fit_on, use) for c in COMPONENTS}
        for region in (r for r in train if r["specimen"] == specimen):
            roi = region["roi"]
            reference = float(dataset.label(roi).mean())
            maps = [
                pixels.score_map(models[c], c, dataset.image(roi, c[1])) for c in COMPONENTS
            ]
            row = {"specimen": specimen, "roi": roi}
            ends = {"low": before_purchase(maps[0]), "paired": after_purchase(*maps)}
            for name, end in ends.items():  # "paired" is the key the regressions read
                row[f"{name}_signals"] = end.signals
                row[f"{name}_error_pp"] = 100 * abs(end.area - reference)
            row["gain_pp"] = row["low_error_pp"] - row["paired_error_pp"]  # >0: SE helped
            rows.append(row)
    return rows


def decide(
    dataset: Dataset, pixels: Pixels, held_out: str, train: list[dict], test: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Freeze requests, estimates and deferrals of every policy without test labels."""
    oof = out_of_fold_rows(dataset, pixels, held_out, train)
    initial_model, gain_model, updated_model = base.fit_models(oof)
    use = f"held out {held_out}, its own estimates"
    models = {c: pixels.model(c, train, use) for c in COMPONENTS}
    everyone, groups = list(range(len(test))), base.dwell_groups(test)

    def top(scores) -> tuple[int, ...]:
        return tuple(base.ranked(scores, group)[0] for group in groups)

    # Each rule sees only values that were computed from the low BSE views.
    rules = {
        "low_only": lambda error, gain, gap: (),
        "paired_everywhere": lambda error, gain, gap: tuple(everyone),
        "risk": lambda error, gain, gap: top(error),
        "gain": lambda error, gain, gap: top(gain),
        "disagreement": lambda error, gain, gap: top(gap),
    }
    for name, pair in zip(LEGAL, itertools.product(*groups), strict=True):
        rules[name] = lambda error, gain, gap, pair=pair: pair

    maps, ends = {}, {}

    def score_map(replay: Replay, roi: str, component: tuple[str, str]) -> np.ndarray:
        image = replay.request(component[1]).image  # pay before any reuse
        if (roi, component) not in maps:
            maps[roi, component] = pixels.score_map(models[component], component, image)
        return maps[roi, component]

    def measure(replay: Replay, roi: str, paired: bool) -> Endpoint:
        parts = [score_map(replay, roi, c) for c in (COMPONENTS if paired else (E_B,))]
        if (roi, paired) not in ends:
            ends[roi, paired] = (after_purchase if paired else before_purchase)(*parts)
        return ends[roi, paired]

    records = []
    for policy, choose in rules.items():
        replays = [Replay(region, dataset.image) for region in test]  # own ledgers
        estimates = [measure(p, r["roi"], False) for p, r in zip(replays, test)]
        gaps = [
            disagreement_pp(*(score_map(p, r["roi"], c) for c in (E_B, F_B)))
            for p, r in zip(replays, test)
        ]
        inputs = [e.signals for e in estimates]
        initial, gain = initial_model.predict(inputs), gain_model.predict(inputs)
        chosen = choose(initial, gain, gaps)  # locked: no SE view has been requested yet
        risk = initial.copy()
        for i in chosen:
            estimates[i] = measure(replays[i], test[i]["roi"], True)
            risk[i] = updated_model.predict([estimates[i].signals])[0]
        order = base.ranked(risk, everyone)
        for i, region in enumerate(test):
            records.append(
                {
                    "specimen": region["specimen"],
                    "roi": region["roi"],
                    "policy": policy,
                    "requested": ";".join(replays[i].requested),
                    "cost_proxy": float(replays[i].cost),
                    "cost_us_per_px": float(replays[i].cost / estimates[i].mask.size),
                    "prediction": estimates[i].area,
                    "uncertainty": estimates[i].signals[0],
                    "soft_hard_gap": estimates[i].signals[1],
                    "disagreement_pp": gaps[i],
                    "predicted_initial_error_pp": float(initial[i]),
                    "predicted_gain_pp": float(gain[i]),
                    "predicted_final_risk_pp": float(risk[i]),
                    "final_risk_rank": float(order.index(i) + 1),  # 1 is deferred first
                    "risk_rank": order.index(i),
                    "mask": estimates[i].mask,
                }
            )
    return records, oof


def bought(rows: list[dict]) -> list[str]:
    return [r["roi"] for r in rows if SE in r["requested"].split(";")]


def run(dataset: Dataset) -> tuple[list[dict], list[dict], Pixels]:
    pixels, rows, folds = Pixels(dataset), [], []
    for specimen, train, test in dataset.folds():
        records, oof = decide(dataset, pixels, specimen, train, test)
        by_policy = defaultdict(list)
        for record in sorted(records, key=lambda r: r["risk_rank"]):
            by_policy[record["policy"]].append(record)
        folds.append(
            {
                "held_out": specimen,
                "advance_check": base.advance_check(train, oof),  # held-out labels still closed
                "se_bought": {rule: sorted(bought(by_policy[rule])) for rule in RULES},
                "final_risk_order_by_allocation": {
                    name: {
                        "se_bought": sorted(bought(by_policy[name])),
                        "highest_risk_first": [r["roi"] for r in by_policy[name]],
                    }
                    for name in LEGAL
                },
                "out_of_fold": oof,
            }
        )
        scored = base.score(dataset, records)  # opens held-out labels, decisions are frozen
        for row in scored:
            row["signed_error_pp"] = 100 * (row["prediction"] - row["reference"])
        rows += scored
    return rows, folds, pixels


# ---------------------------------------------------------------------------
# Retrospective replay of the saved decisions of run.py
# ---------------------------------------------------------------------------
def under_saved_decisions(rows: list[dict], saved: list[dict]) -> list[dict]:
    """Saved purchases and deferrals with the new measurements. Runs after scoring only."""
    outcome = {
        (r["roi"], r["policy"] == "paired_everywhere"): r
        for r in rows
        if r["policy"] in ("low_only", "paired_everywhere") and r["coverage_target"] == FULL
    }
    replayed = []
    for old in saved:
        new = dict(outcome[old["roi"], SE in old["requested"].split(";")])
        require(new["requested"] == old["requested"], "the replay changed the requests")
        new |= {k: old[k] for k in ("policy", "coverage_target", "accepted")}
        new["wrong_stop"] = new["accepted"] and new["error_pp"] > TOLERANCE_PP
        for key in new:  # the new regressions took no part in these decisions
            if key.startswith("predicted_") or key == "final_risk_rank":
                new[key] = None
        replayed.append(new)
    return replayed


# ---------------------------------------------------------------------------
# Aggregation from saved region rows
# ---------------------------------------------------------------------------
def describe_policy(rows: list[dict]) -> dict:
    accepted = [r for r in rows if r["accepted"]]
    wrong = float(sum(r["wrong_stop"] for r in rows))
    return {
        **base.evaluate(rows),
        "accepted": float(len(accepted)),
        "wrong_stops": wrong,
        "within_tolerance": len(accepted) - wrong,
        "bias_pp": base.macro_mean(accepted, "signed_error_pp"),
        "bias_pp_by_specimen": {
            s: base.macro_mean([r for r in accepted if r["specimen"] == s], "signed_error_pp")
            for s in sorted({r["specimen"] for r in accepted})
        },
    }


def joint_allocations(by_policy: dict) -> list[list[dict]]:
    """All 64 combinations of one legal purchase pair per specimen, from cached outcomes."""
    specimens = sorted({r["specimen"] for r in by_policy[LEGAL[0]]})
    part = {
        (s, name): [r for r in by_policy[name] if r["specimen"] == s]
        for s in specimens
        for name in LEGAL
    }
    choices = itertools.product(LEGAL, repeat=len(specimens))
    return [[r for key in zip(specimens, choice) for r in part[key]] for choice in choices]


def clearly_lower(effect: float, parts: dict) -> bool:
    """The rule fixed in advance: at least 1 pp on average, and lower in at least two specimens."""
    return effect <= -1 and sum(v < 0 for v in parts.values()) >= 2


def difference(new: dict, old: dict) -> dict:
    """MAE of one policy record minus another, overall and per specimen."""
    a, b = ({p["specimen"]: p["mae_pp"] for p in e["per_specimen"]} for e in (new, old))
    return {"pp": new["mae_pp"] - old["mae_pp"], "by_specimen": {s: a[s] - b[s] for s in a}}


def against_random(own: dict, random: dict, errors: np.ndarray) -> dict:
    """One rule against its exact equal-budget control with the same measurement."""
    effect = difference(own, random)
    tied = np.isclose(errors, own["mae_pp"], rtol=0, atol=1e-9)
    return {
        "effect_pp": effect["pp"],  # < 0: better than buying at random
        "effect_pp_by_specimen": effect["by_specimen"],
        "beats": int(np.sum(~tied & (errors > own["mae_pp"]))),
        "ties": int(tied.sum()),
        "loses": int(np.sum(~tied & (errors < own["mae_pp"]))),
        "policy_skill": clearly_lower(effect["pp"], effect["by_specimen"]),
    }


def deferral_controls(by_policy: dict) -> dict:
    """Every policy's deferrals against random deferral with its purchases fixed."""
    controls = {p: base.deferral_control(group) for p, group in by_policy.items()}
    matched = [controls.pop(name) for name in LEGAL]
    shared = ("uniform_mae_pp", "effect_pp", "effect_pp_by_specimen")
    controls["random"] = base.average([{k: c[k] for k in shared} for c in matched])
    for c in controls.values():
        c["deferral_helps"] = clearly_lower(c["effect_pp"], c["effect_pp_by_specimen"])
    return controls


def aggregate(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Policies, the 64 joint allocations and both controls, for one kind of comparison."""
    result, table = {}, []
    for coverage in base.COVERAGES:
        by_policy = defaultdict(list)
        for row in (r for r in rows if r["coverage_target"] == coverage):
            by_policy[row["policy"]].append(row)
        scored = {policy: describe_policy(group) for policy, group in by_policy.items()}
        random = base.average([scored.pop(name) for name in LEGAL])
        groups = joint_allocations(by_policy)
        joint = [describe_policy(group) for group in groups]
        errors, wrong = (np.array([j[k] for j in joint]) for k in ("mae_pp", "wrong_stops"))
        entry = {
            "policies": {**scored, "random": random},
            "random_allocations": {
                "combinations": len(joint),
                "mean_mae_pp": float(errors.mean()),
                "min_mae_pp": float(errors.min()),
                "max_mae_pp": float(errors.max()),
                "mean_wrong_stops": float(wrong.mean()),
                "min_wrong_stops": float(wrong.min()),
                "max_wrong_stops": float(wrong.max()),
            },
            "rules_against_random": {
                rule: against_random(scored[rule], random, errors)
                for rule in RULES
                if rule in scored
            },
        }
        if coverage < 1:
            entry["deferral_against_random_deferral"] = deferral_controls(by_policy)
        result[f"coverage_{100 * coverage:.0f}"] = entry

        for number, (group, j) in enumerate(zip(groups, joint), 1):
            by_risk = sorted(group, key=lambda r: (r["specimen"], r.get("final_risk_rank") or 0))
            table.append(
                {
                    "combination": number,
                    "coverage_target": coverage,
                    "se_rois": ";".join(bought(group)),
                    "deferred_rois": ";".join(r["roi"] for r in group if not r["accepted"]),
                    "highest_final_risk_first": ";".join(r["roi"] for r in by_risk),
                    **{
                        k: j[k]
                        for k in (
                            "cost_us_per_px",
                            "coverage",
                            "mae_pp",
                            "bias_pp",
                            "iou",
                            "wrong_stops",
                            "wrong_stop_fraction_of_all",
                            "wrong_stop_fraction_of_accepted",
                        )
                    },
                }
            )
    return result, table


def build_summary(rows: list[dict], saved: list[dict]) -> tuple[dict, list[dict]]:
    """Everything that follows from the new region rows and the saved rows of run.py."""
    parts = {
        SAVED: saved,
        REPLAYED: [r for r in rows if r["comparison"] == REPLAYED],
        REFITTED: [r for r in rows if r["comparison"] == REFITTED],
    }
    results, tables = {}, {}
    for name, part in parts.items():
        results[name], tables[name] = aggregate(part)

    effects = {}
    for coverage in results[REFITTED]:
        one, two, three = (results[name][coverage]["policies"] for name in parts)
        effects[coverage] = {
            policy: {
                "mae_pp": [p[policy]["mae_pp"] for p in (one, two, three)],
                "wrong_stops": [p[policy]["wrong_stops"] for p in (one, two, three)],
                "measurement_effect": difference(two[policy], one[policy]),
                "refit_effect": difference(three[policy], two[policy]),
            }
            for policy in one
        }

    table = tables[REFITTED]
    for k, row in enumerate(table):
        same = all(t[k]["se_rois"] == row["se_rois"] for t in tables.values())
        require(same, "an allocation number means different purchases in two comparisons")
        own = results[REFITTED][f"coverage_{100 * row['coverage_target']:.0f}"]["policies"]
        for rule in RULES:
            gap = own[rule]["mae_pp"] - row["mae_pp"]
            row[f"{rule}_result"] = "ties" if abs(gap) < 1e-9 else "beats" if gap < 0 else "loses"
        row["run_py_mae_pp"] = tables[SAVED][k]["mae_pp"]
        row["run_py_wrong_stops"] = tables[SAVED][k]["wrong_stops"]
        row["mae_with_run_py_deferral_pp"] = tables[REPLAYED][k]["mae_pp"]

    old, new = (results[n]["coverage_100"]["policies"]["gain"] for n in (SAVED, REFITTED))
    change = difference(new, old)
    bound = {}
    for coverage in base.COVERAGES:
        part = [t for t in table if t["coverage_target"] == coverage]
        best = min(part, key=lambda t: t["mae_pp"])
        bound[f"coverage_{100 * coverage:.0f}"] = {
            "min_mae_pp": best["mae_pp"],
            "its_se_rois": best["se_rois"],
            "its_wrong_stops": best["wrong_stops"],
            "min_wrong_stops": min(t["wrong_stops"] for t in part),
            "run_py_min_mae_pp": min(t["run_py_mae_pp"] for t in part),
            "run_py_min_wrong_stops": min(t["run_py_wrong_stops"] for t in part),
        }
    return {
        "primary_comparison": {
            "policy": "gain",
            "cost_us_per_px": [old["cost_us_per_px"], new["cost_us_per_px"]],
            "mae_pp": [old["mae_pp"], new["mae_pp"]],
            "mae_change_pp": change["pp"],
            "mae_change_pp_by_specimen": change["by_specimen"],
            "wrong_stops": [old["wrong_stops"], new["wrong_stops"]],
            "criterion_met": new["mae_pp"] < old["mae_pp"],
            "tradeoff": new["mae_pp"] < old["mae_pp"]
            and new["wrong_stops"] > old["wrong_stops"],
        },
        "comparisons": results,
        "effects": effects,
        "retrospective_bound": {
            "note": "best of 64 allocations, chosen after scoring. No rule could have known it",
            **bound,
        },
    }, table


# ---------------------------------------------------------------------------
# Files and checks
# ---------------------------------------------------------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


TEXT = ("specimen", "roi", "policy", "requested", "data", "comparison")


def read_rows(path: Path) -> list[dict]:
    """CSV rows with their original types. Floats survive the round trip exactly."""

    def value(key: str, text: str):
        if key in TEXT:
            return text
        return None if text == "" else text == "True" if text in ("True", "False") else float(text)

    with path.open(newline="", encoding="utf-8") as stream:
        return [{k: value(k, t) for k, t in row.items()} for row in csv.DictReader(stream)]


def add_signs(rows: list[dict]) -> list[dict]:
    """run.py saved only absolute errors. The sign follows from its saved predictions."""
    return [{**r, "signed_error_pp": 100 * (r["prediction"] - r["reference"])} for r in rows]


def verify_reproduction(rows, folds, saved, saved_folds) -> dict:
    """The unchanged BSE endpoint must give exactly the values that run.py saved."""
    low = {r["roi"]: r for r in saved if r["policy"] == "low_only"}
    ours = [r for r in rows if r["policy"] == "low_only"]
    keys = ("prediction", "uncertainty", "soft_hard_gap", "error_pp")
    outer = max(abs(r[k] - low[r["roi"]][k]) for r in ours for k in keys)
    old = {(f["held_out"], r["roi"]): r for f in saved_folds for r in f["out_of_fold"]}
    inner = 0.0
    for fold in folds:
        for row in fold["out_of_fold"]:
            before = old[fold["held_out"], row["roi"]]
            new_values = (*row["low_signals"], row["low_error_pp"])
            old_values = (*before["low_signals"], before["low_error_pp"])
            inner = max(inner, *(abs(a - b) for a, b in zip(new_values, old_values)))
    key = "predicted_initial_error_pp"
    risk = max(abs(r[key] - low[r["roi"]][key]) for r in ours)
    require(outer == 0 and inner == 0 and risk < 1e-9, "the BSE endpoint differs from run.py")
    return {
        "largest_difference_of_bse_endpoint_from_run_py": outer,
        "largest_difference_of_inner_bse_rows_from_run_py": inner,
        "largest_difference_of_initial_risk_from_run_py_pp": risk,
    }


def verify_costs(results: dict) -> bool:
    return all(
        np.isclose(entry["policies"][policy]["cost_us_per_px"], cost, rtol=0, atol=1e-9)
        for entry in results.values()
        for policy, cost in COSTS.items()
        if policy in entry["policies"]
    )


def fit_log(pixels: Pixels) -> list[dict]:
    return [
        {
            "model": " ".join(component),
            "trained_on": list(specimens),
            "fingerprint": fingerprint(model),
            "used_for": pixels.uses[component, specimens],
        }
        for (component, specimens), model in pixels.models.items()
    ]


def provenance(data: Path, results: Path) -> dict:
    index = json.loads((data / "index.json").read_text(encoding="utf-8"))
    rois = [r["roi"] for r in index["regions"]]
    arrays = [data / "images" / f"{roi}__{v}.npy" for roi in rois for v in (BSE, SE)]
    arrays += [data / "labels" / f"{roi}.npy" for roi in rois]
    return {
        "source": "HCCI SEM dataset v1, DOI 10.5281/zenodo.21931379",
        "input_sha256": base.sha256(data / "index.json", *arrays),
        "code_sha256": base.sha256(TRACK / "detector_policy.py", TRACK / "run.py"),
        "starter_sha256": base.sha256(STARTER / "core.py", STARTER / "benchmark.py"),
        "reused_rows_sha256": base.sha256(results / "roi_results.csv"),
    }


def settings() -> dict:
    return {
        "seed": SEED,
        "tolerance_pp": TOLERANCE_PP,
        "mask_threshold": 0.5,
        "E": {"extra_trees": base.FOREST, "pixels_per_roi": base.PIXELS_PER_ROI, "features": 6},
        "F": {
            "random_forest_classifier": FOREST,
            "pixels_per_roi": FOREST_PIXELS,
            "features": 1 + 4 * len(SIGMAS),
            "sigmas_px": SIGMAS,
        },
        "endpoint_before_purchase": "mean(E_B)",
        "endpoint_after_purchase": "mean(0.25 (B - 0.5) + 0.75 (S - 0.5) >= 0)",
        "ridge_alpha": base.RIDGE_ALPHA,
        "regression_inputs": ["mean 4P(1-P)", "|mean(P) - mean(P >= 0.5)|"],
        "coverages": base.COVERAGES,
    }


# ---------------------------------------------------------------------------
# Self-test on synthetic images
# ---------------------------------------------------------------------------
def test_pixel_models() -> None:
    image = base.Synthetic().images["s0_r0", BSE]
    features = multiscale_features(image)
    require(features.shape == (image.size, 13), "feature shape")
    require(features.dtype == np.float32, "feature type")
    for tricky in (image, np.full((96, 96), 7, np.uint8), np.eye(96, dtype=np.uint8) * 255):
        f = multiscale_features(tricky)
        require(np.isfinite(f).all() and (f[:, 3::4] >= 0).all(), "bad feature values")
        require(np.allclose(f[:, 1::4] + f[:, 2::4], f[:, :1], atol=1e-6), "wrong residual")
    x = features[:4000]
    y = (x[:, 0] > np.median(x[:, 0])).astype(int)
    forest = FAMILIES["F"][2]().fit(x, y)
    ours, direct = score_pixels(forest, features), forest.predict_proba(features)[:, 1]
    require(np.allclose(ours, direct, rtol=0, atol=1e-12), "wrong probability column")
    for only in (0, 1):
        single = FAMILIES["F"][2]().fit(x, np.full(len(x), only))
        require((score_pixels(single, features) == only).all(), "one-class training sample")
    print("ok  13 finite features, right score column, one-class training sample")


def test_endpoints() -> None:
    rng = np.random.default_rng(SEED)
    e_b, f_b, e_s, f_s = (rng.random((64, 64)) for _ in range(4))
    p = 0.25 * (e_b + f_b) / 2 + 0.75 * (e_s + f_s) / 2
    end, sure = after_purchase(e_b, f_b, e_s, f_s), np.abs(p - 0.5) > 1e-12
    require((end.mask == (p >= 0.5))[sure].all(), "wrong mask")
    require(end.area == end.mask.mean(), "the area must be that of the mask")
    require(np.isclose(end.signals[0], np.mean(4 * p * (1 - p))), "wrong ambiguity")
    half = np.full((2, 2), 0.5)
    require(after_purchase(half, half, half, half).area == 1, "0.5 counts as carbide")
    known = np.array([[0.4, 0.6], [0.9, 0.9]])  # mean 0.70, thresholded 0.75
    end = after_purchase(known, known, known, known)
    require(np.isclose(end.area, 0.75) and np.isclose(end.signals[1], 0.05), "score gap")
    require(np.isclose(disagreement_pp(known, 1 - known), 50), "wrong disagreement")
    print("ok  endpoint: 25/75 fusion, hard area, signals from the raw score map")


def test_isolation() -> None:
    for specimen, train, test in base.Synthetic().folds():
        held_out = {r["roi"] for r in test}
        data = base.Synthetic()  # fresh data and caches, so every use shows up as a read
        pixels = Pixels(data)
        records, oof = decide(data, pixels, specimen, train, test)
        require(len({r["roi"] for r in oof} - held_out) == 8, "eight out-of-fold regions")
        leaky = any(specimen in trained_on for _, trained_on in pixels.models)
        require(not leaky, "a model was trained on the held-out specimen")
        reads = [view for roi, view in data.reads if roi in held_out]
        # Every policy buys its four low views first, then its locked SE views.
        buys = {"low_only": 0, "paired_everywhere": 4}
        order = dict.fromkeys(r["policy"] for r in records)
        expected = [[BSE] * 4 + [SE] * buys.get(name, 2) for name in order]
        require(reads == sum(expected, []), "held-out reads differ from locked requests")
        altered = base.Synthetic(inverted_labels=specimen)
        again, _ = decide(altered, Pixels(altered), specimen, train, test)
        keys = ("requested", "prediction", "predicted_final_risk_pp", "risk_rank")
        same = all(a[k] == b[k] for a, b in zip(records, again) for k in keys)
        require(same, "held-out labels changed a decision")
    print("ok  split isolation: labels unread, no SE read before its purchase")


def test_fits(rows: list[dict], pixels: Pixels) -> None:
    twice, _, again = run(base.Synthetic())
    log = fit_log(pixels)
    require(rows == twice and log == fit_log(again), "two runs differ")
    require(len(log) == 24, "expected 24 fits")
    for fit in log:
        uses = 2 if len(fit["trained_on"]) == 1 else 1
        require(len(fit["used_for"]) == uses, "unexpected reuse of a fit")
        for use in fit["used_for"]:
            held_out, purpose = use.removeprefix("held out ").split(", ")
            require(held_out not in fit["trained_on"], "a fit saw its held-out specimen")
            scored = purpose.removeprefix("inner rows of ")
            require(scored not in fit["trained_on"], "a fit scored its own training data")
    print("ok  repeatable; 24 fits, single-specimen fits used twice, never on their own data")


def test_saved_decisions(rows, folds) -> tuple[dict, list[dict]]:
    old_rows, old_folds = base.run(base.Synthetic())
    verify_reproduction(rows, folds, old_rows, old_folds)
    saved = add_signs(old_rows)
    replayed = under_saved_decisions(rows, saved)
    for old, new in zip(saved, replayed, strict=True):
        require(new["accepted"] == old["accepted"], "the replay changed a deferral")
        require(new["cost_us_per_px"] == old["cost_us_per_px"], "the replay changed a cost")
        if SE not in old["requested"]:
            require(new["error_pp"] == old["error_pp"], "an unpurchased region changed")
    tagged = [{**r, "comparison": REFITTED} for r in rows]
    tagged += [{**r, "comparison": REPLAYED} for r in replayed]
    summary, table = build_summary(tagged, saved)
    metrics, distribution, _ = base.aggregate(old_rows)
    for coverage, entry in summary["comparisons"][SAVED].items():
        for policy, m in metrics[coverage].items():
            ours = entry["policies"][policy]["mae_pp"]
            require(np.isclose(ours, m["mae_pp"]), "aggregate differs from run.py")
        ours, theirs = entry["random_allocations"], distribution[coverage]
        for key in ("mean_mae_pp", "min_mae_pp", "max_mae_pp"):
            require(np.isclose(ours[key], theirs[key]), "random allocations differ from run.py")
        for key in ("beats", "ties", "loses"):
            own = entry["rules_against_random"]["gain"][key]
            require(own == theirs[f"gain_{key}"], "wins, ties and losses differ")
    print("ok  BSE endpoint and aggregates equal to run.py, saved decisions replayed unchanged")
    return summary, table


def test_policies(rows: list[dict], summary: dict, table: list[dict]) -> None:
    data = base.Synthetic()
    dwell = {r["roi"]: r["views"][SE]["dwell_s"] for r in data.regions}
    require(len(table) == 128, "expected 64 joint allocations at two coverages")
    require(all(verify_costs(r) for r in summary["comparisons"].values()), "0.4 / 0.6 / 0.8")
    for coverage, s in itertools.product(base.COVERAGES, ("s0", "s1", "s2")):
        group = [r for r in rows if r["specimen"] == s and r["coverage_target"] == coverage]
        pairs = set()
        for policy in dict.fromkeys(r["policy"] for r in group):
            part = [r for r in group if r["policy"] == policy]
            kept = [r["predicted_final_risk_pp"] for r in part if r["accepted"]]
            deferred = [r["predicted_final_risk_pp"] for r in part if not r["accepted"]]
            require(len(deferred) == round(4 * (1 - coverage)), "one deferral at 75%")
            require(not deferred or min(deferred) >= max(kept), "wrong deferral")
            if policy not in ("low_only", "paired_everywhere"):
                require(sorted(dwell[r] for r in bought(part)) == [3e-7, 5e-7], "groups")
            if policy in LEGAL:
                pairs.add(tuple(bought(part)))
        require(len(pairs) == 4, "expected four legal allocations per specimen")
    gaps = {r["roi"]: (r["specimen"], r["disagreement_pp"]) for r in rows}
    for roi in {x for r in rows if r["policy"] == "disagreement" for x in bought([r])}:
        rivals = [g for other, (s, g) in gaps.items()
                  if s == gaps[roi][0] and dwell[other] == dwell[roi]]  # fmt: skip
        require(gaps[roi][1] == max(rivals), "disagreement bought the wrong region")
    refitted = summary["comparisons"][REFITTED]
    for policy, c in refitted["coverage_75"]["deferral_against_random_deferral"].items():
        full = refitted["coverage_100"]["policies"][policy]["mae_pp"]
        require(np.isclose(c["uniform_mae_pp"], full), "random deferral must be neutral")
    replay = Replay(data.regions[0], data.image)
    first = replay.request(BSE).accumulated_cost
    require(replay.request(BSE).accumulated_cost == first, "a view was charged twice")
    print("ok  4 and 64 allocations, matched costs, one deferral per specimen, repeats free")


def self_test() -> None:
    test_pixel_models()
    test_endpoints()
    test_isolation()
    rows, folds, pixels = run(base.Synthetic())
    test_fits(rows, pixels)
    test_policies(rows, *test_saved_decisions(rows, folds))
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRACK / ".cache" / "processed")
    parser.add_argument("--saved", type=Path, default=TRACK / "results", help="run.py results")
    parser.add_argument("--out", type=Path, default=TRACK / "results" / "detector_policy")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    dataset = Dataset(args.data)
    base.require_standard_input(dataset)
    require(not dataset.synthetic, "the real run needs the real HCCI subset")
    origin, start = provenance(args.data, args.saved), time.perf_counter()
    rows, folds, pixels = run(dataset)
    elapsed = time.perf_counter() - start
    # The saved errors of run.py are opened only now, after every decision and score of this run.
    saved = add_signs(read_rows(args.saved / "roi_results.csv"))
    old = json.loads((args.saved / "summary.json").read_text(encoding="utf-8"))
    verified = verify_reproduction(rows, folds, saved, old["folds"])
    tagged = [{**r, "comparison": REFITTED} for r in rows]
    tagged += [{**r, "comparison": REPLAYED} for r in under_saved_decisions(rows, saved)]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(tagged, args.out / "roi_results.csv")
    require(read_rows(args.out / "roi_results.csv") == tagged, "the CSV lost information")
    built, table = build_summary(tagged, saved)
    write_csv(table, args.out / "matched_random.csv")
    for coverage, entry in built["comparisons"][SAVED].items():
        for policy, m in old["metrics"][coverage].items():
            gap = abs(entry["policies"][policy]["mae_pp"] - m["mae_pp"])
            require(gap < 1e-9, "saved rows and summary of run.py disagree")
    costs = {name: verify_costs(entry) for name, entry in built["comparisons"].items()}
    require(all(costs.values()), "costs are not 0.4 / 0.6 / 0.8")
    summary = {
        "track": "sem_policy",
        "experiment": "new measurement after the purchase",
        "status": "EXPERIMENTAL",
        "data": "real",
        "settings": settings(),
        **built,
        "folds": folds,
        "fits": fit_log(pixels),
        "checks": {**verified, "standard_costs": costs},
        "runtime_s": round(elapsed, 1),
        "stage_seconds": {k: round(v, 2) for k, v in pixels.seconds.items()},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "provenance": origin,
    }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(f"{'MAE in pp':<33}", *(f"{name:>18}" for name in (SAVED, REPLAYED, REFITTED)))
    for coverage, effects in built["effects"].items():
        for policy, e in effects.items():
            print(f"{coverage:<13}{policy:<20}", *(f"{v:18.2f}" for v in e["mae_pp"]))
        new = built["comparisons"][REFITTED][coverage]["policies"]["disagreement"]["mae_pp"]
        print(f"{coverage:<13}{'disagreement':<20}", *(f"{'-':>18}",) * 2, f"{new:18.2f}")
    print(f"Wrote two CSV files and summary.json to {args.out} in {elapsed:.0f} s")


if __name__ == "__main__":
    main()
