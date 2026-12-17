"""Track B: which two of four held-out regions deserve an extra short-dwell SE view?

Small regressions fitted on out-of-fold training errors rank regions by predicted error
(Risk) or predicted improvement (Gain). Choices are locked before any SE view is bought
and held-out labels are opened only after every decision of the fold is final.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude, uniform_filter
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.dont_write_bytecode = True  # import the starter without writing caches beside it
from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset, Replay, iou, normalize  # noqa: E402

# Every setting here was fixed before any held-out label was scored.
SEED = 17
TOLERANCE_PP = 5.0
PIXELS_PER_ROI = 4096
STD_WINDOW = 9
FOREST = {
    "n_estimators": 24,
    "max_depth": 13,
    "min_samples_leaf": 10,
    "max_features": "sqrt",
}
RIDGE_ALPHA = 8
COVERAGES = (1.0, 0.75)
LOW, PAIRED = ("bse_low",), ("bse_low", "se_low")
POLICIES = ("low_only", "risk", "gain", "random", "paired_everywhere")
STANDARD_COSTS = {  # dwell µs per pixel on the standard 12-region subset
    "low_only": 0.4,
    "risk": 0.6,
    "gain": 0.6,
    "random": 0.6,
    "paired_everywhere": 0.8,
}


# ---------------------------------------------------------------------------
# Pixel estimator. Track A carries its own copy so neither track needs the other.
# ---------------------------------------------------------------------------
POOL = ThreadPoolExecutor(os.cpu_count() or 1)


@dataclass(frozen=True)
class Estimate:
    fraction: float
    mask: np.ndarray  # scores >= 0.5, used for IoU and the soft/hard gap only
    ambiguity: float  # mean 4p(1-p): an indicator, not a calibrated probability


FEATURES: dict[tuple, np.ndarray] = {}


def pixel_features(image: np.ndarray) -> np.ndarray:
    """Six features per pixel, shape (pixels, 6), computed once per image.

    Results are filed under the image's own content. Only a caller that already holds a
    view can look up its features, so a view that was never requested stays out of reach.
    """
    key = image.shape, hashlib.sha256(np.ascontiguousarray(image)).digest()
    if key not in FEATURES:
        FEATURES[key] = compute_features(image)
    return FEATURES[key]


def compute_features(image: np.ndarray) -> np.ndarray:
    """Six float32 features per pixel, from one acquired image and nothing else."""
    a = normalize(image)  # own 1st/99th percentiles; a constant image becomes zeros
    filters = (
        lambda: gaussian_filter(a, 1.5),
        lambda: gaussian_filter(a, 6),
        lambda: uniform_filter(a, STD_WINDOW),
        lambda: uniform_filter(a * a, STD_WINDOW),
        lambda: gaussian_gradient_magnitude(a, 1.5),
    )
    fine, coarse, mean, square, gradient = POOL.map(lambda run: run(), filters)
    local_std = np.sqrt(np.maximum(square - mean * mean, 0))
    columns = (a, fine, coarse, fine - coarse, local_std, gradient)
    features = np.empty((a.size, len(columns)), np.float32)
    for k, column in enumerate(columns):
        features[:, k] = column.ravel()
    features.flags.writeable = False  # shared by every later use of the same image
    return features


class TrainingPixels:
    """Uniform per-ROI pixel samples, computed once and stacked for training ROIs."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.order = {r["roi"]: k for k, r in enumerate(dataset.regions)}
        self.cache = {}

    def sample(self, roi: str, view: str | None = None) -> np.ndarray:
        """Sampled features of one view, or sampled binary labels without a view."""
        if (roi, view) not in self.cache:
            values = (
                self.dataset.label(roi).ravel()
                if view is None
                else pixel_features(self.dataset.image(roi, view))
            )
            rng = np.random.default_rng([SEED, self.order[roi]])  # same pixels per ROI
            picks = rng.choice(len(values), PIXELS_PER_ROI, replace=False)
            self.cache[roi, view] = values[picks]
        return self.cache[roi, view]

    def fit(self, regions: list[dict], views: tuple[str, ...]) -> ExtraTreesRegressor:
        rois = [r["roi"] for r in regions]
        x = np.vstack([np.hstack([self.sample(r, v) for v in views]) for r in rois])
        y = np.concatenate([self.sample(r) for r in rois]).astype(float)
        forest = ExtraTreesRegressor(**FOREST, random_state=SEED, n_jobs=-1)
        with warnings.catch_warnings():  # its threads can lose the global warning filters
            return forest.fit(x, y)


def predict(forest: ExtraTreesRegressor, images: list[np.ndarray]) -> Estimate:
    """Score every pixel of the registered views that were actually acquired."""
    x = np.hstack([pixel_features(image) for image in images])
    trees = forest.estimators_
    votes = POOL.map(lambda tree: tree.predict(x, check_input=False), trees)
    p = np.clip(sum(votes) / len(trees), 0, 1)  # summed in tree order: repeatable
    return Estimate(
        fraction=float(np.clip(p.mean(), 0, 1)),
        mask=(p >= 0.5).reshape(images[0].shape),
        ambiguity=float(np.mean(4 * p * (1 - p))),
    )


# ---------------------------------------------------------------------------
# Risk and gain regressions, fitted on training specimens only
# ---------------------------------------------------------------------------
def signals(estimate: Estimate) -> list[float]:
    """The two label-free inputs of every regression."""
    return [estimate.ambiguity, abs(estimate.fraction - float(estimate.mask.mean()))]


def out_of_fold_rows(
    dataset: Dataset, pixels: TrainingPixels, train: list[dict]
) -> list[dict]:
    """Train on one training specimen, measure errors on the other, then swap."""
    rows = []
    for specimen in sorted({r["specimen"] for r in train}):
        fit_on = [r for r in train if r["specimen"] != specimen]
        forests = {views: pixels.fit(fit_on, views) for views in (LOW, PAIRED)}
        for region in (r for r in train if r["specimen"] == specimen):
            roi = region["roi"]
            reference = float(dataset.label(roi).mean())
            row = {"specimen": specimen, "roi": roi}
            for name, views in (("low", LOW), ("paired", PAIRED)):
                estimate = predict(forests[views], [dataset.image(roi, v) for v in views])
                row[f"{name}_signals"] = signals(estimate)
                row[f"{name}_error_pp"] = 100 * abs(estimate.fraction - reference)
            row["gain_pp"] = row["low_error_pp"] - row["paired_error_pp"]  # >0: SE helped
            rows.append(row)
    return rows


def fit_regression(rows: list[dict], inputs: str, target: str):
    model = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
    return model.fit([r[inputs] for r in rows], [r[target] for r in rows])


def fit_models(rows: list[dict]) -> tuple:
    """Regressions for the initial error, the gain from buying SE and the updated error."""
    return (
        fit_regression(rows, "low_signals", "low_error_pp"),
        fit_regression(rows, "low_signals", "gain_pp"),
        fit_regression(rows, "paired_signals", "paired_error_pp"),
    )


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def ranked(scores: np.ndarray, among: list[int]) -> list[int]:
    """Highest score first; exact ties go to the earlier region of the fold."""
    return sorted(among, key=lambda i: (-scores[i], i))


def dwell_groups(regions: list[dict]) -> list[list[int]]:
    """Positions of the regions with the same SE dwell time. One SE view is bought in each."""
    dwell = [round(r["views"]["se_low"]["dwell_s"] * 1e6, 6) for r in regions]
    return [[i for i, d in enumerate(dwell) if d == value] for value in sorted(set(dwell))]


def advance_check(train: list[dict], oof: list[dict]) -> dict:
    """Replay the Gain policy on the training specimens, before the held-out one is opened.

    Regressions fitted on one training specimen decide for the other, both ways. Effects are
    MAE differences in pp against equally many random choices. Below 0, the rule helped.
    """
    region = {r["roi"]: r for r in train}
    n_deferred = round((1 - min(COVERAGES)) * len(train) / 2)
    purchase, deferral = {}, {}
    for specimen in sorted({r["specimen"] for r in oof}):
        initial, gain, updated = fit_models([r for r in oof if r["specimen"] != specimen])
        rows = [r for r in oof if r["specimen"] == specimen]
        groups = dwell_groups([region[r["roi"]] for r in rows])
        low, paired = (np.array([r[f"{n}_error_pp"] for r in rows]) for n in ("low", "paired"))
        scores = gain.predict([r["low_signals"] for r in rows])
        chosen = np.zeros(len(rows), bool)
        by_chance = np.zeros(len(rows))
        for group in groups:
            chosen[ranked(scores, group)[0]] = True
            by_chance[group] = 1 / len(group)
        error = np.where(chosen, paired, low)
        purchase[specimen] = float(np.mean(error - (low + by_chance * (paired - low))))
        risk = np.where(
            chosen,
            updated.predict([r["paired_signals"] for r in rows]),
            initial.predict([r["low_signals"] for r in rows]),
        )
        kept = ranked(risk, list(range(len(rows))))[n_deferred:]
        deferral[specimen] = float(error[kept].mean() - error.mean())
    return {
        "purchase_effect_pp": float(np.mean(list(purchase.values()))),
        "deferral_effect_pp": float(np.mean(list(deferral.values()))),
        "purchase_effect_pp_by_specimen": purchase,
        "deferral_effect_pp_by_specimen": deferral,
    }


def decide(
    dataset: Dataset, pixels: TrainingPixels, train: list[dict], test: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Freeze requests, estimates and deferrals of every policy without test labels."""
    oof = out_of_fold_rows(dataset, pixels, train)
    initial_model, gain_model, updated_model = fit_models(oof)
    forests = {views: pixels.fit(train, views) for views in (LOW, PAIRED)}

    everyone, groups = list(range(len(test))), dwell_groups(test)

    # Each rule sees only (initial error, gain) predicted from the low BSE views.
    rules = {
        "low_only": lambda error, gain: (),
        "paired_everywhere": lambda error, gain: tuple(everyone),
        "risk": lambda error, gain: tuple(ranked(error, g)[0] for g in groups),
        "gain": lambda error, gain: tuple(ranked(gain, g)[0] for g in groups),
    }
    for k, pair in enumerate(itertools.product(*groups), 1):
        rules[f"random_{k}"] = lambda error, gain, pair=pair: pair

    memo = {}

    def measure(replay: Replay, roi: str, views: tuple[str, ...]) -> Estimate:
        images = [replay.request(view).image for view in views]  # pay before any reuse
        if (roi, views) not in memo:
            memo[roi, views] = predict(forests[views], images)
        return memo[roi, views]

    records = []
    for policy, choose in rules.items():
        replays = [Replay(region, dataset.image) for region in test]  # own ledgers
        estimates = [measure(p, r["roi"], LOW) for p, r in zip(replays, test)]
        inputs = [signals(e) for e in estimates]
        initial, gain = initial_model.predict(inputs), gain_model.predict(inputs)
        chosen = choose(initial, gain)  # locked: no SE view has been requested yet
        risk = initial.copy()
        for i in chosen:
            estimates[i] = measure(replays[i], test[i]["roi"], PAIRED)
            risk[i] = updated_model.predict([signals(estimates[i])])[0]
        order = ranked(risk, everyone)
        for i, region in enumerate(test):
            records.append(
                {
                    "specimen": region["specimen"],
                    "roi": region["roi"],
                    "policy": policy,
                    "requested": ";".join(replays[i].requested),
                    "cost_proxy": float(replays[i].cost),
                    "cost_us_per_px": float(replays[i].cost / estimates[i].mask.size),
                    "prediction": estimates[i].fraction,
                    "uncertainty": estimates[i].ambiguity,
                    "soft_hard_gap": signals(estimates[i])[1],
                    "predicted_initial_error_pp": float(initial[i]),
                    "predicted_gain_pp": float(gain[i]),
                    "predicted_final_risk_pp": float(risk[i]),
                    "risk_rank": order.index(i),
                    "mask": estimates[i].mask,
                }
            )
    return records, oof


def score(dataset: Dataset, records: list[dict]) -> list[dict]:
    """Open held-out labels, now frozen decisions can be scored at each coverage."""
    truth = {roi: dataset.label(roi) for roi in {r["roi"] for r in records}}
    quality = {}
    rows = []
    for coverage in COVERAGES:
        for record in records:
            row, label = dict(record), truth[record["roi"]]
            mask, rank = row.pop("mask"), row.pop("risk_rank")
            if id(mask) not in quality:
                quality[id(mask)] = iou(mask, label)
            n_rois = sum(r["policy"] == row["policy"] for r in records)
            row["reference"] = float(label.mean())
            row["error_pp"] = 100 * abs(row["prediction"] - row["reference"])
            row["iou"] = quality[id(mask)]
            row["coverage_target"] = coverage
            row["accepted"] = rank >= round((1 - coverage) * n_rois)
            row["wrong_stop"] = row["accepted"] and row["error_pp"] > TOLERANCE_PP
            row["data"] = "synthetic" if dataset.synthetic else "real"
            rows.append(row)
    return rows


def run(dataset: Dataset) -> tuple[list[dict], list[dict]]:
    pixels, rows, folds = TrainingPixels(dataset), [], []
    for specimen, train, test in dataset.folds():
        records, oof = decide(dataset, pixels, train, test)
        bought = {
            policy: [
                r["roi"]
                for r in records
                if r["policy"] == policy and "se_low" in r["requested"].split(";")
            ]
            for policy in ("risk", "gain")
        }
        folds.append(
            {
                "held_out": specimen,
                "advance_check": advance_check(train, oof),  # held-out labels still closed
                "se_bought": bought,
                "out_of_fold": oof,
            }
        )
        rows += score(dataset, records)
    return rows, folds


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def macro_mean(rows: list[dict], key: str) -> float:
    """Average within each specimen, then across specimens."""
    specimens = sorted({r["specimen"] for r in rows})
    return float(
        np.mean([np.mean([r[key] for r in rows if r["specimen"] == s]) for s in specimens])
    )


def evaluate(rows: list[dict]) -> dict:
    """Starter metrics for one policy at one coverage, plus cost per pixel."""
    (entry,) = summarize([{**r, "policy": "all"} for r in rows], TOLERANCE_PP).values()
    return {**entry, "cost_us_per_px": macro_mean(rows, "cost_us_per_px")}


def average(items: list):
    """Element-wise mean of equally structured metric records."""
    first = items[0]
    if isinstance(first, dict):
        return {k: average([item[k] for item in items]) for k in first}
    if isinstance(first, list):
        return [average(list(group)) for group in zip(*items)]
    if isinstance(first, float):
        return float(np.mean(items))
    return first


def matched_random(rows: list[dict], gain_mae: float, coverage: float) -> list[dict]:
    """Score every cross-fold combination of matched purchases from cached outcomes."""
    specimens = sorted({r["specimen"] for r in rows})
    options = {
        s: sorted(
            {
                r["policy"]
                for r in rows
                if r["specimen"] == s and r["policy"].startswith("random_")
            }
        )
        for s in specimens
    }
    cached = {
        (s, policy): [r for r in rows if r["specimen"] == s and r["policy"] == policy]
        for s in specimens
        for policy in options[s]
    }
    table = []
    for number, choice in enumerate(itertools.product(*options.values()), 1):
        chosen = [r for key in zip(specimens, choice) for r in cached[key]]
        entry = evaluate(chosen)
        tied = np.isclose(gain_mae, entry["mae_pp"], rtol=0, atol=1e-9)
        table.append(
            {
                "combination": number,
                "coverage_target": coverage,
                "se_rois": ";".join(
                    r["roi"] for r in chosen if "se_low" in r["requested"].split(";")
                ),
                **{
                    k: entry[k]
                    for k in (
                        "cost_us_per_px",
                        "coverage",
                        "mae_pp",
                        "iou",
                        "wrong_stop_fraction_of_all",
                        "wrong_stop_fraction_of_accepted",
                    )
                },
                "gain_result": "ties"
                if tied
                else "beats"
                if gain_mae < entry["mae_pp"]
                else "loses",
                "data": chosen[0]["data"],
            }
        )
    return table


def deferral_control(rows: list[dict]) -> dict:
    """Compare one policy's deferrals with all equally sized deferrals of the same purchases.

    The mean over those alternatives is the expected result of deferring at random. It
    equals the full-coverage MAE, because every region is left out equally often.
    """
    effect, actual, options = {}, [], []
    for s in sorted({r["specimen"] for r in rows}):
        group = [r for r in rows if r["specimen"] == s]
        kept = [r["error_pp"] for r in group if r["accepted"]]
        choices = itertools.combinations([r["error_pp"] for r in group], len(kept))
        options.append([float(np.mean(c)) for c in choices])
        actual.append(float(np.mean(kept)))
        effect[s] = actual[-1] - float(np.mean(options[-1]))
    joint = np.array([np.mean(c) for c in itertools.product(*options)])
    mae = float(np.mean(actual))
    tied = np.isclose(joint, mae, rtol=0, atol=1e-9)
    return {
        "uniform_mae_pp": float(joint.mean()),
        "effect_pp": mae - float(joint.mean()),  # < 0: better than deferring at random
        "effect_pp_by_specimen": effect,
        "combinations": len(joint),
        "beats": int(np.sum(~tied & (joint > mae))),
        "ties": int(tied.sum()),
        "loses": int(np.sum(~tied & (joint < mae))),
    }


def deferral_controls(rows: list[dict]) -> dict:
    """Deferral control of every policy at each reduced coverage, random ones averaged."""
    controls = {}
    for coverage in (c for c in COVERAGES if c < 1):
        by_policy = {}
        for row in (r for r in rows if r["coverage_target"] == coverage):
            by_policy.setdefault(row["policy"], []).append(row)
        entry = {policy: deferral_control(group) for policy, group in by_policy.items()}
        shared = ("uniform_mae_pp", "effect_pp", "effect_pp_by_specimen")
        matched = [entry[p] for p in sorted(entry) if p.startswith("random_")]
        entry["random"] = average([{k: c[k] for k in shared} for c in matched])
        controls[f"coverage_{coverage:.0%}".rstrip("%")] = {p: entry[p] for p in POLICIES}
    return controls


def aggregate(rows: list[dict]) -> tuple[dict, dict, list[dict]]:
    metrics, distribution, table = {}, {}, []
    for coverage in COVERAGES:
        subset = [r for r in rows if r["coverage_target"] == coverage]
        by_policy = {}
        for row in subset:
            by_policy.setdefault(row["policy"], []).append(row)
        scored = {policy: evaluate(group) for policy, group in by_policy.items()}
        scored["random"] = average(
            [scored.pop(p) for p in sorted(by_policy) if p.startswith("random_")]
        )
        key = f"coverage_{coverage:.0%}".rstrip("%")
        metrics[key] = {policy: scored[policy] for policy in POLICIES}
        combos = matched_random(subset, scored["gain"]["mae_pp"], coverage)
        table += combos
        errors = np.array([c["mae_pp"] for c in combos])
        outcomes = [c["gain_result"] for c in combos]
        distribution[key] = {
            "combinations": len(combos),
            "mean_mae_pp": float(errors.mean()),
            "std_mae_pp": float(errors.std()),
            "min_mae_pp": float(errors.min()),
            "quartiles_mae_pp": [float(q) for q in np.percentile(errors, [25, 50, 75])],
            "max_mae_pp": float(errors.max()),
            "gain_mae_pp": scored["gain"]["mae_pp"],
            "gain_beats": outcomes.count("beats"),
            "gain_ties": outcomes.count("ties"),
            "gain_loses": outcomes.count("loses"),
        }
    return metrics, distribution, table


def standard_costs_verified(metrics: dict) -> bool:
    return all(
        np.isclose(entry[policy]["cost_us_per_px"], expected, rtol=0, atol=1e-9)
        for entry in metrics.values()
        for policy, expected in STANDARD_COSTS.items()
    )


def build_summary(
    dataset: Dataset, rows: list[dict], folds: list[dict], seconds: float
) -> tuple[dict, list[dict]]:
    metrics, distribution, table = aggregate(rows)
    summary = {
        "track": "sem_policy",
        "data": "synthetic" if dataset.synthetic else "real",
        "settings": {
            "seed": SEED,
            "tolerance_pp": TOLERANCE_PP,
            "pixels_per_roi": PIXELS_PER_ROI,
            "local_std_window_px": STD_WINDOW,
            "gaussian_sigmas_px": [1.5, 6],
            "gradient_sigma_px": 1.5,
            "mask_threshold": 0.5,
            "extra_trees": FOREST,
            "ridge_alpha": RIDGE_ALPHA,
            "regression_inputs": ["mean 4p(1-p)", "|soft - thresholded fraction|"],
            "coverages": COVERAGES,
        },
        "metrics": metrics,
        "matched_random": distribution,
        "deferral_control": deferral_controls(rows),
        "standard_costs_us_per_px": {
            "expected": STANDARD_COSTS,
            "verified": standard_costs_verified(metrics),
        },
        "folds": folds,
        "runtime_s": round(seconds, 1),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }
    return summary, table


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
def require_standard_input(dataset: Dataset) -> None:
    """Only the standard HCCI subset may produce outputs labeled as real data."""
    if dataset.synthetic:
        return
    specimens = [r["specimen"] for r in dataset.regions]
    if sorted(map(specimens.count, set(specimens))) != [4, 4, 4] or any(
        r["crop_yxhw"][2:] != [1024, 1024] or len(r["views"]) != 4 for r in dataset.regions
    ):
        raise SystemExit("Real data must be the 12-region HCCI subset with 1024 px crops")


def sha256(*paths: Path) -> str:
    """Hash of the files' contents in the given order, with text newlines normalized."""
    digest = hashlib.sha256()
    for path in paths:
        content = path.read_bytes()
        digest.update(content if path.suffix == ".npy" else content.replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def provenance(dataset: Dataset) -> dict:
    """Tie the outputs to the exact code and prepared arrays that produce them."""
    views = PAIRED  # BSE high and SE high are never used by this track
    rois = [r["roi"] for r in dataset.regions]
    arrays = [dataset.path / "images" / f"{roi}__{v}.npy" for roi in rois for v in views]
    arrays += [dataset.path / "labels" / f"{roi}.npy" for roi in rois]
    starter = HERE.parent / "src" / "reliable_sem"
    return {
        "source": "synthetic stand-in"
        if dataset.synthetic
        else "HCCI SEM dataset v1, DOI 10.5281/zenodo.21931379",
        "input_sha256": sha256(dataset.path / "index.json", *arrays),
        "run_py_sha256": sha256(Path(__file__).resolve()),
        "starter_sha256": sha256(starter / "core.py", starter / "benchmark.py"),
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def plot(summary: dict, table: list[dict], path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    style = {  # policy -> (label, colour, sideways nudge, label side)
        "low_only": ("BSE low only", muted, 0, "right"),
        "paired_everywhere": ("Both low views\neverywhere", muted, 0, "left"),
        "risk": ("Risk", "#f47230", -0.045, "right"),
        "gain": ("Gain", "#257de0", 0.045, "left"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5), dpi=160, sharey=True)
    jitter = np.random.default_rng(SEED).permutation(np.linspace(-0.016, 0.016, 64))
    for ax, coverage, (key, metrics) in zip(axes, COVERAGES, summary["metrics"].items()):
        errors = [c["mae_pp"] for c in table if c["coverage_target"] == coverage]
        centre = metrics["random"]["cost_us_per_px"]
        spread = centre + np.resize(jitter, len(errors))
        ax.plot(spread, errors, "o", ms=4, color="#b9b9b9", mec="white", mew=0.4)
        mean, versus = metrics["random"]["mae_pp"], summary["matched_random"][key]
        ax.plot([centre - 0.024, centre + 0.024], [mean, mean], color=ink, lw=2)
        ax.annotate(
            f"{len(errors)} matched random\nallocations, mean {mean:.1f}\n"
            f"Gain beats {versus['gain_beats']}, ties {versus['gain_ties']},"
            f" loses {versus['gain_loses']}",
            (centre, min(errors)),
            xytext=(0, -14),
            textcoords="offset points",
            ha="center",
            va="top",
            color=ink,
            fontsize=8.5,
        )
        for policy, (label, colour, nudge, side) in style.items():
            x, y = metrics[policy]["cost_us_per_px"] + nudge, metrics[policy]["mae_pp"]
            ax.plot(x, y, "o", ms=11, color=colour, mec="white", mew=2)
            ax.annotate(
                f"{label}\n{y:.1f}",
                (x, y),
                xytext=(10 if side == "left" else -10, 0),
                textcoords="offset points",
                ha=side,
                va="center",
                color=ink,
                fontsize=9,
            )
        deferred = "every region accepted" if coverage == 1 else "riskiest region deferred"
        ax.set_title(
            f"{coverage:.0%} coverage: {deferred}", loc="left", color=ink, fontsize=10.5
        )
        costs = sorted({round(m["cost_us_per_px"], 6) for m in metrics.values()})
        ax.set_xticks(costs, [f"{c:.1f}" for c in costs])
        ax.set_xlim(costs[0] - 0.17, costs[-1] + 0.2)
        ax.set_xlabel("Mean replay cost per region (dwell µs per pixel)", color=muted)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, length=0)
        for edge in ("top", "right", "left"):
            ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    axes[0].margins(y=0.12)
    axes[0].set_ylabel("Area-fraction MAE of accepted regions (pp)", color=muted)
    source = (
        "SYNTHETIC DATA, software check only"
        if summary["data"] == "synthetic"
        else "HCCI crops, 12 regions, one of three specimens held out at a time"
    )
    fig.suptitle(
        "Does choosing where to add a short SE view beat choosing at random?",
        x=0.012,
        ha="left",
        color=ink,
        fontsize=12.5,
    )
    note = f"{source}. Points at equal cost are nudged sideways."
    fig.text(0.012, 0.9, note, color=muted, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(rows: list[dict], table: list[dict], summary: dict, out: Path) -> None:
    if (out / "summary.json").exists():
        print(f"Replacing the earlier results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, out / "roi_results.csv")
    write_csv(table, out / "matched_random.csv")
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    plot(summary, table, out / "error_cost.png")


def report(summary: dict) -> None:
    for key, metrics in summary["metrics"].items():
        print(f"{key + ' (' + summary['data'] + ')':<24}MAE pp    IoU  us/px  wrong/all")
        for policy, m in metrics.items():
            print(
                f"  {policy:<22}{m['mae_pp']:6.2f} {m['iou']:6.3f}"
                f" {m['cost_us_per_px']:6.2f} {m['wrong_stop_fraction_of_all']:10.2f}"
            )
        d = summary["matched_random"][key]
        print(
            f"  Gain vs {d['combinations']} random allocations: beats {d['gain_beats']},"
            f" ties {d['gain_ties']}, loses {d['gain_loses']}"
        )
        for policy, c in summary["deferral_control"].get(key, {}).items():
            print(f"  {policy:<22}{c['effect_pp']:+6.2f} pp against deferring at random")
    print("Advance check on training specimens, pp against random choices (< 0 is better)")
    for fold in summary["folds"]:
        c = fold["advance_check"]
        print(
            f"  before {fold['held_out']:<15}purchase {c['purchase_effect_pp']:+6.2f}"
            f"  deferral {c['deferral_effect_pp']:+6.2f}"
        )
    verified = summary["standard_costs_us_per_px"]["verified"]
    print(f"Normalized costs 0.4 / 0.6 / 0.8 verified: {verified}")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
class Synthetic(Dataset):
    """Tiny in-memory stand-in (3 specimens, 12 regions) that logs every read."""

    def __init__(self, inverted_labels: str | None = None, size: int = 96):
        rng = np.random.default_rng(SEED)
        self.synthetic, self.regions, self.reads = True, [], []
        self.images, self.labels = {}, {}
        for s in range(3):
            for k, low in enumerate((3e-7, 3e-7, 5e-7, 5e-7)):
                roi, specimen = f"s{s}_r{k}", f"s{s}"
                field = gaussian_filter(rng.normal(size=(size, size)), 4)
                mask = field > np.quantile(field, 0.8 - 0.1 * s - 0.03 * k)
                dwell = {"bse_low": low, "se_low": low, "bse_high": 1e-5, "se_high": 1e-5}
                for view, seconds in dwell.items():
                    contrast = 50 if view.startswith("bse") else -35
                    noise = rng.normal(0, 45 if seconds < 1e-6 else 12, mask.shape)
                    pixels = 120 + contrast * mask + noise
                    self.images[roi, view] = np.clip(pixels, 0, 255).astype(np.uint8)
                self.labels[roi] = ~mask if specimen == inverted_labels else mask
                self.regions.append(
                    {
                        "roi": roi,
                        "specimen": specimen,
                        "crop_yxhw": [0, 0, size, size],
                        "views": {v: {"dwell_s": d} for v, d in dwell.items()},
                    }
                )

    def image(self, roi: str, view: str) -> np.ndarray:
        self.reads.append((roi, view))
        return self.images[roi, view]

    def label(self, roi: str) -> np.ndarray:
        self.reads.append((roi, "label"))
        return self.labels[roi]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"SELF-TEST FAILED: {message}")


def self_test() -> None:
    for specimen, train, test in Synthetic().folds():
        check(len(train) == 8 and len(test) == 4, "folds must be 8 train / 4 test ROIs")
        held_out = {r["roi"] for r in test}
        check(not held_out & {r["roi"] for r in train}, "a held-out ROI is in training")
        data = Synthetic()  # fresh data and caches, so every use shows up as a read
        records, oof = decide(data, TrainingPixels(data), train, test)
        check(not held_out & {r["roi"] for r in oof}, "a held-out ROI is out-of-fold")
        check(len({r["roi"] for r in oof}) == 8, "expected eight out-of-fold regions")
        reads = [view for roi, view in data.reads if roi in held_out]
        # Every policy buys its four low views first, then its locked SE views.
        bought = {"low_only": 0, "paired_everywhere": 4}
        order = dict.fromkeys(r["policy"] for r in records)
        expected = [["bse_low"] * 4 + ["se_low"] * bought.get(p, 2) for p in order]
        check(reads == sum(expected, []), "held-out reads differ from locked requests")
        altered = Synthetic(inverted_labels=specimen)
        again, _ = decide(altered, TrainingPixels(altered), train, test)
        keys = ("requested", "prediction", "predicted_final_risk_pp", "risk_rank")
        same = all(a[k] == b[k] for a, b in zip(records, again) for k in keys)
        check(same, "held-out labels changed a decision")
    print("ok  split isolation: held-out labels unread and irrelevant to decisions")

    data = Synthetic()
    rows, folds = run(data)
    summary, table = build_summary(data, rows, folds, 0.0)
    for row in rows:
        check(0 <= row["prediction"] <= 1, "prediction outside [0, 1]")
        check(0 <= row["uncertainty"] <= 1 and 0 <= row["iou"] <= 1, "bad indicator")
    print("ok  prediction, uncertainty and IoU ranges")

    dwell = {r["roi"]: r["views"]["bse_low"]["dwell_s"] * 1e6 for r in data.regions}
    for row in rows:
        views = row["requested"].split(";")
        check(views in (list(LOW), list(PAIRED)), "wrong request sequence")
        check(np.isclose(row["cost_us_per_px"], dwell[row["roi"]] * len(views)), "charge")
    replay = Replay(data.regions[0], data.image)
    first = replay.request("bse_low").accumulated_cost
    check(replay.request("bse_low").accumulated_cost == first, "a view was charged twice")
    print("ok  view charges: low always paid, distinct views charged once")

    for s in {r["specimen"] for r in rows}:
        for coverage in COVERAGES:
            group = [
                r for r in rows if r["specimen"] == s and r["coverage_target"] == coverage
            ]
            costs, purchases = {}, {}
            for row in group:
                costs[row["policy"]] = costs.get(row["policy"], 0) + row["cost_proxy"]
                if "se_low" in row["requested"].split(";"):
                    purchases.setdefault(row["policy"], []).append(dwell[row["roi"]])
            matched = [v for p, v in costs.items() if p not in ("low_only", "paired_everywhere")]
            check(len(matched) == 6 and np.allclose(matched, matched[0]), "unmatched cost")
            for policy in ("risk", "gain"):
                check(sorted(np.round(purchases[policy], 6)) == [0.3, 0.5], "dwell groups")
            for policy in costs:
                chosen = [r for r in group if r["policy"] == policy]
                accepted = [r["predicted_final_risk_pp"] for r in chosen if r["accepted"]]
                deferred = [r["predicted_final_risk_pp"] for r in chosen if not r["accepted"]]
                check(len(accepted) == 4 * coverage, "wrong number accepted")
                check(not deferred or min(deferred) >= max(accepted), "wrong deferral")
    check(summary["standard_costs_us_per_px"]["verified"], "costs are not 0.4 / 0.6 / 0.8")
    for key, entry in summary["matched_random"].items():
        check(entry["combinations"] == 64, "expected 64 matched combinations")
        check(entry["gain_ties"] >= 1, "Gain's own allocation is missing from random")
        mean = summary["metrics"][key]["random"]["mae_pp"]
        check(np.isclose(entry["mean_mae_pp"], mean), "random means disagree")
    check(len(table) == 128, "expected 64 combinations at two coverages")
    for policy, entry in summary["deferral_control"]["coverage_75"].items():
        full = summary["metrics"]["coverage_100"][policy]["mae_pp"]
        own = summary["metrics"]["coverage_75"][policy]["mae_pp"]
        check(np.isclose(entry["uniform_mae_pp"], full), "random deferral must be neutral")
        check(np.isclose(entry["effect_pp"], own - full), "wrong deferral effect")
        if policy != "random":
            counts = entry["beats"], entry["ties"], entry["loses"]
            check(sum(counts) == 64 and entry["ties"] >= 1, "expected 64 joint deferrals")
    print("ok  matched costs 0.4 / 0.6 / 0.8, coverage 100% / 75%, 64 random allocations")
    print("ok  deferral control: deferring at random equals full coverage on average")
    train, oof = [], []
    for s, sign in (("a", 1), ("b", 1), ("c", -1)):  # in c, the signal points the other way
        for k, low in enumerate((1.0, 9.0, 2.0, 8.0)):
            dwell = {"se_low": {"dwell_s": (0.3e-6, 0.3e-6, 0.5e-6, 0.5e-6)[k]}}
            train.append({"specimen": s, "roi": f"{s}{k}", "views": dwell})
            row = {"specimen": s, "roi": f"{s}{k}", "low_signals": [sign * low, 0.0]}
            row |= {"paired_signals": [0.0, 0.0], "low_error_pp": low, "paired_error_pp": 1.0}
            oof.append(row | {"gain_pp": low - 1})
    holds, reverses = (
        advance_check(*([r for r in rows if r["specimen"] in s] for rows in (train, oof)))
        for s in ("ab", "bc")
    )
    check(np.isclose(holds["purchase_effect_pp"], -1.75), "advance check of purchases")
    check(np.isclose(holds["deferral_effect_pp"], -0.25), "advance check of deferrals")
    check(np.isclose(reverses["purchase_effect_pp"], 1.75), "advance check, reversed relation")
    print("ok  advance check: known effects recovered, with the right sign")
    image = Synthetic().images["s0_r0", "bse_low"]
    check(pixel_features(image) is pixel_features(image.copy()), "features computed twice")
    altered = image.copy()
    altered[0, 0] ^= 255
    check(pixel_features(altered) is not pixel_features(image), "features of another image")
    print("ok  features: computed once per image, never taken from a different image")
    impostor = Synthetic()
    impostor.synthetic = False
    try:
        require_standard_input(impostor)
    except SystemExit:
        print("ok  provenance: a synthetic set posing as real data is refused")
    else:
        check(False, "a synthetic set was accepted as real data")
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="prepared dataset holding index.json")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if args.data is None or not (args.data / "index.json").is_file():
        parser.error("--data must be a prepared dataset with index.json (see README.md)")
    dataset = Dataset(args.data)
    require_standard_input(dataset)
    origin, start = provenance(dataset), time.perf_counter()
    rows, folds = run(dataset)
    summary, table = build_summary(dataset, rows, folds, time.perf_counter() - start)
    summary["provenance"] = origin
    export(rows, table, summary, args.out)
    report(summary)
    print(f"Wrote two CSV files, summary.json and error_cost.png to {args.out}")


if __name__ == "__main__":
    main()
