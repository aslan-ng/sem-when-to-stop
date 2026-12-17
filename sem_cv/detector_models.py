"""Track A, experiment 1: separate pixel models for the BSE and the SE image, fused late.

Two model families are fitted per detector: the ExtraTrees of `run.py` and a multiscale random
forest. Their score maps are averaged with fixed weights. Every arm, weight and threshold was
fixed before scoring. Run `run.py` first: its saved plans serve as controls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
import warnings
from collections import defaultdict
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
from reliable_sem.benchmark import summarize  # noqa: E402
from reliable_sem.core import Dataset, Replay, normalize  # noqa: E402

SEED, TOLERANCE_PP = base.SEED, base.TOLERANCE_PP
SIGMAS = (1, 4, 16)
FOREST = {
    "n_estimators": 48,
    "max_depth": 14,
    "min_samples_leaf": 8,
    "max_features": "sqrt",
}
FOREST_PIXELS = 8192
CHUNK = 2**17  # pixels scored at once, which bounds the memory of the tree votes

BSE, SE = "bse_low", "se_low"
E_B, E_S, E_JOINT = ("E", (BSE,)), ("E", (SE,)), ("E", (BSE, SE))
F_B, F_S = ("F", (BSE,)), ("F", (SE,))

# arm -> weight of each fitted model in the arm's score map. Weights sum to 1.
ARMS = {
    "early_fusion": {E_JOINT: 1.0},
    "se_extratrees": {E_S: 1.0},
    "se_forest": {F_S: 1.0},
    "se_ensemble": {E_S: 0.5, F_S: 0.5},
    "equal_detectors": {E_B: 0.25, F_B: 0.25, E_S: 0.25, F_S: 0.25},
    "late_fusion": {E_B: 0.125, F_B: 0.125, E_S: 0.375, F_S: 0.375},
    "bse_ensemble": {E_B: 0.5, F_B: 0.5},
}
COMPONENTS = (E_JOINT, E_B, E_S, F_B, F_S)
REFERENCE, PRIMARY = "early_fusion/soft", "late_fusion/hard"
CONTROLS = ("training_mean", "bse_low", "bse_low_plus_se_low", "bse_low_then_high")

# question -> (new arm, old arm), compared at the same readout
ARM_QUESTIONS = {
    "SE alone instead of joined features": ("se_extratrees", "early_fusion"),
    "Multiscale forest instead of ExtraTrees, on SE": ("se_forest", "se_extratrees"),
    "Both families instead of ExtraTrees, on SE": ("se_ensemble", "se_extratrees"),
    "Both families instead of the forest, on SE": ("se_ensemble", "se_forest"),
    "25% BSE instead of 0%": ("late_fusion", "se_ensemble"),
    "25% BSE instead of 50%": ("late_fusion", "equal_detectors"),
    "25% BSE instead of 100%": ("late_fusion", "bse_ensemble"),
}


def arm_views(arm: str) -> tuple[str, ...]:
    """Views an arm requests and pays for, in order. BSE always comes first."""
    return (BSE, SE) if any(SE in views for _, views in ARMS[arm]) else (BSE,)


# ---------------------------------------------------------------------------
# Pixel models
# ---------------------------------------------------------------------------
def multiscale_features(image: np.ndarray) -> np.ndarray:
    """13 float32 features per pixel: the intensity, then four at each Gaussian scale."""
    a = normalize(image)  # own 1st/99th percentiles; a constant image becomes zeros

    def at_scale(sigma: float) -> tuple[np.ndarray, ...]:
        smooth = gaussian_filter(a, sigma)
        variance = gaussian_filter(a * a, sigma) - smooth * smooth
        return (
            smooth,
            a - smooth,
            np.sqrt(np.maximum(variance, 0)),
            np.hypot(sobel(smooth, axis=0), sobel(smooth, axis=1)),
        )

    columns = [a, *(c for group in base.POOL.map(at_scale, SIGMAS) for c in group)]
    features = np.empty((a.size, len(columns)), np.float32)
    for k, column in enumerate(columns):
        features[:, k] = column.ravel()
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
        if 1 not in model.classes_:  # no carbide pixel in the training sample
            return np.zeros(len(x))
        carbide = list(model.classes_).index(1)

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
    view can look them up, so a view that was never requested stays out of reach.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self.order = {r["roi"]: k for k, r in enumerate(dataset.regions)}
        self.features, self.samples = {}, {}
        self.seconds, self.models = defaultdict(float), {}

    @staticmethod
    def key(family: str, image: np.ndarray) -> tuple:
        return family, image.shape, hashlib.sha256(np.ascontiguousarray(image)).digest()

    def describe(self, family: str, view: str, image: np.ndarray) -> np.ndarray:
        key = self.key(family, image)
        if key not in self.features:
            start = time.perf_counter()
            self.features[key] = FAMILIES[family][0](image)
            self.seconds["features", family, view] += time.perf_counter() - start
        return self.features[key]

    def sample(self, family: str, roi: str, view: str | None = None) -> np.ndarray:
        """Sampled features of one training view, or sampled labels without a view."""
        if (family, roi, view) not in self.samples:
            values = (
                self.dataset.label(roi).ravel()
                if view is None
                else self.describe(family, view, self.dataset.image(roi, view))
            )
            rng = np.random.default_rng([SEED, self.order[roi]])  # same pixels in all views
            picks = rng.choice(len(values), FAMILIES[family][1], replace=False)
            self.samples[family, roi, view] = values[picks]
        return self.samples[family, roi, view]

    def fit(self, component: tuple, regions: list[dict]):
        family, views = component
        rois = [r["roi"] for r in regions]
        x = np.vstack([np.hstack([self.sample(family, r, v) for v in views]) for r in rois])
        y = np.concatenate([self.sample(family, r) for r in rois])
        y = y.astype(float if family == "E" else int)
        start = time.perf_counter()
        with warnings.catch_warnings():  # its threads can lose the global warning filters
            model = FAMILIES[family][2]().fit(x, y)
        self.seconds["fit", *component] += time.perf_counter() - start
        specimens = "+".join(sorted({r["specimen"] for r in regions}))
        self.models[f"{family} {'+'.join(views)} | {specimens}"] = fingerprint(model)
        return model

    def score_map(self, model, component: tuple, images: dict) -> np.ndarray:
        """Score every pixel of one region from the views that were actually acquired."""
        family, views = component
        parts = [self.describe(family, v, images[v]) for v in views]
        x = parts[0] if len(parts) == 1 else np.hstack(parts)
        start = time.perf_counter()
        score = score_pixels(model, x)
        self.seconds["predict", *component] += time.perf_counter() - start
        return score.reshape(images[views[0]].shape)

    def retire(self, regions: list[dict]) -> None:
        """After its held-out turn a region only serves training: keep samples, drop the rest."""
        for roi in (r["roi"] for r in regions):
            for view in (BSE, SE):
                image = self.dataset.image(roi, view)
                for family in FAMILIES:
                    self.sample(family, roi, view)
                    self.features.pop(self.key(family, image), None)


# ---------------------------------------------------------------------------
# Fusion and readouts
# ---------------------------------------------------------------------------
def fuse(maps: dict, weights: dict) -> tuple[np.ndarray, np.ndarray]:
    """Weighted score P, and the mask of its threshold-centered form M >= 0."""
    score = sum(w * maps[c] for c, w in weights.items())
    centered = sum(w * (maps[c] - 0.5) for c, w in weights.items())
    return score, centered >= 0


def read_areas(arm: str, score: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    soft, hard = float(np.clip(score.mean(), 0, 1)), float(mask.mean())
    areas = {"hard": hard, "soft": soft}
    if arm == "late_fusion":
        areas["half"] = 0.5 * hard + 0.5 * soft
    return areas


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def acquire_and_predict(
    dataset: Dataset, pixels: Pixels, train: list[dict], test: list[dict]
) -> tuple[list[dict], list[dict]]:
    """Finish one fold's acquisitions and predictions without held-out labels."""
    models = {c: pixels.fit(c, train) for c in COMPONENTS}
    records, areas = [], []
    for region in test:
        maps, ties = {}, 0
        for arm, weights in ARMS.items():
            replay = Replay(region, dataset.image)  # one ledger per arm and region
            images = {v: replay.request(v).image for v in arm_views(arm)}  # pay first
            for component in weights:
                if component not in maps:
                    maps[component] = pixels.score_map(models[component], component, images)
            score, mask = fuse(maps, weights)
            if arm == "late_fusion":
                ties = int(np.count_nonzero(mask != (score >= 0.5)))
            for readout, area in read_areas(arm, score, mask).items():
                records.append(
                    {
                        "specimen": region["specimen"],
                        "roi": region["roi"],
                        "policy": f"{arm}/{readout}",
                        "requested": ";".join(replay.requested),
                        "cost_proxy": float(replay.cost),
                        "cost_us_per_px": float(replay.cost / images[BSE].size),
                        "prediction": area,
                        "mask": mask if readout == "hard" else None,  # only it has an IoU
                    }
                )
        areas.append(
            {
                "roi": region["roi"],
                "centered_and_plain_threshold_differ_px": ties,
                **{
                    f"{family} {'+'.join(views)}": {
                        "soft": float(p.mean()),
                        "hard": float((p >= 0.5).mean()),
                    }
                    for (family, views), p in maps.items()
                },
            }
        )
    return records, areas


def run(dataset: Dataset) -> tuple[list[dict], list[dict], Pixels]:
    pixels, rows, areas = Pixels(dataset), [], []
    for _, train, test in dataset.folds():
        records, component_areas = acquire_and_predict(dataset, pixels, train, test)
        rows += base.score(dataset, records)  # opens held-out labels, predictions are frozen
        areas += component_areas
        pixels.retire(test)
    return rows, areas, pixels


def arm_seconds(seconds: dict, arm: str) -> float:
    """Wall-clock time of everything one arm needs, over all folds and regions."""
    parts = {(stage, *c) for c in ARMS[arm] for stage in ("fit", "predict")}
    parts |= {("features", family, view) for family, views in ARMS[arm] for view in views}
    return sum(seconds[part] for part in parts)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def describe_policy(rows: list[dict]) -> dict:
    (entry,) = summarize([{**r, "policy": "one"} for r in rows], TOLERANCE_PP).values()
    accepted = sum(r["accepted"] for r in rows)
    wrong = sum(r["wrong_stop"] for r in rows)
    return {
        **entry,
        "accepted": accepted,
        "wrong_stops": wrong,
        "within_tolerance": accepted - wrong,
        "cost_us_per_px": base.macro_mean(rows, "cost_us_per_px"),
        "bias_pp": base.macro_mean(rows, "signed_error_pp"),
        "bias_pp_by_specimen": {
            s: base.macro_mean([r for r in rows if r["specimen"] == s], "signed_error_pp")
            for s in sorted({r["specimen"] for r in rows})
        },
    }


def verdict(change: dict) -> str:
    """The rule fixed in advance: 1 pp on average, and a lower error in at least two specimens."""
    better = sum(v < 0 for v in change["mae_change_pp_by_specimen"].values())
    if change["mae_change_pp"] <= -1 and better >= 2:
        return "helped"
    return "hurt" if change["mae_change_pp"] >= 1 else "unclear"


def compare(rows: list[dict], new: str, old: str) -> dict:
    change = base.compare(rows, new, old)
    return {"new": new, "old": old, **change, "verdict": verdict(change)}


def build_summary(rows: list[dict]) -> dict:
    """Everything that follows from the saved region rows alone."""
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    metrics = {p: describe_policy([r for r in rows if r["policy"] == p]) for p in policies}
    old, new = metrics[REFERENCE], metrics[PRIMARY]
    change = compare(rows, PRIMARY, REFERENCE)
    return {
        "metrics": metrics,
        "primary_comparison": {
            **change,
            "mae_pp": {REFERENCE: old["mae_pp"], PRIMARY: new["mae_pp"]},
            "wrong_stops": {REFERENCE: old["wrong_stops"], PRIMARY: new["wrong_stops"]},
            "same_cost": old["cost_us_per_px"] == new["cost_us_per_px"],
            "criterion_met": change["mae_change_pp"] <= -1
            and new["wrong_stops"] <= old["wrong_stops"],
        },
        "mechanisms": {
            question: {
                readout: compare(rows, f"{a}/{readout}", f"{b}/{readout}")
                for readout in ("hard", "soft")
            }
            for question, (a, b) in ARM_QUESTIONS.items()
        },
        "readouts": {
            **{arm: compare(rows, f"{arm}/hard", f"{arm}/soft") for arm in ARMS},
            "late_fusion, half against soft": compare(rows, "late_fusion/half", "late_fusion/soft"),
            "late_fusion, half against hard": compare(rows, "late_fusion/half", "late_fusion/hard"),
        },
    }


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: Path) -> list[dict]:
    """CSV rows with their original types. Floats survive the round trip exactly."""

    def value(key: str, text: str):
        if key in ("specimen", "roi", "policy", "requested", "data", "source"):
            return text
        return None if text == "" else text == "True" if text in ("True", "False") else float(text)

    with path.open(newline="", encoding="utf-8") as stream:
        return [{k: value(k, t) for k, t in row.items()} for row in csv.DictReader(stream)]


def saved_controls(path: Path) -> list[dict]:
    """The four fixed plans of run.py as they were saved. Nothing is computed again."""
    rows = [r for r in read_rows(path) if r["policy"] in CONTROLS]
    base.check(len(rows) == 12 * len(CONTROLS), "the saved rows of run.py are incomplete")
    for row in rows:
        row.pop("uncertainty")
    return rows


def verify_reproduction(areas: list[dict], controls: list[dict]) -> dict:
    """ExtraTrees fitted here must give exactly the predictions that run.py saved."""
    saved = {(r["policy"], r["roi"]): r["prediction"] for r in controls}
    gap = {
        name: max(abs(a[component]["soft"] - saved[name, a["roi"]]) for a in areas)
        for name, component in (
            ("bse_low", "E bse_low"),
            ("bse_low_plus_se_low", "E bse_low+se_low"),
        )
    }
    base.check(not any(gap.values()), f"ExtraTrees differs from run.py, run it again: {gap}")
    return {"largest_difference_from_run_py": gap}


def provenance(data: Path, saved: Path) -> dict:
    index = json.loads((data / "index.json").read_text(encoding="utf-8"))
    rois = [r["roi"] for r in index["regions"]]
    arrays = [data / "images" / f"{roi}__{v}.npy" for roi in rois for v in (BSE, SE)]
    arrays += [data / "labels" / f"{roi}.npy" for roi in rois]
    return {
        "source": "HCCI SEM dataset v1, DOI 10.5281/zenodo.21931379",
        "input_sha256": base.sha256(data / "index.json", *arrays),
        "code_sha256": base.sha256(TRACK / "detector_models.py", TRACK / "run.py"),
        "starter_sha256": base.sha256(STARTER / "core.py", STARTER / "benchmark.py"),
        "reused_rows_sha256": base.sha256(saved),
    }


def settings() -> dict:
    def name(component):
        return f"{component[0]} {'+'.join(component[1])}"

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
        "arms": {a: {name(c): w for c, w in weights.items()} for a, weights in ARMS.items()},
        "requests": {a: arm_views(a) for a in ARMS},
    }


# ---------------------------------------------------------------------------
# Self-test on synthetic images
# ---------------------------------------------------------------------------
def self_test() -> None:
    check, rng = base.check, np.random.default_rng(SEED)

    image = base.Synthetic().images["s0_r0", BSE]
    features = multiscale_features(image)
    check(features.shape == (image.size, 13) and features.dtype == np.float32, "feature shape")
    for tricky in (image, np.full((96, 96), 7, np.uint8), np.eye(96, dtype=np.uint8) * 255):
        f = multiscale_features(tricky)
        check(np.isfinite(f).all() and (f[:, 3::4] >= 0).all(), "bad feature values")
        check(np.allclose(f[:, 1::4] + f[:, 2::4], f[:, :1], atol=1e-6), "wrong residual")
    check(not multiscale_features(np.full((96, 96), 7, np.uint8)).any(), "constant image")
    print("ok  13 finite float32 features, also for a constant image")

    x = features[:4000]
    y = (x[:, 0] > np.median(x[:, 0])).astype(int)
    forest = FAMILIES["F"][2]().fit(x, y)
    ours, direct = score_pixels(forest, features), forest.predict_proba(features)[:, 1]
    check(np.allclose(ours, direct, rtol=0, atol=1e-12), "wrong probability column")
    for only in (0, 1):
        single = FAMILIES["F"][2]().fit(x, np.full(len(x), only))
        check((score_pixels(single, features) == only).all(), "one-class training sample")
    print("ok  forest scores: right column, also when training holds a single class")

    maps = {c: rng.random((64, 64)) for c in COMPONENTS}
    b, s = (0.5 * maps[e] + 0.5 * maps[f] for e, f in ((E_B, F_B), (E_S, F_S)))
    m = 0.25 * (b - 0.5) + 0.75 * (s - 0.5)
    score, mask = fuse(maps, ARMS["late_fusion"])
    check(np.allclose(score, 0.25 * b + 0.75 * s, rtol=0, atol=1e-12), "wrong primary score")
    check((mask == (m >= 0))[np.abs(m) > 1e-12].all(), "wrong primary mask")
    for value, expected in ((0.5, 1.0), (np.nextafter(0.5, 0), 0.0), (0.0, 0.0), (1.0, 1.0)):
        flat = {c: np.full((8, 8), value) for c in COMPONENTS}
        for weights in ARMS.values():
            check(fuse(flat, weights)[1].mean() == expected, f"threshold at {value}")
    check(all(sum(w.values()) == 1 for w in ARMS.values()), "weights must sum to 1")
    areas = read_areas("late_fusion", score, mask)
    check(areas["half"] == (areas["hard"] + areas["soft"]) / 2, "wrong half readout")
    print("ok  fusion: weights 25/75, a centered score of exactly 0 counts as carbide")

    for specimen, train, test in base.Synthetic().folds():
        held_out = {r["roi"] for r in test}
        check(not held_out & {r["roi"] for r in train}, "a held-out region is in training")
        data = base.Synthetic()  # fresh data and caches, so every use shows up as a read
        frozen, _ = acquire_and_predict(data, Pixels(data), train, test)
        reads = [view for roi, view in data.reads if roi in held_out]
        check("label" not in reads, "a held-out label was read before scoring")
        requests = [v for arm in ARMS for _ in test for v in arm_views(arm)]
        check(sorted(reads) == sorted(requests), "held-out reads differ from requests")
        altered = base.Synthetic(inverted_labels=specimen)
        again, _ = acquire_and_predict(altered, Pixels(altered), train, test)
        same = all(a["prediction"] == b["prediction"] for a, b in zip(frozen, again))
        check(same, "held-out labels changed a prediction")
    print("ok  split isolation: held-out labels unread and irrelevant to predictions")

    rows, component_areas, pixels = run(base.Synthetic())
    twice, _, again = run(base.Synthetic())
    check(rows == twice and pixels.models == again.models, "two runs differ")
    check(not pixels.features, "full-resolution features were kept after their last use")
    run_rows = {(r["policy"], r["roi"]): r["prediction"] for r in base.run(base.Synthetic())}
    for a in component_areas:
        check(a["E bse_low"]["soft"] == run_rows["bse_low", a["roi"]], "BSE ExtraTrees changed")
    for row in rows:
        arm, readout = row["policy"].split("/")
        check(0 <= row["prediction"] <= 1, "area outside [0, 1]")
        check((row["iou"] is None) == (readout != "hard"), "only a mask has an IoU")
        check(tuple(row["requested"].split(";")) == arm_views(arm), "wrong request sequence")
        low = 0.3 if row["roi"][-1] in "01" else 0.5
        check(np.isclose(row["cost_us_per_px"], low * len(arm_views(arm))), "wrong charge")
        if row["policy"] == REFERENCE:
            check(row["prediction"] == run_rows["bse_low_plus_se_low", row["roi"]], "reference")
    data = base.Synthetic()
    replay = Replay(data.regions[0], data.image)
    first = replay.request(BSE).accumulated_cost
    check(replay.request(BSE).accumulated_cost == first, "a view was charged twice")
    print("ok  repeatable, ExtraTrees equal to run.py, right requests and charges, repeats free")

    for p in {r["policy"] for r in rows}:  # aggregate metrics against a direct calculation
        group = [r for r in rows if r["policy"] == p]
        direct = np.mean([np.mean([r["error_pp"] for r in group if r["specimen"] == s])
                          for s in ("s0", "s1", "s2")])  # fmt: skip
        entry = describe_policy(group)
        check(np.isclose(entry["mae_pp"], direct), "aggregate differs from its rows")
        check(entry["wrong_stops"] == sum(r["error_pp"] > 5 for r in group), "wrong stops")
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRACK / ".cache" / "processed")
    parser.add_argument("--saved", type=Path, default=TRACK / "results" / "roi_results.csv")
    parser.add_argument("--out", type=Path, default=TRACK / "results" / "detector_models")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    dataset = Dataset(args.data)
    base.require_standard_input(dataset)
    base.check(not dataset.synthetic, "the real run needs the real HCCI subset")
    origin, start = provenance(args.data, args.saved), time.perf_counter()
    rows, areas, pixels = run(dataset)
    elapsed = time.perf_counter() - start
    controls = saved_controls(args.saved)
    verified = verify_reproduction(areas, controls)
    rows = [{**r, "source": "detector_models.py"} for r in rows]
    rows += [{**r, "source": "run.py, saved"} for r in controls]
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(rows, args.out / "roi_results.csv")
    base.check(read_rows(args.out / "roi_results.csv") == rows, "the CSV lost information")
    summary = {
        "track": "sem_cv",
        "experiment": "separate detector models, late fusion",
        "status": "EXPERIMENTAL",
        "data": "real",
        "settings": settings(),
        **build_summary(rows),
        "component_areas": areas,
        "checks": verified,
        "runtime_s": round(elapsed, 1),
        "compute_s": {arm: round(arm_seconds(pixels.seconds, arm), 2) for arm in ARMS},
        "stage_seconds": {" ".join(map(str, k)): round(v, 2) for k, v in pixels.seconds.items()},
        "model_fingerprints": pixels.models,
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
    for policy, m in summary["metrics"].items():
        print(f"{policy:<24}{m['mae_pp']:6.2f} pp  {m['within_tolerance']:2d}/12")
    print(f"Wrote roi_results.csv and summary.json to {args.out} in {elapsed:.0f} s")


if __name__ == "__main__":
    main()
