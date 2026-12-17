"""Track A: four fixed SEM acquisition plans for eutectic-carbide area fraction.

Every plan starts with the short-dwell BSE view and accepts every region. One specimen
is held out at a time; its labels are opened only after its predictions are final.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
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

# plan -> (views requested in order, views its estimator reads)
PLANS = {
    "training_mean": (("bse_low",), ()),
    "bse_low": (("bse_low",), ("bse_low",)),
    "bse_low_then_high": (("bse_low", "bse_high"), ("bse_high",)),
    "bse_low_plus_se_low": (("bse_low", "se_low"), ("bse_low", "se_low")),
}


# ---------------------------------------------------------------------------
# Pixel estimator. Track B carries its own copy so neither track needs the other.
# ---------------------------------------------------------------------------
POOL = ThreadPoolExecutor(os.cpu_count() or 1)


@dataclass(frozen=True)
class Estimate:
    fraction: float
    mask: np.ndarray  # scores >= 0.5, used for IoU only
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
# Experiment
# ---------------------------------------------------------------------------
def acquire_and_predict(
    dataset: Dataset, pixels: TrainingPixels, train: list[dict], test: list[dict]
) -> list[dict]:
    """Finish one fold's acquisitions and predictions without held-out labels."""
    training_mean = float(np.mean([dataset.label(r["roi"]).mean() for r in train]))
    forests = {views: pixels.fit(train, views) for _, views in PLANS.values() if views}
    records = []
    for policy, (requests, views) in PLANS.items():
        for region in test:
            replay = Replay(region, dataset.image)  # one ledger per plan and region
            images = {view: replay.request(view).image for view in requests}
            estimate = predict(forests[views], [images[v] for v in views]) if views else None
            records.append(
                {
                    "specimen": region["specimen"],
                    "roi": region["roi"],
                    "policy": policy,
                    "requested": ";".join(replay.requested),
                    "cost_proxy": float(replay.cost),
                    "cost_us_per_px": float(replay.cost / images["bse_low"].size),
                    "prediction": estimate.fraction if estimate else training_mean,
                    "uncertainty": estimate.ambiguity if estimate else None,
                    "mask": estimate.mask if estimate else None,
                }
            )
    return records


def score(dataset: Dataset, records: list[dict]) -> list[dict]:
    """Open held-out labels, now that every prediction of the fold is frozen."""
    truth = {roi: dataset.label(roi) for roi in {r["roi"] for r in records}}
    rows = []
    for record in records:
        row, label = dict(record), truth[record["roi"]]
        mask = row.pop("mask")
        row["reference"] = float(label.mean())
        row["error_pp"] = 100 * abs(row["prediction"] - row["reference"])
        row["signed_error_pp"] = 100 * (row["prediction"] - row["reference"])  # > 0: too high
        row["iou"] = None if mask is None else iou(mask, label)
        row["accepted"] = True
        row["wrong_stop"] = row["error_pp"] > TOLERANCE_PP
        row["data"] = "synthetic" if dataset.synthetic else "real"
        rows.append(row)
    return rows


def run(dataset: Dataset) -> list[dict]:
    pixels, rows = TrainingPixels(dataset), []
    for _, train, test in dataset.folds():
        rows += score(dataset, acquire_and_predict(dataset, pixels, train, test))
    return rows


def macro_mean(rows: list[dict], key: str) -> float | None:
    """Average within each specimen, then across specimens."""
    if any(r[key] is None for r in rows):
        return None
    specimens = sorted({r["specimen"] for r in rows})
    return float(
        np.mean([np.mean([r[key] for r in rows if r["specimen"] == s]) for s in specimens])
    )


def compare(rows: list[dict], new: str, old: str) -> dict:
    """Error of `new` minus error of `old` on the same regions; negative favours `new`."""
    error = {(r["policy"], r["roi"]): r["error_pp"] for r in rows}
    changes = [
        {"specimen": r["specimen"], "change": r["error_pp"] - error[old, r["roi"]]}
        for r in rows
        if r["policy"] == new
    ]
    return {
        "mae_change_pp": macro_mean(changes, "change"),
        "mae_change_pp_by_specimen": {
            s: macro_mean([c for c in changes if c["specimen"] == s], "change")
            for s in sorted({c["specimen"] for c in changes})
        },
        "rois_with_lower_error": sum(c["change"] < 0 for c in changes),
        "rois_with_higher_error": sum(c["change"] > 0 for c in changes),
    }


def build_summary(dataset: Dataset, rows: list[dict], seconds: float) -> dict:
    metrics = summarize(rows, TOLERANCE_PP)
    for policy, entry in metrics.items():
        group = [r for r in rows if r["policy"] == policy]
        entry["cost_us_per_px"] = macro_mean(group, "cost_us_per_px")
        entry["uncertainty_indicator"] = macro_mean(group, "uncertainty")
        entry["bias_pp"] = macro_mean(group, "signed_error_pp")
        entry["bias_pp_by_specimen"] = {
            s: macro_mean([r for r in group if r["specimen"] == s], "signed_error_pp")
            for s in sorted({r["specimen"] for r in group})
        }
    return {
        "track": "sem_cv",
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
            "plans": {p: {"requests": q, "inputs": v} for p, (q, v) in PLANS.items()},
        },
        "metrics": metrics,
        "comparisons": {
            "adding_se_low_vs_bse_low": compare(rows, "bse_low_plus_se_low", "bse_low"),
            "adding_se_low_vs_bse_high": compare(
                rows, "bse_low_plus_se_low", "bse_low_then_high"
            ),
        },
        "runtime_s": round(seconds, 1),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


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
    views = sorted({v for requests, _ in PLANS.values() for v in requests})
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
def plot(summary: dict, path: Path) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache" / "matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, blue = "#191919", "#666666", "#e4e4e4", "#257de0"
    metrics = summary["metrics"]
    fig, ax = plt.subplots(figsize=(8, 5), dpi=160)
    baseline = metrics["training_mean"]
    ax.axhline(baseline["mae_pp"], color=muted, lw=1.2, zorder=1)
    ax.annotate(
        f"Training mean, no image used: {baseline['mae_pp']:.1f} pp,"
        f" {baseline['coverage']:.0%} coverage, {baseline['cost_us_per_px']:.1f} µs/px",
        (0, baseline["mae_pp"]),
        xycoords=("axes fraction", "data"),
        xytext=(2, -4),
        textcoords="offset points",
        ha="left",
        va="top",
        color=muted,
        fontsize=8.5,
    )
    labels = {
        "bse_low": ("BSE low", "right"),
        "bse_low_plus_se_low": ("BSE low + SE low", "left"),
        "bse_low_then_high": ("BSE low, then BSE high", "right"),
    }
    for policy, (label, align) in labels.items():
        entry = metrics[policy]
        x, y = entry["cost_us_per_px"], entry["mae_pp"]
        above = y >= baseline["mae_pp"]  # keep labels off the training-mean line
        for marker, specimen in zip("^sD", entry["per_specimen"]):
            ax.plot(
                x,
                specimen["mae_pp"],
                marker,
                ms=6.5,
                mfc="white",
                mec=muted,
                ls="",
                zorder=2,
                label=specimen["specimen"] if policy == "bse_low" else None,
            )
        ax.plot(
            x,
            y,
            "o",
            ms=12,
            color=blue,
            mec="white",
            mew=2,
            ls="",
            zorder=3,
            label="Mean of the three specimens" if policy == "bse_low" else None,
        )
        ax.annotate(
            f"{label}\n{y:.1f} pp, {entry['coverage']:.0%} coverage",
            (x, y),
            xytext=(12 if align == "left" else -12, -3 if above else 3),
            textcoords="offset points",
            ha=align,
            va="bottom" if above else "top",
            color=ink,
            fontsize=9,
        )
    costs = sorted({metrics[p]["cost_us_per_px"] for p in labels})
    ax.set_xscale("log")
    ax.set_xlim(costs[0] / 3.6, costs[-1] * 1.8)
    ax.set_xticks(costs, [f"{c:.1f}" for c in costs])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Mean replay cost per region (dwell µs per pixel, log scale)", color=muted)
    ax.set_ylabel("Area-fraction MAE (percentage points)", color=muted)
    source = (
        "SYNTHETIC DATA, software check only"
        if summary["data"] == "synthetic"
        else "HCCI crops, 12 regions, one of three specimens held out at a time"
    )
    ax.set_title(
        "Carbide-fraction error against acquisition cost",
        loc="left",
        color=ink,
        fontsize=12,
        pad=44,
    )
    ax.text(0, 1.115, source, transform=ax.transAxes, color=muted, fontsize=9)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.0),
        ncols=4,
        frameon=False,
        fontsize=8.5,
        handletextpad=0.3,
        columnspacing=1.4,
        labelcolor=muted,
    )
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=muted, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export(rows: list[dict], summary: dict, out: Path) -> None:
    if (out / "summary.json").exists():
        print(f"Replacing the earlier results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "roi_results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    plot(summary, out / "error_cost.png")


def report(summary: dict) -> None:
    def show(value: float | None, spec: str) -> str:
        return "null" if value is None else format(value, spec)

    title = f"plan ({summary['data']} data)"
    print(f"{title:<26}MAE pp  bias pp    IoU  us/px  wrong/all")
    for policy in PLANS:
        m = summary["metrics"][policy]
        print(
            f"{policy:<26}{m['mae_pp']:6.2f} {m['bias_pp']:+8.2f} {show(m['iou'], '.3f'):>6}"
            f" {m['cost_us_per_px']:6.2f} {m['wrong_stop_fraction_of_all']:10.2f}"
        )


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
        frozen = acquire_and_predict(data, TrainingPixels(data), train, test)
        reads = [view for roi, view in data.reads if roi in held_out]
        check("label" not in reads, "a held-out label was read before scoring")
        requests = [v for views, _ in PLANS.values() for _ in test for v in views]
        check(sorted(reads) == sorted(requests), "held-out reads differ from requests")
        altered = Synthetic(inverted_labels=specimen)
        again = acquire_and_predict(altered, TrainingPixels(altered), train, test)
        same = all(a["prediction"] == b["prediction"] for a, b in zip(frozen, again))
        check(same, "held-out labels changed a prediction")
    print("ok  split isolation: held-out labels unread and irrelevant to predictions")

    rows = run(Synthetic())
    for row in rows:
        check(0 <= row["prediction"] <= 1, "prediction outside [0, 1]")
        check(row["error_pp"] == abs(row["signed_error_pp"]), "error signs disagree")
        if row["policy"] == "training_mean":
            check(row["iou"] is None and row["uncertainty"] is None, "mean needs nulls")
        else:
            check(0 <= row["uncertainty"] <= 1 and 0 <= row["iou"] <= 1, "bad indicator")
    print("ok  prediction, uncertainty and IoU ranges")

    dwell = {r["roi"]: {v: d["dwell_s"] for v, d in r["views"].items()} for r in Synthetic().regions}
    for row in rows:
        views = row["requested"].split(";")
        check(tuple(views) == PLANS[row["policy"]][0], "wrong request sequence")
        expected = sum(dwell[row["roi"]][v] for v in views) * 1e6
        check(np.isclose(row["cost_us_per_px"], expected), "wrong view charge")
        check(np.isclose(row["cost_proxy"], expected * 96 * 96), "wrong proxy cost")
    data = Synthetic()
    replay = Replay(data.regions[0], data.image)
    first = replay.request("bse_low").accumulated_cost
    check(replay.request("bse_low").accumulated_cost == first, "a view was charged twice")
    print("ok  view charges: low always paid, distinct views charged once")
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
    rows = run(dataset)
    summary = build_summary(dataset, rows, time.perf_counter() - start)
    summary["provenance"] = origin
    export(rows, summary, args.out)
    report(summary)
    print(f"Wrote roi_results.csv, summary.json and error_cost.png to {args.out}")


if __name__ == "__main__":
    main()
