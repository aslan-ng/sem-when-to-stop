"""Image-only predictors, group splits, and a label-free replay interface."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.ndimage import gaussian_filter


def normalize(image):
    a = np.asarray(image, dtype=float)
    low, high = np.percentile(a, [1, 99])
    return np.clip((a - low) / max(high - low, 1e-6), 0, 1)


def otsu(image):
    counts, edges = np.histogram(image, bins=128, range=(0, 1))
    centers = (edges[1:] + edges[:-1]) / 2
    p = counts / counts.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p * centers)
    between = (mu[-1] * w - mu) ** 2 / np.maximum(w * (1 - w), 1e-12)
    return float(centers[np.argmax(between)])


def iou(prediction, truth):
    union = np.count_nonzero(prediction | truth)
    return float(np.count_nonzero(prediction & truth) / union) if union else 1.0


@dataclass(frozen=True)
class Prediction:
    mask: np.ndarray
    fraction: float
    features: tuple[float, float, float]


class ThresholdModel:
    """Per-view polarity/threshold chosen on training ROIs, equally weighted by ROI."""

    def __init__(self, method="fitted"):
        if method not in ("fitted", "otsu"):
            raise ValueError("Unknown threshold method")
        self.method = method
        self.parameters = {}
        self.training_specimens = set()

    def fit(self, regions, images, labels):
        self.training_specimens = {r["specimen"] for r in regions}
        for view in ("bse_low", "bse_high", "se_low", "se_high"):
            pairs = [
                (normalize(images(r["roi"], view)), labels(r["roi"])) for r in regions
            ]
            thresholds = [None] if self.method == "otsu" else np.linspace(0.1, 0.9, 17)
            candidates = []
            for threshold in thresholds:
                for bright in (True, False):
                    score = np.mean(
                        [
                            iou(
                                (im > (otsu(im) if threshold is None else threshold))
                                == bright,
                                mask,
                            )
                            for im, mask in pairs
                        ]
                    )
                    candidates.append((score, threshold, bright))
            _, threshold, bright = max(candidates, key=lambda x: x[0])
            self.parameters[view] = (threshold, bright)
        return self

    def predict(self, image, view):
        a = normalize(image)
        threshold, bright = self.parameters[view]
        threshold = otsu(a) if threshold is None else threshold
        mask = (a > threshold) == bright
        stability = abs(
            float(((a > threshold + 0.04) == bright).mean())
            - float(((a > threshold - 0.04) == bright).mean())
        )
        noise = float(np.std(a - gaussian_filter(a, 1)))
        features = (stability, noise, float(a.std()))
        return Prediction(mask, float(mask.mean()), features)


class Dataset:
    """Offline training/evaluation access. Never pass this object to a policy."""

    def __init__(self, path):
        self.path = Path(path)
        doc = json.loads((self.path / "index.json").read_text())
        self.regions = doc["regions"]
        self.synthetic = doc["synthetic"]
        if len({r["roi"] for r in self.regions}) != len(self.regions):
            raise ValueError("Duplicate ROI")

    def image(self, roi, view):
        return np.load(self.path / "images" / f"{roi}__{view}.npy", allow_pickle=False)

    def label(self, roi):
        return np.load(self.path / "labels" / f"{roi}.npy", allow_pickle=False).astype(
            bool
        )

    def folds(self):
        for specimen in sorted({r["specimen"] for r in self.regions}):
            yield (
                specimen,
                [r for r in self.regions if r["specimen"] != specimen],
                [r for r in self.regions if r["specimen"] == specimen],
            )


@dataclass(frozen=True)
class Observation:
    image: np.ndarray
    view: str
    dwell_s: float
    accumulated_cost: float


class Replay:
    """Requests disclose only acquired images. Labels are absent from this API.

    Private loader is an interface boundary, not an adversarial security sandbox.
    Cost is sum of dwell microseconds × registered crop pixel count; it is a proxy.
    """

    def __init__(self, region, image_loader, budget=float("inf")):
        self.__roi = region["roi"]
        self.__loader = image_loader
        self.__views = region["views"]
        self.__observed = {}
        self.__shape = tuple(region["crop_yxhw"][-2:])
        self.cost = 0.0
        self.budget = float(budget)
        self.requested = []
        if np.isnan(self.budget) or self.budget < 0:
            raise ValueError("Budget must be nonnegative and not NaN")
        if len(self.__shape) != 2 or any(
            not isinstance(x, int) or x <= 0 for x in self.__shape
        ):
            raise ValueError("Invalid crop dimensions")
        if any(
            not np.isfinite(float(d["dwell_s"])) or float(d["dwell_s"]) <= 0
            for d in self.__views.values()
        ):
            raise ValueError("Dwell must be finite and positive")
        self.available = MappingProxyType(
            {v: float(d["dwell_s"]) for v, d in self.__views.items()}
        )

    def request(self, view):
        if view not in self.__views:
            raise ValueError("Unknown view")
        if view in self.__observed:
            return self.__observed[view]
        dwell = float(self.__views[view]["dwell_s"])
        charge = dwell * 1e6 * np.prod(self.__shape)
        if self.cost + charge > self.budget + 1e-8:
            raise ValueError("Acquisition budget exceeded")
        image = np.asarray(self.__loader(self.__roi, view))
        if image.shape != self.__shape:
            raise ValueError("Image shape differs from cost metadata")
        image = image.copy()
        image.setflags(write=False)
        self.cost += charge
        self.requested.append(view)
        observation = Observation(image, view, dwell, self.cost)
        self.__observed[view] = observation
        return observation


class QualityGate:
    """Linear error ranking fit to specimen-cross-fitted training errors only."""

    def fit(self, regions, dataset, method):
        features, errors = [], []
        self.training_specimens = {r["specimen"] for r in regions}
        for specimen in sorted(self.training_specimens):
            train = [r for r in regions if r["specimen"] != specimen]
            validation = [r for r in regions if r["specimen"] == specimen]
            if not train:
                continue
            model = ThresholdModel(method).fit(train, dataset.image, dataset.label)
            for region in validation:
                prediction = model.predict(
                    dataset.image(region["roi"], "bse_low"), "bse_low"
                )
                features.append(prediction.features)
                errors.append(
                    abs(
                        prediction.fraction - float(dataset.label(region["roi"]).mean())
                    )
                )
        if not features:
            raise ValueError("Quality gate needs >=2 training specimens")
        x = np.asarray(features)
        self.center = x.mean(0)
        self.scale = np.maximum(x.std(0), 1e-5)
        x = np.column_stack([np.ones(len(x)), (x - self.center) / self.scale])
        self.coefficients = np.linalg.solve(
            x.T @ x + np.diag([1e-6, 1, 1, 1]), x.T @ np.asarray(errors)
        )
        return self

    def error_score(self, prediction):
        x = np.r_[1, (np.asarray(prediction.features) - self.center) / self.scale]
        return max(0.0, float(x @ self.coefficients))
