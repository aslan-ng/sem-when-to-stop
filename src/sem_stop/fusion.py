"""Low-dwell SEM measurements from single detectors and registered pairs."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .supervised import LOW, pixel_features

SE = "se_low"
INPUTS = {"bse": (LOW,), "se": (SE,), "fused": (LOW, SE)}


def describe(channels: list[np.ndarray]) -> np.ndarray:
    """Reduce pixel features to one row per region, including paired correlations."""
    parts = []
    centered = []
    for x in channels:
        mean = x.mean(axis=0, dtype=np.float64)
        std = x.std(axis=0, dtype=np.float64)
        parts.extend([mean, std, np.percentile(x[:, 0], range(10, 100, 10))])
        if len(channels) == 2:
            centered.append((x - mean) / np.maximum(std, 1e-8))
    if centered:
        parts.append(np.mean(centered[0] * centered[1], axis=0))
    return np.concatenate(parts)


def regression(x: np.ndarray, y: np.ndarray, penalty: float) -> Pipeline:
    return make_pipeline(StandardScaler(), Ridge(alpha=penalty * x.shape[1])).fit(x, y)


@dataclass
class MeasurementModel:
    forest: RandomForestClassifier
    ridge: Pipeline
    validation_mae_pp: float

    def predict(
        self, channels: list[np.ndarray], shape: tuple[int, int]
    ) -> tuple[dict, np.ndarray]:
        """Estimate fraction three ways from exactly the same acquired channels."""
        row = describe(channels)
        direct = float(np.clip(self.ridge.predict(row[None])[0], 0, 1))
        p = np.empty(int(np.prod(shape)), dtype=np.float32)
        for start in range(0, len(p), 262144):
            block = np.column_stack([x[start : start + 262144] for x in channels])
            p[start : start + len(block)] = self.forest.predict_proba(
                block
            ) @ self.forest.classes_.astype(float)
        mask = (p >= 0.5).reshape(shape)
        return {
            "ridge": direct,
            "soft": float(p.mean(dtype=np.float64)),
            "hard": float(mask.mean()),
        }, mask


def fit_measurements(
    train: list[dict], image: Callable, label: Callable, config: dict
) -> tuple[float, dict[str, MeasurementModel]]:
    """Fit all ablations with identical training pixels and whole-specimen validation."""
    groups = np.array([r["specimen"] for r in train])
    if len(np.unique(groups)) != 2:
        raise ValueError("Expected two training specimens")
    params = config["forest"]
    rng = np.random.default_rng(params["seed"])
    samples = {view: [] for view in (LOW, SE)}
    rows = {name: [] for name in INPUTS}
    targets, fractions = [], []
    for r in train:
        roi = r["roi"]
        truth = label(roi)
        fractions.append(float(truth.mean()))
        idx = rng.choice(truth.size, min(truth.size, params["pixels"]), replace=False)
        targets.append(truth.ravel()[idx])
        features = {}
        for view, blocks in samples.items():
            pixels = image(roi, view)
            if pixels.shape != truth.shape:
                raise ValueError("Training images and masks must be registered")
            features[view] = pixel_features(pixels, params["scales"])
            blocks.append(features[view][idx])
        for name, views in INPUTS.items():
            rows[name].append(describe([features[v] for v in views]))
    y = np.array(fractions)
    penalty = config["ridge_alpha_per_feature"]
    models = {}
    for name, views in INPUTS.items():
        x = np.array(rows[name])
        inner = np.empty_like(y)
        for specimen in np.unique(groups):
            val = groups == specimen
            inner[val] = np.clip(
                regression(x[~val], y[~val], penalty).predict(x[val]), 0, 1
            )
        forest = pixel_classifier(params)
        forest.fit(
            np.column_stack([np.concatenate(samples[v]) for v in views]),
            np.concatenate(targets),
        )
        models[name] = MeasurementModel(
            forest, regression(x, y, penalty), float(100 * np.abs(inner - y).mean())
        )
    return float(y.mean()), models


def pixel_classifier(params: dict) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=params["trees"],
        max_depth=params["depth"],
        min_samples_leaf=params["min_leaf"],
        random_state=params["seed"],
        n_jobs=4,
    )
