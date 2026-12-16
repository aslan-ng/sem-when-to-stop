"""Per-view pixel forests and specimen-cross-fitted BSE upgrade estimates."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, sobel
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from reliable_sem.core import Prediction, normalize

LOW, HIGH = "bse_low", "bse_high"


def pixel_features(image: np.ndarray, scales: list[int]) -> np.ndarray:
    """Row-major pixels. Keep neighborhoods intact before subsampling."""
    x = normalize(image).astype(np.float32)
    channels = [x]
    for sigma in scales:
        mean = gaussian_filter(x, sigma)
        variance = gaussian_filter(x * x, sigma) - mean * mean
        edge = np.hypot(sobel(mean, 0), sobel(mean, 1))
        channels.extend([mean, x - mean, np.sqrt(np.maximum(variance, 0)), edge])
    return np.stack(channels, axis=-1).reshape(x.size, -1)


@dataclass
class PixelForest:
    models: dict[str, RandomForestClassifier]
    scales: list[int]

    @classmethod
    def fit(
        cls,
        train: list[dict],
        image: Callable,
        label: Callable,
        *,
        seed: int,
        pixels: int,
        trees: int,
        depth: int,
        min_leaf: int,
        scales: list[int],
    ) -> "PixelForest":
        """Give each training region equal weight, sampling registered pairs."""
        rng = np.random.default_rng(seed)
        samples = {LOW: [], HIGH: []}
        targets = []
        for region in train:
            roi = region["roi"]
            mask = label(roi)
            idx = rng.choice(mask.size, min(mask.size, pixels), replace=False)
            targets.append(mask.ravel()[idx])
            for view, blocks in samples.items():
                x = image(roi, view)
                if x.shape != mask.shape:
                    raise ValueError("Unregistered training mask")
                blocks.append(pixel_features(x, scales)[idx])
        models = {}
        for view, blocks in samples.items():
            models[view] = RandomForestClassifier(
                n_estimators=trees,
                max_depth=depth,
                min_samples_leaf=min_leaf,
                random_state=seed,
                n_jobs=4,
            ).fit(np.concatenate(blocks), np.concatenate(targets))
        return cls(models, scales)

    def predict(self, image: np.ndarray, view: str) -> Prediction:
        """Threshold the positive vote at 0.5 and measure threshold sensitivity."""
        model = self.models[view]
        x = pixel_features(image, self.scales)
        p = np.empty(image.size, dtype=np.float32)
        for start in range(0, image.size, 262144):
            chunk = x[start : start + 262144]
            p[start : start + len(chunk)] = model.predict_proba(
                chunk
            ) @ model.classes_.astype(float)
        mask = (p >= 0.5).reshape(image.shape)
        a = x[:, 0]
        features = (
            float(((p >= 0.4) & (p < 0.6)).mean()),
            float(x[:, 2].std()),
            float(a.std()),
        )
        return Prediction(mask, float(mask.mean()), features)


def fit_gain(
    train: list[dict], image: Callable, label: Callable, config: dict
) -> Pipeline:
    """Learn signed reduction of absolute error on inner validation specimens."""
    features, gains = [], []
    specimens = sorted({r["specimen"] for r in train})
    if len(specimens) != 2:
        raise ValueError("Expected two training specimens")
    for held in specimens:
        inner = [r for r in train if r["specimen"] != held]
        forest = PixelForest.fit(inner, image, label, **config["forest"])
        for r in train:
            if r["specimen"] != held:
                continue
            roi = r["roi"]
            low = forest.predict(image(roi, LOW), LOW)
            high = forest.predict(image(roi, HIGH), HIGH)
            ref = float(label(roi).mean())
            features.append(low.features)
            gains.append(100 * (abs(low.fraction - ref) - abs(high.fraction - ref)))
    return make_pipeline(StandardScaler(), Ridge(alpha=config["ridge_alpha"])).fit(
        features, gains
    )
