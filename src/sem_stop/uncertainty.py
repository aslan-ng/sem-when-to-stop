"""Cross-fitted error estimates from the two training specimens only."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from reliable_sem.core import Dataset, ThresholdModel

from .segmentation import MeasurementSettings
from .tools import (
    METHODS,
    Measurement,
    compare_segmentation_methods,
    estimate_image_contrast,
    estimate_image_noise,
    estimate_threshold_sensitivity,
    measure_carbide_fraction,
)


def fit_thresholds(train: list[dict], dataset: Dataset) -> dict[str, ThresholdModel]:
    """Fit both upstream models on the supplied specimen subset."""
    return {
        m: ThresholdModel(m).fit(train, dataset.image, dataset.label)
        for m in ("fitted", "otsu")
    }


def _features(m: Measurement) -> np.ndarray:
    """Put fractions first so paired differences use the same candidate order."""
    values = [m.prediction(method).fraction for method in METHODS]
    values.extend((estimate_image_contrast(m), estimate_image_noise(m)))
    values.extend(compare_segmentation_methods(m).values())
    for method in METHODS:
        values.append(estimate_threshold_sensitivity(m, method))
        values.extend(m.morphology[method].values())
    return np.array(values)


@dataclass(frozen=True)
class RiskModel:
    """One aligned row per training region. Never retain images, masks or a loader."""

    features: dict[str, np.ndarray]
    errors: dict[str, np.ndarray]
    settings: MeasurementSettings
    tolerance_pp: float

    @classmethod
    def fit(
        cls,
        train: list[dict],
        dataset: Dataset,
        settings: MeasurementSettings,
        tolerance_pp: float,
    ) -> "RiskModel":
        """Cross-fit A→B and B→A using only the current outer training pair."""
        specimens = sorted({r["specimen"] for r in train})
        if len(specimens) != 2 or len(train) < settings.neighbors:
            raise ValueError("Need two training specimens and enough training regions")
        features = {view: [] for view in train[0]["views"]}
        errors = {view: [] for view in features}
        for held in specimens:
            support = [r for r in train if r["specimen"] != held]
            models = fit_thresholds(support, dataset)
            for region in train:
                if region["specimen"] != held:
                    continue
                roi = region["roi"]
                reference = float(dataset.label(roi).mean())
                for view in features:
                    m = measure_carbide_fraction(
                        dataset.image(roi, view), view, models, settings
                    )
                    features[view].append(_features(m))
                    errors[view].append(
                        [
                            100 * abs(m.prediction(method).fraction - reference)
                            for method in METHODS
                        ]
                    )
        return cls(
            {v: np.stack(f) for v, f in features.items()},
            {v: np.stack(e) for v, e in errors.items()},
            settings,
            tolerance_pp,
        )

    def _neighbors(self, measured: dict[str, Measurement]) -> np.ndarray:
        """Match using acquired views only. Ignore invariant training features."""
        views = sorted(measured)
        observed = {v: _features(measured[v]) for v in views}
        training = [self.features[v] for v in views]
        query = [observed[v] for v in views]
        for a, b in combinations(views, 2):
            training.append((self.features[a] - self.features[b])[:, : len(METHODS)])
            query.append((observed[a] - observed[b])[: len(METHODS)])
        x = np.hstack(training)
        scale = x.std(axis=0)
        valid = scale > 1e-8
        distances = np.linalg.norm(
            (x - np.concatenate(query))[:, valid] / scale[valid], axis=1
        )
        return np.argsort(distances, kind="stable")[: self.settings.neighbors]

    def estimate_measurement_risk(
        self,
        measured: dict[str, Measurement],
        available: dict[str, float],
    ) -> tuple[dict, dict]:
        """Estimate each candidate separately and forecast only feasible actions."""
        near = self._neighbors(measured)
        risks = {}
        for view in [*measured, *available]:
            errors = self.errors[view][near]
            hits = errors <= self.tolerance_pp
            losses = errors + self.tolerance_pp * (~hits)
            risks[view] = {
                method: {
                    "mae_pp": float(errors[:, i].mean()),
                    "hits": int(hits[:, i].sum()),
                    "loss_pp": float(losses[:, i].mean()),
                }
                for i, method in enumerate(METHODS)
            }
        current = {v: risks[v] for v in measured}
        return current, estimate_acquisition_value(
            current, {v: risks[v] for v in available}, available
        )


def estimate_acquisition_value(
    current: dict, future: dict, costs: dict[str, float]
) -> dict[str, dict[str, float]]:
    """Compare fixed-method mean losses across the same matched training regions."""
    best = min(
        r["loss_pp"] for candidates in current.values() for r in candidates.values()
    )
    values = {}
    for view, candidates in future.items():
        gain = best - min(r["loss_pp"] for r in candidates.values())
        values[view] = {
            "cost": costs[view],
            "gain_pp": gain,
            "gain_per_million_cost": gain * 1e6 / costs[view],
        }
    return values
