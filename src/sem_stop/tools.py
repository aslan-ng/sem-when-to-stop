"""Scientific tools operating only on acquired grayscale images."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label

from reliable_sem.core import Prediction, ThresholdModel, iou, normalize

from .segmentation import MeasurementSettings, extra_predictions

METHODS = ("fitted", "otsu", "adaptive", "gmm")


@dataclass(frozen=True)
class Measurement:
    """Four candidate segmentations of a single acquired view."""

    predictions: dict[str, Prediction]
    morphology: dict[str, dict[str, float]]

    def prediction(self, method: str) -> Prediction:
        if method not in self.predictions:
            raise ValueError(f"Choose one of {METHODS}")
        return self.predictions[method]


def analyze_microstructure(mask: np.ndarray) -> dict[str, float]:
    """Summarize connected areas and transitions without physical scale assumptions."""
    labels, count = label(mask, structure=np.ones((3, 3), dtype=bool))
    sizes = np.bincount(labels.ravel())[1:]
    changes = np.count_nonzero(mask[1:] != mask[:-1]) + np.count_nonzero(
        mask[:, 1:] != mask[:, :-1]
    )
    edges = 2 * mask.size - sum(mask.shape)
    return {
        "components_per_mpix": count * 1e6 / mask.size,
        "largest_share": float(sizes.max() / sizes.sum()) if count else 0.0,
        "boundary_density": changes / max(edges, 1),
    }


def measure_carbide_fraction(
    image: np.ndarray,
    view: str,
    models: dict[str, ThresholdModel],
    settings: MeasurementSettings = MeasurementSettings(),
) -> Measurement:
    """Measure each mask once, using training-fitted polarity for this view."""
    predictions = {m: models[m].predict(image, view) for m in ("fitted", "otsu")}
    _, bright = models["otsu"].parameters[view]
    predictions.update(
        extra_predictions(
            normalize(image), bright, settings, predictions["otsu"].features[1:]
        )
    )
    return Measurement(
        predictions, {m: analyze_microstructure(p.mask) for m, p in predictions.items()}
    )


def estimate_image_noise(measurement: Measurement) -> float:
    """Residual standard deviation against a Gaussian blur of sigma 1 pixel."""
    return measurement.prediction("otsu").features[1]


def estimate_image_contrast(measurement: Measurement) -> float:
    """Standard deviation of the percentile-normalized image."""
    return measurement.prediction("otsu").features[2]


def estimate_threshold_sensitivity(measurement: Measurement, method: str) -> float:
    """Fraction change in percentage points under normalized intensity shifts of ±0.04."""
    return 100 * measurement.prediction(method).features[0]


def compare_segmentation_methods(measurement: Measurement) -> dict[str, float]:
    """Compare the two original masks and the range of all four predictions."""
    a, b = measurement.prediction("fitted"), measurement.prediction("otsu")
    fractions = [p.fraction for p in measurement.predictions.values()]
    return {
        "disagreement_pp": 100 * abs(a.fraction - b.fraction),
        "between_masks_iou": iou(a.mask, b.mask),
        "method_range_pp": 100 * (max(fractions) - min(fractions)),
    }


def compare_detector_predictions(
    measured: dict[str, Measurement],
) -> dict[str, dict[str, float]]:
    """Compute signed fraction changes for every pair of acquired views."""
    from itertools import combinations

    return {
        f"{second} minus {first}": {
            method: 100
            * (
                measured[second].prediction(method).fraction
                - measured[first].prediction(method).fraction
            )
            for method in METHODS
        }
        for first, second in combinations(sorted(measured), 2)
    }
