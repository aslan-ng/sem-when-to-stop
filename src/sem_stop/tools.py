"""Scientific tools operating only on acquired grayscale images."""

from dataclasses import dataclass

import numpy as np

from reliable_sem.core import Prediction, ThresholdModel, iou


@dataclass(frozen=True)
class Measurement:
    """Two predictions made with parameters fitted outside the episode."""

    fitted: Prediction
    otsu: Prediction

    def prediction(self, method: str) -> Prediction:
        if method not in ("fitted", "otsu"):
            raise ValueError("Choose fitted or otsu")
        return self.fitted if method == "fitted" else self.otsu


def measure_carbide_fraction(
    image: np.ndarray, view: str, models: dict[str, ThresholdModel]
) -> Measurement:
    """Measure the area fraction with both training-fitted polarities."""
    return Measurement(
        fitted=models["fitted"].predict(image, view),
        otsu=models["otsu"].predict(image, view),
    )


def estimate_image_noise(measurement: Measurement) -> float:
    """Standard deviation of normalized intensity minus its Gaussian blur (sigma 1)."""
    return measurement.otsu.features[1]


def estimate_image_contrast(measurement: Measurement) -> float:
    """Standard deviation of the percentile-normalized image."""
    return measurement.otsu.features[2]


def estimate_threshold_sensitivity(measurement: Measurement, method: str) -> float:
    """Fraction change in percentage points between threshold offsets +/-0.04."""
    return 100 * measurement.prediction(method).features[0]


def compare_segmentation_methods(measurement: Measurement) -> dict[str, float]:
    """Compare two predictions without access to a reference mask."""
    a, b = measurement.fitted, measurement.otsu
    return {
        "fitted_fraction": a.fraction,
        "otsu_fraction": b.fraction,
        "disagreement_pp": 100 * abs(a.fraction - b.fraction),
        "between_masks_iou": iou(a.mask, b.mask),
    }
