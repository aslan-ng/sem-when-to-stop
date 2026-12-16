"""Transparent image diagnostics. None is a calibrated probability of error."""

from .tools import (
    Measurement,
    compare_segmentation_methods,
    estimate_image_contrast,
    estimate_image_noise,
    estimate_threshold_sensitivity,
)


def evidence(measured: dict[str, Measurement], view: str) -> dict:
    """Compare like methods over acquired views of the same registered region."""
    current = measured[view]
    contrast = estimate_image_contrast(current)
    noise = estimate_image_noise(current)
    report = {
        "view": view,
        **compare_segmentation_methods(current),
        "noise": noise,
        "contrast": contrast,
        "noise_over_contrast": noise / contrast if contrast else None,
    }
    for method in ("fitted", "otsu"):
        fractions = [m.prediction(method).fraction for m in measured.values()]
        spread = 100 * (max(fractions) - min(fractions))
        sensitivity = estimate_threshold_sensitivity(current, method)
        report[method] = {
            "sensitivity_pp": sensitivity,
            "view_range_pp": spread if len(fractions) > 1 else None,
            "instability_pp": max(report["disagreement_pp"], sensitivity, spread),
        }
    return report
