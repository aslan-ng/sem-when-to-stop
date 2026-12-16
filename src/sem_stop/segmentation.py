"""Two deterministic CPU segmenters for normalized SEM images."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

from reliable_sem.core import Prediction, otsu


@dataclass(frozen=True)
class MeasurementSettings:
    local_window: int = 65
    local_weight: float = 0.5
    mixture_iterations: int = 20
    neighbors: int = 3
    min_hits: int = 2

    def __post_init__(self) -> None:
        if any(
            type(n) is not int or n < 1
            for n in (
                self.local_window,
                self.mixture_iterations,
                self.neighbors,
                self.min_hits,
            )
        ):
            raise ValueError(
                "Window, iterations, neighbors and hits must be positive integers"
            )
        if not self.local_window % 2 or not 0 <= self.local_weight <= 1:
            raise ValueError("Use an odd window and a local weight in [0,1]")
        if self.min_hits > self.neighbors:
            raise ValueError("Required hits cannot exceed neighbor count")


def _prediction(
    bright_mask: np.ndarray,
    bright: bool,
    sensitivity: float,
    quality: tuple[float, float],
) -> Prediction:
    mask = bright_mask == bright
    return Prediction(mask, float(mask.mean()), (sensitivity, *quality))


def segment_adaptive_threshold(
    smooth: np.ndarray,
    bright: bool,
    settings: MeasurementSettings,
    quality: tuple[float, float],
) -> Prediction:
    """Blend a local background with the image-wide Otsu threshold."""
    local = uniform_filter(smooth, size=settings.local_window)
    threshold = settings.local_weight * local + (1 - settings.local_weight) * otsu(
        smooth
    )
    delta = smooth - threshold
    shift = float((delta > -0.04).mean() - (delta > 0.04).mean())
    return _prediction(delta > 0, bright, shift, quality)


def _fit_mixture(
    samples: np.ndarray, iterations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit a two-component diagonal Gaussian mixture by deterministic EM."""
    centers = np.quantile(samples, [0.25, 0.75], axis=0)
    centers[:, 1] = samples[:, 1].mean()
    floor = 1e-5
    variance = np.tile(np.maximum(samples.var(axis=0), floor), (2, 1))
    weights = np.full(2, 0.5)
    for _ in range(iterations):
        exponent = ((samples[:, None, :] - centers) ** 2 / variance).sum(axis=2)
        logp = np.log(weights) - 0.5 * (np.log(variance).sum(axis=1) + exponent)
        resp = np.exp(logp - logp.max(axis=1, keepdims=True))
        resp /= resp.sum(axis=1, keepdims=True)
        counts = resp.sum(axis=0)
        if counts.min() < 1:
            break
        weights = counts / len(samples)
        centers = (resp.T @ samples) / counts[:, None]
        variance = np.maximum(
            (resp.T @ (samples**2)) / counts[:, None] - centers**2, floor
        )
    order = centers[:, 0].argsort()
    return centers[order], variance[order], weights[order]


def segment_gaussian_mixture(
    image: np.ndarray,
    smooth: np.ndarray,
    bright: bool,
    settings: MeasurementSettings,
    quality: tuple[float, float],
) -> Prediction:
    """Classify pixels using intensity and local texture, then orient by training polarity."""
    texture = np.sqrt(
        np.maximum(uniform_filter(image**2, 9) - uniform_filter(image, 9) ** 2, 0)
    )
    # Fit on a regular grid and classify every pixel of the registered crop.
    stride = max(1, int(np.ceil(np.sqrt(image.size / 16384))))
    samples = np.stack(
        (smooth[::stride, ::stride], texture[::stride, ::stride]), axis=-1
    )
    centers, variance, weights = _fit_mixture(
        samples.reshape(-1, 2), settings.mixture_iterations
    )
    bias = np.log(weights) - 0.5 * np.log(variance).sum(axis=1)
    texture_odds = (
        bias[1]
        - bias[0]
        + 0.5 * (texture - centers[0, 1]) ** 2 / variance[0, 1]
        - 0.5 * (texture - centers[1, 1]) ** 2 / variance[1, 1]
    )

    def classify(intensity: np.ndarray) -> np.ndarray:
        return (
            texture_odds
            + 0.5 * (intensity - centers[0, 0]) ** 2 / variance[0, 0]
            - 0.5 * (intensity - centers[1, 0]) ** 2 / variance[1, 0]
        ) > 0

    shift = abs(float(classify(smooth + 0.04).mean() - classify(smooth - 0.04).mean()))
    return _prediction(classify(smooth), bright, shift, quality)


def extra_predictions(
    image: np.ndarray,
    bright: bool,
    settings: MeasurementSettings,
    quality: tuple[float, float],
) -> dict[str, Prediction]:
    """Share the same denoised intensity field between both new segmenters."""
    smooth = gaussian_filter(image, 1)
    return {
        "adaptive": segment_adaptive_threshold(smooth, bright, settings, quality),
        "gmm": segment_gaussian_mixture(image, smooth, bright, settings, quality),
    }
