"""Refine two-view masks and area estimates from four locked SEM predictors."""

from itertools import product

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.optimize import minimize

from reliable_sem.core import normalize
from sem_stop.area_calibration import blend

LOCKED_WEIGHTS = (0.75, 0.50)  # SE and Random Forest shares, respectively.
WEIGHT_GRID = tuple(product((0.50, 0.625, 0.75, 0.875, 0.9375), (0.25, 0.50, 0.75)))
GUIDED_RADII = (0, 3, 7, 15)
GUIDED_EPSILON = 0.01**2
STACK_PRIOR = np.array([0.75, 0.25, 0.0, 0.0])
STACK_SHRINKAGE = 4.0
TOLERANCE_PP = 5.0


def weighted_margin(maps: np.ndarray, se_share: float, forest_share: float) -> np.ndarray:
    if (se_share, forest_share) == LOCKED_WEIGHTS:
        return blend(maps, "dual")
    forest_bse, unet_bse, forest_se, unet_se = maps
    bse = forest_share * forest_bse + (1 - forest_share) * unet_bse
    se = forest_share * forest_se + (1 - forest_share) * unet_se
    return (1 - se_share) * bse + se_share * se


def guided_margin(margin: np.ndarray, guide: np.ndarray, radius: int) -> np.ndarray:
    """Fit and average local linear coefficients as in the grayscale guided filter."""
    if radius == 0:
        return margin
    image = normalize(guide).astype(np.float32)
    width = 2 * radius + 1
    mean_i = uniform_filter(image, width)
    mean_m = uniform_filter(margin, width)
    variance = np.maximum(0, uniform_filter(image * image, width) - mean_i**2)
    covariance = uniform_filter(image * margin, width) - mean_i * mean_m
    slope = covariance / (variance + GUIDED_EPSILON)
    intercept = mean_m - slope * mean_i
    return uniform_filter(slope, width) * image + uniform_filter(intercept, width)


def tolerance_loss(errors_pp: np.ndarray) -> float:
    """Penalize distance beyond tolerance and retain a smaller MAE term."""
    return float(np.mean(np.maximum(errors_pp - TOLERANCE_PP, 0) + 0.25 * errors_pp))


def area_inputs(maps: np.ndarray, raw: np.ndarray) -> np.ndarray:
    """Area fractions from fixed dual hard, dual soft, BSE hard, and SE hard maps."""
    return np.array([
        (blend(maps, "dual") >= 0).mean(),
        blend(raw, "dual").mean(dtype=np.float64),
        (((maps[0] + maps[1]) / 2) >= 0).mean(),
        (blend(maps, "se") >= 0).mean(),
    ])


def fit_tolerance_stack(areas: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Fit a nonnegative, unit-sum area blend on cross-fitted training predictions."""
    x = 100 * areas
    y = 100 * targets

    def loss(weights):
        residual = x @ weights - y
        excess = np.maximum(np.abs(residual) - TOLERANCE_PP, 0.0)
        delta = weights - STACK_PRIOR
        value = np.mean(excess**2 + 0.25 * residual**2) + STACK_SHRINKAGE * (delta @ delta)
        gradient = (2 * excess * np.sign(residual) + 0.5 * residual) @ x / len(y)
        return value, gradient + 2 * STACK_SHRINKAGE * delta

    fit = minimize(loss, STACK_PRIOR, method="SLSQP", jac=True, bounds=[(0.0, 1.0)] * 4,
                   constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                "jac": lambda w: np.ones_like(w)},
                   options={"ftol": 1e-9, "maxiter": 200})
    if not fit.success or not np.isclose(fit.x.sum(), 1):
        raise RuntimeError(f"Area stack did not converge: {fit.message}")
    return fit.x
