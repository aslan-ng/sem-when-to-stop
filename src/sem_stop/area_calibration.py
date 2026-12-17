"""Convert locked pixel scores to area fractions without changing acquisition."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge

VIEWS = ("bse", "se", "dual")
EPSILON = 1e-6
CUTS = (-0.10, -0.05, 0.0, 0.05, 0.10)
PRIMARY = "soft_platt"


def blend(maps, view):
    """Match the locked detector weights and the existing BSE-only endpoint."""
    if view == "bse":
        return maps[1]
    se = (maps[2] + maps[3]) / 2
    if view == "se":
        return se
    if view != "dual":
        raise ValueError(f"Unknown view {view}")
    return 0.25 * ((maps[0] + maps[1]) / 2) + 0.75 * se


def clipped_logits(scores):
    return logit(np.clip(scores, EPSILON, 1 - EPSILON))


def temperature(scores, labels):
    log_odds = clipped_logits(scores)

    def loss(log_temperature):
        scaled = log_odds / np.exp(log_temperature)
        return float(np.mean(np.logaddexp(0, scaled) - labels * scaled))

    fit = minimize_scalar(loss, bounds=(np.log(0.20), np.log(5.0)), method="bounded")
    return float(np.exp(fit.x))


class Platt:
    """A regularized logistic map from score log-odds to a pixel probability."""

    def __init__(self, scores, labels):
        self.model = LogisticRegression(max_iter=500).fit(
            clipped_logits(scores).reshape(-1, 1), labels
        )

    def __call__(self, scores):
        return expit(self.model.coef_[0, 0] * clipped_logits(scores) + self.model.intercept_[0])


@dataclass
class CalibrationExample:
    margins: np.ndarray
    raw: np.ndarray
    truth: np.ndarray


def fit_components(examples, indices):
    y = np.concatenate([r.truth.ravel()[idx] for r, idx in zip(examples, indices, strict=True)])
    return [
        Platt(np.concatenate([
            r.raw[component].ravel()[idx] for r, idx in zip(examples, indices, strict=True)
        ]), y)
        for component in range(4)
    ]


def threshold_rank(errors, by_hits):
    hits = int(np.count_nonzero(errors <= 5.0))
    mae = float(np.mean(errors))
    return (-hits, mae) if by_hits else (mae, -hits)


class AreaCalibrator:
    def __init__(self, examples, indices, view):
        y = np.concatenate(
            [r.truth.ravel()[i] for r, i in zip(examples, indices, strict=True)]
        ).astype(float)
        score = np.concatenate(
            [blend(r.raw, view).ravel()[i] for r, i in zip(examples, indices, strict=True)]
        )
        self.platt = Platt(score, y)
        self.temperature = temperature(score, y)
        self.isotonic = IsotonicRegression(
            y_min=EPSILON, y_max=1 - EPSILON, out_of_bounds="clip"
        ).fit(score, y)
        target = np.array([r.truth.mean() for r in examples])
        soft_area = np.array([blend(r.raw, view).mean(dtype=np.float64) for r in examples])
        hard_maps = [blend(r.margins, view) for r in examples]
        self.area_adjustment = Ridge(alpha=0.1).fit(soft_area[:, None] - 0.5, target - soft_area)
        self.offset = float(np.median(target - [(m >= 0).mean() for m in hard_maps]))
        cut_errors = {
            cut: 100 * np.abs(np.array([(m >= cut).mean() for m in hard_maps]) - target)
            for cut in CUTS
        }
        def best(by_hits):
            return min(CUTS, key=lambda cut: (*threshold_rank(cut_errors[cut], by_hits), abs(cut)))

        self.cut_mae = best(False)
        self.cut_hits = best(True)
        hard_area = np.array([(m >= 0).mean() for m in hard_maps])
        weights = (0.0, 0.25, 0.5, 0.75, 1.0)
        self.mix = {
            goal: min(
                weights,
                key=lambda w: (
                    *threshold_rank(
                        100 * np.abs((1 - w) * hard_area + w * soft_area - target), by_hits
                    ),
                    w,
                ),
            )
            for goal, by_hits in (("mae", False), ("hits", True))
        }

    def parameters(self):
        return dict(
            temperature=self.temperature, hard_offset=self.offset,
            cut_mae=self.cut_mae, cut_hits=self.cut_hits,
            platt_slope=float(self.platt.model.coef_[0, 0]),
            platt_intercept=float(self.platt.model.intercept_[0]),
            affine_residual_slope=float(self.area_adjustment.coef_[0]),
            affine_residual_intercept=float(self.area_adjustment.intercept_),
            raw_mix_weight=self.mix,
        )

    def predictions(self, margins, raw, components, view):
        hard = margins >= 0
        hard_fraction = float(hard.mean())
        soft_fraction = float(raw.mean(dtype=np.float64))
        adjustment = self.area_adjustment.predict([[soft_fraction - 0.5]])[0]
        area_only = {
            "hard_reference": (hard_fraction, hard),
            "hard_cut_mae": (None, margins >= self.cut_mae),
            "hard_cut_hits": (None, margins >= self.cut_hits),
            "hard_roi_offset": (np.clip(hard_fraction + self.offset, 0, 1), None),
            "soft_roi_affine": (np.clip(soft_fraction + adjustment, 0, 1), None),
        }
        for name, (area, mask) in area_only.items():
            yield name, float(mask.mean() if area is None else area), mask, None
        for goal, w in {"half": 0.5, **self.mix}.items():
            yield f"raw_hybrid_{goal}", (1 - w) * hard_fraction + w * soft_fraction, None, None
        platt = self.platt(raw)
        yield "platt_hybrid_half", (hard_fraction + float(platt.mean(dtype=np.float64))) / 2, None, None
        probability_maps = {
            "soft_raw": raw,
            "soft_centered": np.clip(0.5 + margins, 0, 1),
            "soft_temperature": expit(clipped_logits(raw) / self.temperature),
            PRIMARY: platt,
            "soft_isotonic": self.isotonic.predict(raw.ravel()).reshape(raw.shape),
            "soft_components_platt": components,
        }
        for name, probability in probability_maps.items():
            yield name, float(probability.mean(dtype=np.float64)), None, probability


def pixel_metrics(p, labels):
    """Per-ROI proper scores and equal-width reliability counts."""
    p = p.ravel().astype(float)
    y = labels.ravel()
    bins = np.minimum((10 * p).astype(int), 9)
    count = np.bincount(bins, minlength=10)
    fitted = np.bincount(bins, weights=p, minlength=10)
    observed = np.bincount(bins, weights=y, minlength=10)
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(np.log(np.clip(np.where(y, p, 1 - p), EPSILON, 1)))),
        "ece10": float(np.sum(abs(fitted - observed)) / len(p)),
        "bins": [
            dict(bin=i, count=int(n), sum_probability=float(f), positive_count=int(o))
            for i, (n, f, o) in enumerate(zip(count, fitted, observed, strict=True))
        ],
    }
