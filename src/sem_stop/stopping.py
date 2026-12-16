"""Cross-fitted evidence and bounded sequential decisions for one region."""

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from reliable_sem.core import Dataset, Replay

from .fusion import LOW, SE, describe, pixel_classifier, regression
from .supervised import pixel_features


@dataclass
class Estimate:
    fraction: float
    features: tuple[float, ...]
    mask: np.ndarray | None = None


@dataclass
class Estimators:
    ridge: Pipeline
    forest: RandomForestClassifier
    scales: list[int]

    @classmethod
    def fit(cls, train: list, ds: Dataset, config: dict) -> "Estimators":
        """Use the v0.4 training pixels and features even for single-specimen fits."""
        params = config["forest"]
        scales = params["scales"]
        rng = np.random.default_rng(params["seed"])
        rows, targets, samples, labels = [], [], [], []
        for r in train:
            roi = r["roi"]
            truth = ds.label(roi)
            idx = rng.choice(
                truth.size, min(truth.size, params["pixels"]), replace=False
            )
            bse, se = ds.image(roi, LOW), ds.image(roi, SE)
            if truth.shape != bse.shape or truth.shape != se.shape:
                raise ValueError("Unregistered training views")
            rows.append(describe([pixel_features(bse, scales)]))
            targets.append(truth.mean())
            samples.append(pixel_features(se, scales)[idx])
            labels.append(truth.ravel()[idx])
        return cls(
            regression(
                np.array(rows), np.array(targets), config["ridge_alpha_per_feature"]
            ),
            pixel_classifier(params).fit(
                np.concatenate(samples), np.concatenate(labels)
            ),
            scales,
        )

    def measure(self, image: np.ndarray, low: Estimate | None = None) -> Estimate:
        x = pixel_features(image, self.scales)
        if low is None:
            value = float(np.clip(self.ridge.predict(describe([x])[None])[0], 0, 1))
            return Estimate(value, (value, float(x[:, 0].std()), float(x[:, 2].std())))
        p = np.empty(image.size, dtype=np.float32)
        for start in range(0, image.size, 262144):
            block = x[start : start + 262144]
            p[start : start + len(block)] = self.forest.predict_proba(
                block
            ) @ self.forest.classes_.astype(float)
        mask = (p >= 0.5).reshape(image.shape)
        fraction = float(mask.mean())
        return Estimate(
            fraction, (low.fraction, fraction, float(p.mean(dtype=np.float64))), mask
        )


@dataclass
class Reliability:
    features: np.ndarray
    errors: np.ndarray
    neighbors: int
    tolerance: float

    @classmethod
    def fit(cls, train: list, ds: Dataset, config: dict) -> "Reliability":
        groups = sorted({r["specimen"] for r in train})
        if len(groups) != 2 or not 1 <= config["min_hits"] <= config[
            "neighbors"
        ] <= len(train):
            raise ValueError("Invalid cross-fit settings")
        features, errors = [], []
        for held in groups:
            model = Estimators.fit(
                [r for r in train if r["specimen"] != held], ds, config
            )
            for r in train:
                if r["specimen"] != held:
                    continue
                roi = r["roi"]
                low = model.measure(ds.image(roi, LOW))
                se = model.measure(ds.image(roi, SE), low)
                ref = ds.label(roi).mean()
                features.append([low.features, se.features])
                errors.append([100 * abs(v.fraction - ref) for v in (low, se)])
        return cls(
            np.array(features),
            np.array(errors),
            config["neighbors"],
            config["tolerance_pp"],
        )

    def report(self, estimate: Estimate) -> dict:
        stage = int(estimate.mask is not None)
        x = self.features[:, stage]
        distance = np.linalg.norm(
            (x - estimate.features) / np.maximum(x.std(0), 1e-6), axis=1
        )
        paired = self.errors[np.argsort(distance, kind="stable")[: self.neighbors]]
        err = paired[:, stage]
        report = {
            "view": SE if stage else LOW,
            "fraction": estimate.fraction,
            "neighbors": len(err),
            "hits": int((err <= self.tolerance).sum()),
            "mae_pp": float(err.mean()),
            "tolerance_pp": self.tolerance,
        }
        if not stage:
            report["gain_pp"] = float((paired[:, 0] - paired[:, 1]).mean())
        return report


def rule(report: dict, min_hits: int, threshold: float) -> dict:
    if report["hits"] >= min_hits:
        return {"action": "accept", "reason": "Training hit threshold met"}
    if "acquire" in report["legal"] and report["gain_pp"] > threshold:
        return {"action": "acquire", "reason": "Expected improvement exceeds cutoff"}
    return {
        "action": "abstain",
        "reason": "Insufficient support for acceptance or purchase",
    }


def episode(
    replay: Replay,
    measure: Callable,
    risk: Reliability,
    decide: Callable,
    extra_us: float,
) -> tuple[Estimate, list]:
    """Only the evidence dictionary and acquired pixels cross the decision boundary."""
    history, images = [], []
    estimate = None
    for view in (LOW, SE):
        started = perf_counter()
        obs = replay.request(view)
        images.append(obs.image)
        estimate = measure(obs.image, estimate)
        report = risk.report(estimate)
        legal = ["accept", "abstain"]
        if view == LOW:
            replay.budget = min(replay.budget, replay.cost + extra_us * obs.image.size)
            charge = replay.available[SE] * 1e6 * obs.image.size
            if replay.cost + charge <= replay.budget + 1e-8:
                legal.append("acquire")
                report["extra_cost"] = float(charge)
        report.update(legal=legal, cost_proxy=float(replay.cost))
        seconds = perf_counter() - started
        decision = decide(report, tuple(images))
        if decision["action"] not in legal:
            raise ValueError("Illegal stopping action")
        history.append({"report": report, "measurement_s": seconds, **decision})
        if decision["action"] != "acquire":
            return estimate, history
    raise RuntimeError("Unterminated episode")
