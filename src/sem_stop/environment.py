"""One label-free replay episode, shared by deterministic and LLM policies."""

from dataclasses import dataclass

from reliable_sem.core import Observation, Replay, ThresholdModel

from .tools import (
    METHODS,
    Measurement,
    compare_detector_predictions,
    compare_segmentation_methods,
    estimate_image_contrast,
    estimate_image_noise,
    estimate_threshold_sensitivity,
    measure_carbide_fraction,
)
from .uncertainty import RiskModel


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str
    view: str | None = None
    method: str | None = None
    fallback: bool = False


class Episode:
    """Start at charged low BSE. Access other pixels only on acquisition."""

    def __init__(
        self, replay: Replay, models: dict[str, ThresholdModel], risk: RiskModel
    ) -> None:
        self._replay = replay
        self._models = models
        self._risk = risk
        self.observed: dict[str, Observation] = {}
        self.measured: dict[str, Measurement] = {}
        self.decision: Decision | None = None
        self.trace: list[dict] = []
        self.acquire_view("bse_low")

    @property
    def cost(self) -> float:
        return float(self._replay.cost)

    @property
    def available(self) -> dict[str, float]:
        """Additional legal requests and their incremental proxy costs."""
        if self.decision:
            return {}
        pixels = self.observed["bse_low"].image.size
        return {
            view: dwell * 1e6 * pixels
            for view, dwell in self._replay.available.items()
            if view not in self.observed
            and self.cost + dwell * 1e6 * pixels <= self._replay.budget + 1e-8
        }

    def _check_open(self) -> None:
        if self.decision:
            raise ValueError("Episode has ended")

    def acquire_view(self, view: str) -> dict:
        """Charge through upstream Replay before computing any measurements."""
        self._check_open()
        if view not in self.observed:
            obs = self._replay.request(view)
            self.observed[view] = obs
            self.measured[view] = measure_carbide_fraction(
                obs.image, view, self._models, self._risk.settings
            )
            self.risks, self.values = self._risk.estimate_measurement_risk(
                self.measured, self.available
            )
        state = self.snapshot()
        self.trace.append({"tool": "acquire_view", "view": view, "result": state})
        return state

    def report(self, view: str) -> dict:
        """Describe one acquired view given all evidence so far."""
        self._check_open()
        if view not in self.measured:
            raise ValueError("View has not been acquired")
        measured = self.measured[view]
        contrast = estimate_image_contrast(measured)
        noise = estimate_image_noise(measured)
        return {
            "noise": noise,
            "contrast": contrast,
            "noise_over_contrast": noise / contrast if contrast else None,
            **compare_segmentation_methods(measured),
            "candidates": {
                method: {
                    "fraction": measured.prediction(method).fraction,
                    "sensitivity_pp": estimate_threshold_sensitivity(measured, method),
                    **measured.morphology[method],
                    **self.risks[view][method],
                }
                for method in METHODS
            },
        }

    def snapshot(self) -> dict:
        """Return a fresh state with updated risks for all acquired candidates."""
        self._check_open()
        return {
            "observed": {v: self.report(v) for v in self.observed},
            "change_pp": compare_detector_predictions(self.measured),
            "neighbors": self._risk.settings.neighbors,
            "cost": self.cost,
            "remaining": max(0.0, self._replay.budget - self.cost),
            "available": {v: dict(value) for v, value in self.values.items()},
        }

    def accept_measurement(self, view: str, method: str, reason: str) -> None:
        """Lock in an existing prediction. The caller cannot supply a fraction."""
        report = self.report(view)
        fraction = self.measured[view].prediction(method).fraction
        if report["contrast"] == 0:
            raise ValueError("Cannot accept a constant image")
        self.decision = Decision(True, reason, view, method)
        self.trace.append(
            {
                "tool": "accept_measurement",
                "view": view,
                "method": method,
                "fraction": fraction,
                "reason": reason,
                **self.risks[view][method],
            }
        )

    def abstain(self, reason: str, *, fallback: bool = False) -> None:
        self._check_open()
        self.decision = Decision(False, reason, fallback=fallback)
        self.trace.append({"tool": "abstain", "reason": reason, "fallback": fallback})
