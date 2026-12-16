"""One label-free replay episode, shared by deterministic and LLM policies."""

from dataclasses import dataclass

from reliable_sem.core import Observation, Replay, ThresholdModel

from .tools import Measurement, measure_carbide_fraction
from .uncertainty import evidence


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str
    view: str | None = None
    method: str | None = None


class Episode:
    """Start at charged low BSE. Access other pixels only on acquisition."""

    def __init__(self, replay: Replay, models: dict[str, ThresholdModel]) -> None:
        self._replay = replay
        self._models = models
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
                obs.image, view, self._models
            )
        report = self.report(view)
        self.trace.append({"tool": "acquire_view", "result": report})
        return report

    def report(self, view: str) -> dict:
        self._check_open()
        if view not in self.measured:
            raise ValueError("View has not been acquired")
        return {
            **evidence(self.measured, view),
            "observed": list(self.observed),
            "cost": self.cost,
            "remaining": self._replay.budget - self.cost,
            "available": self.available,
        }

    def accept_measurement(self, view: str, method: str, reason: str) -> None:
        """Lock in an existing prediction. The caller cannot supply a fraction."""
        report = self.report(view)
        fraction = self.measured[view].prediction(method).fraction
        self.decision = Decision(True, reason, view, method)
        self.trace.append(
            {
                "tool": "accept_measurement",
                "view": view,
                "method": method,
                "fraction": fraction,
                "reason": reason,
                "instability_pp": report[method]["instability_pp"],
            }
        )

    def abstain(self, reason: str) -> None:
        self._check_open()
        self.decision = Decision(False, reason)
        self.trace.append({"tool": "abstain", "reason": reason})
