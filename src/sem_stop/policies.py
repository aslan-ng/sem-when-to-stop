"""Sequential stopping rules using only evidence from this region."""

from typing import Protocol

from .environment import Episode
from .tools import estimate_image_contrast


class Policy(Protocol):
    def decide(self, episode: Episode) -> None:
        """End the episode with accept_measurement or abstain."""
        ...


class DeterministicPolicy:
    """Accept supported predictions or buy the largest expected gain per cost."""

    def __init__(self, min_hits: int) -> None:
        self.min_hits = min_hits

    def decide(self, episode: Episode) -> None:
        while True:
            supported = [
                (r["loss_pp"], view, method)
                for view, candidates in episode.risks.items()
                if estimate_image_contrast(episode.measured[view]) > 0
                for method, r in candidates.items()
                if r["hits"] >= self.min_hits
            ]
            if supported:
                loss, view, method = min(supported)
                hits = episode.risks[view][method]["hits"]
                episode.accept_measurement(
                    view,
                    method,
                    f"{hits} hits, lowest eligible mean loss {loss:.2f} pp.",
                )
                return
            gains = [
                (v["gain_per_million_cost"], name)
                for name, v in episode.values.items()
                if v["gain_pp"] > 0
            ]
            if not gains:
                episode.abstain(
                    "Insufficient support and no affordable positive expected gain."
                )
                return
            episode.acquire_view(max(gains)[1])


class PrunedLegacyPolicy:
    """Check the v0.1.0 rule, stopping as soon as *both* ranges preclude acceptance."""

    def __init__(self, tolerance_pp: float, max_noise_ratio: float) -> None:
        self.tolerance_pp = tolerance_pp
        self.max_noise_ratio = max_noise_ratio

    def decide(self, episode: Episode) -> None:
        while True:
            # The v0.1.0 range can only grow. Earlier rejected views cannot
            # become acceptable, so only the newest measurement needs testing.
            view = next(reversed(episode.observed))
            report = episode.report(view)
            ranges = {}
            scores = {}
            for method in ("otsu", "fitted"):
                fractions = [
                    m.prediction(method).fraction for m in episode.measured.values()
                ]
                ranges[method] = 100 * (max(fractions) - min(fractions))
                scores[method] = max(
                    ranges[method],
                    report["disagreement_pp"],
                    report["candidates"][method]["sensitivity_pp"],
                )
            if min(ranges.values()) > self.tolerance_pp:
                episode.abstain("Both original methods already exceed the range limit.")
                return
            method = min(scores, key=scores.get)
            ratio = report["noise_over_contrast"]
            if (
                ratio is not None
                and ratio <= self.max_noise_ratio
                and scores[method] <= self.tolerance_pp
            ):
                episode.accept_measurement(
                    view, method, "Stable under the original rule."
                )
                return
            options = [
                v for v in ("se_low", "bse_high", "se_high") if v in episode.available
            ]
            if not options:
                episode.abstain("No stable measurement within budget.")
                return
            episode.acquire_view(options[0])
