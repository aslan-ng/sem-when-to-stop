"""Sequential stopping rules using only evidence from this region."""

from typing import Protocol

from .environment import Episode


class Policy(Protocol):
    def decide(self, episode: Episode) -> None:
        """End the episode with accept_measurement or abstain."""
        ...


class DeterministicPolicy:
    """Try complementary low SE before expensive upgrades when unstable."""

    def __init__(self, tolerance_pp: float, max_noise_ratio: float) -> None:
        self.tolerance_pp = tolerance_pp
        self.max_noise_ratio = max_noise_ratio

    def decide(self, episode: Episode) -> None:
        while True:
            for view in reversed(episode.observed):
                report = episode.report(view)
                ratio = report["noise_over_contrast"]
                if ratio is None or ratio > self.max_noise_ratio:
                    continue
                method = min(
                    ("otsu", "fitted"), key=lambda m: report[m]["instability_pp"]
                )
                if report[method]["instability_pp"] <= self.tolerance_pp:
                    episode.accept_measurement(
                        view, method, "Stable fraction and adequate contrast."
                    )
                    return
            options = [
                v for v in ("se_low", "bse_high", "se_high") if v in episode.available
            ]
            if not options:
                episode.abstain("No stable measurement within budget.")
                return
            episode.acquire_view(options[0])
