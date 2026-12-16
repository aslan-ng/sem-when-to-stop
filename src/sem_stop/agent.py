"""Explicit smolagents bindings with one bounded episode per region."""

import json

from smolagents import Model, Tool, ToolCallingAgent, tool
from smolagents.memory import ActionStep

from .environment import Episode
from .prompts import SYSTEM


def make_tools(episode: Episode) -> list[Tool]:
    """Expose numerical reports and three legal actions, without file access."""

    @tool
    def measure_carbide_fraction(view: str) -> str:
        """Read all quantitative predictions and diagnostics for an acquired view.

        Args:
            view: An already observed view name.
        """
        return json.dumps(episode.report(view))

    @tool
    def estimate_image_noise(view: str) -> float:
        """Read normalized high-frequency residual standard deviation.

        Args:
            view: An already observed view name.
        """
        return episode.report(view)["noise"]

    @tool
    def estimate_image_contrast(view: str) -> float:
        """Read normalized image standard deviation.

        Args:
            view: An already observed view name.
        """
        return episode.report(view)["contrast"]

    @tool
    def estimate_threshold_sensitivity(view: str, method: str) -> float:
        """Read the fraction shift in pp for threshold offsets of +/-0.04.

        Args:
            view: An already observed view name.
            method: One of fitted, otsu, adaptive or gmm.
        """
        report = episode.report(view)
        episode.measured[view].prediction(method)
        return report["candidates"][method]["sensitivity_pp"]

    @tool
    def compare_segmentation_methods(view: str) -> str:
        """Compare the original two masks and all four measured fractions.

        Args:
            view: An already observed view name.
        """
        report = episode.report(view)
        return json.dumps(
            {
                "fractions": {
                    m: c["fraction"] for m, c in report["candidates"].items()
                },
                "method_range_pp": report["method_range_pp"],
                "between_masks_iou": report["between_masks_iou"],
            }
        )

    @tool
    def acquire_view(view: str) -> str:
        """Spend the listed cost for a new observation and return its measurements.

        Args:
            view: A key from available, one of se_low, bse_high or se_high.
        """
        return json.dumps(episode.acquire_view(view))

    @tool
    def accept_measurement(view: str, method: str, reason: str) -> str:
        """Stop and accept a measured fraction.

        Args:
            view: An already observed view name.
            method: One of fitted, otsu, adaptive or gmm.
            reason: Brief evidence for accepting this measurement.
        """
        episode.accept_measurement(view, method, reason)
        return "Accepted"

    @tool
    def abstain(reason: str) -> str:
        """Stop without accepting an unreliable measurement.

        Args:
            reason: Brief evidence for abstention.
        """
        episode.abstain(reason)
        return "Abstained"

    return [
        measure_carbide_fraction,
        estimate_image_noise,
        estimate_image_contrast,
        estimate_threshold_sensitivity,
        compare_segmentation_methods,
        acquire_view,
        accept_measurement,
        abstain,
    ]


class AgentPolicy:
    def __init__(self, model: Model, max_steps: int, tolerance_pp: float) -> None:
        self.model = model
        self.max_steps = max_steps
        self.tolerance_pp = tolerance_pp

    def decide(self, episode: Episode) -> None:
        agent = ToolCallingAgent(
            model=self.model,
            tools=[
                t
                for t in make_tools(episode)
                if t.name in {"acquire_view", "accept_measurement", "abstain"}
            ],
            max_steps=self.max_steps,
            max_tool_threads=1,
            verbosity_level=-1,
        )
        agent.prompt_templates["system_prompt"] = SYSTEM
        task = f"Target error <= {self.tolerance_pp} pp. Choose the next action."
        # Stop at the first terminal tool. Never score a free-text final answer.
        for step in agent.run(task, stream=True):
            if isinstance(step, ActionStep):
                if step.error:
                    episode.trace.append({"error": str(step.error)})
                if episode.decision or step.step_number >= self.max_steps:
                    break
        if not episode.decision:
            episode.abstain(
                "No valid terminal tool call within the agent run.", fallback=True
            )
