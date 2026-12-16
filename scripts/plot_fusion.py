"""Plot macro error and specimen-level performance for a completed run."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(path: Path, output: Path) -> None:
    summary = json.loads((path / "summary.json").read_text())
    settings = json.loads((path / "settings.json").read_text())
    fig, (ax, folds) = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    fig.suptitle(
        f"{settings['source'].upper()}   /   Low-dwell measurements at full coverage",
        weight="bold",
    )
    colors = ["#235180", "#d97732", "#007666"]
    y = np.arange(3)
    for offset, (key, label, color) in enumerate(
        zip(("bse", "se", "fused"), ("BSE", "SE", "BSE + SE"), colors, strict=True)
    ):
        scores = [
            summary[f"{key}_{method}"]["mae_pp"] for method in ("hard", "soft", "ridge")
        ]
        ax.scatter(scores, y + (offset - 1) * 0.17, s=55, label=label, color=color)
    mean = summary["training_mean"]["mae_pp"]
    ax.axvline(
        mean, color="#51545a", ls="--", lw=1.4, label=f"Training mean ({mean:.2f})"
    )
    ax.set_yticks(y, ["Mask area", "Mean probability", "Direct ridge"])
    ax.set(
        ylim=(2.55, -0.5),
        title="Estimator comparison",
        xlabel="Macro MAE (percentage points)",
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False)
    for offset, (key, label, color) in enumerate(
        [
            ("training_mean", "Training mean", "#90959e"),
            ("fused_ridge", "Fused ridge", colors[2]),
        ]
    ):
        rows = summary[key]["per_specimen"]
        values = [r["mae_pp"] for r in rows]
        bars = folds.barh(
            y + (offset - 0.5) * 0.34, values, height=0.3, label=label, color=color
        )
        folds.bar_label(bars, fmt="%.2f", padding=4)
    folds.set_yticks(y, [r["specimen"] for r in rows])
    folds.invert_yaxis()
    folds.margins(x=0.23)
    folds.set(
        title="Primary comparison by held-out specimen",
        xlabel="MAE (percentage points)",
    )
    folds.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2, frameon=False
    )
    for axis in (ax, folds):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", alpha=0.2)
    with output.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.run, args.output)
