"""Shareable comparison of spatial refinement and fixed-budget acquisition."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_summary(folder):
    with (folder / "summary.csv").open() as source:
        return list(csv.DictReader(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ensemble", type=Path, required=True)
    parser.add_argument("--acquisition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spatial = load_summary(args.ensemble)
    result = {(r["trial"], r["method"]): r for r in spatial}
    acquisition = [r for r in load_summary(args.acquisition) if r["method"] == "kernel_joint"]
    before = result["Helios multiple base fits", "locked_seed_17"]
    after = result["Helios multiple base fits", "refiner_mean"]
    paper, ink, muted, green = "#f6f8fa", "#142a3b", "#617386", "#0b806d"
    plt.rcParams.update({"font.size": 10.5, "text.color": ink, "axes.labelcolor": ink,
                        "axes.facecolor": paper, "axes.spines.top": False, "axes.spines.right": False})
    fig, grid = plt.subplots(2, 2, figsize=(12.7, 8.3), facecolor=paper)
    fig.subplots_adjust(left=.1, right=.965, top=.75, bottom=.12, hspace=.76, wspace=.34)
    fig.text(.10, .925, "Better carbide measurements from the same two images", fontsize=21, weight="bold")
    fig.text(.10, .885, "Helios benchmark  •  Three held-out specimens  •  All 12 regions reported", fontsize=11, color=muted)
    fig.text(.10, .815, "FIXED ACQUISITION   Short BSE + short SE on every region", fontsize=10, color=muted, weight="bold")
    fig.text(.10, .463, "SELECTIVE ACQUISITION   Original estimators and identical dwell budgets", fontsize=10, color=muted, weight="bold")

    for ax, key, title, xmax, fmt in (
        (grid[0, 0], "mae_pp", "Area MAE (percentage points) ↓", 10.0, ".2f"),
        (grid[0, 1], "within_5", "Regions within 5 pp (out of 12) ↑", 12.6, ".0f"),
    ):
        vals = [float(r[key]) for r in (before, after)]
        ax.barh([0, 1], vals, color=[muted, green], height=.51)
        ax.set(xlim=(0, xmax), yticks=[0, 1], yticklabels=["Locked blend", "Refined\nensemble"])
        ax.invert_yaxis()
        ax.set_title(title, loc="left", weight="bold", pad=9)
        for i, value in enumerate(vals):
            ax.text(value + .17, i, format(value, fmt), va="center", weight="bold")

    cost = np.array([100 * float(r["cost_fraction"]) for r in acquisition])
    for ax, key, random, title, final in (
        (grid[1, 0], "mae_pp", "random_mae_pp", "Area MAE (percentage points) ↓", float(before["mae_pp"])),
        (grid[1, 1], "hits", "random_hits", "Regions within 5 pp (out of 12) ↑", float(before["within_5"])),
    ):
        ax.plot(cost, [float(r[key]) for r in acquisition], "o-", color=green, label="Learned utility")
        ax.plot(cost, [float(r[random]) for r in acquisition], "s--", color=muted, label="Exact matched random")
        ax.scatter(100, final, marker="D", s=48, color=ink, label="Always acquire SE")
        ax.set(xlim=(54, 104), xticks=[*cost, 100], xticklabels=[f"{v:.1f}" for v in cost] + ["100"],
               xlabel="Dwell cost relative to always taking SE (%)")
        ax.set_title(title, loc="left", weight="bold", pad=9)

    for ax in grid.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#ccd5dd", alpha=.48)
        ax.tick_params(length=0, pad=5)
    fig.legend(*grid[1, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .012),
               ncol=3, frameon=False)
    fig.savefig(args.out, dpi=175)


if __name__ == "__main__":
    main()
