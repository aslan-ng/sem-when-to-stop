"""Render area-fraction error and tolerance counts for whole-region losses."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs=3, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    studies = []
    for path in args.inputs:
        with (path / "summary.csv").open() as source:
            studies.append({r["arm"]: r for r in csv.DictReader(source) if r["route"] == "dual"})

    labels = {
        "locked": "Locked reference",
        "pixel_only": "Pixel loss only",
        "roi_mae": "Whole-ROI MAE",
        "roi_excess5": "Excess above 5 pp",
        "roi_mae_excess5": "Both ROI penalties",
    }
    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "#f2f6f3", "axes.facecolor": "#f2f6f3",
        "text.color": "#172e29", "axes.labelcolor": "#223934",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    fig.subplots_adjust(left=.19, right=.97, top=.75, bottom=.22, wspace=.20)
    fig.text(.075, .90, "SEM-STOP | Training on the whole region", size=22, weight="bold")
    fig.text(.075, .845, "Helios BSE + SE | 12 held-out regions per seed at a fixed acquisition cost", size=11)
    y = np.arange(len(labels))
    colors = ("#05775e", "#5368ab", "#ac6843")
    for x_shift, (seed, study, color) in enumerate(zip((17, 41, 73), studies, colors, strict=True)):
        offset = (x_shift - 1) * .17
        left.scatter([float(study[a]["mae_pp"]) for a in labels], y + offset,
                     color=color, s=44, label=f"Seed {seed}", zorder=3)
        right.scatter([int(study[a]["within_5"]) for a in labels], y + offset,
                      color=color, s=44, zorder=3)
    left.set(yticks=y, yticklabels=list(labels.values()), xlabel="Area-fraction MAE (percentage points)")
    left.invert_yaxis()
    right.set_xlabel("Regions within 5 percentage points (out of 12)")
    counts = [int(study[arm]["within_5"]) for study in studies for arm in labels]
    right.set_xticks(range(min(counts), max(counts) + 1))
    right.set_xlim(min(counts) - .45, max(counts) + .45)
    left.set_title("Mean area error | lower is better", loc="left", weight="bold")
    right.set_title("Within tolerance | higher is better", loc="left", weight="bold")
    for ax in (left, right):
        ax.grid(axis="x", alpha=.2)
        ax.axhspan(-.42, .42, color="#e2ece7", zorder=0)
        ax.tick_params(axis="y", length=0)
    left.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.16), frameon=False, fontsize=9)
    fig.text(.075, .050, "Training updates 25 SE U-Net parameters. The three seeds reuse the same physical specimens.", size=10)
    fig.savefig(args.output, dpi=172)


if __name__ == "__main__":
    main()
