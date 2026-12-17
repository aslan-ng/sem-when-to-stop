"""Plot acquisition cost and reporting risk for one HCCI replay study."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    acquisition = {
        row["policy"]: row for row in json.loads((args.run / "acquisition.json").read_text())
    }
    selective = json.loads((args.run / "selective_reporting.json").read_text())
    bse, dual = (acquisition[k] for k in ("always_bse", "always_dual"))
    cost = dual["cost_total"]

    plt.rcParams.update({
        "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#223934", "xtick.color": "#435a53", "ytick.color": "#435a53",
        "text.color": "#172e29", "figure.facecolor": "#f2f6f3", "axes.facecolor": "#f2f6f3",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.1))
    fig.subplots_adjust(left=.085, bottom=.22, right=.97, top=.73, wspace=.37)
    fig.text(.085, .91, "SEM-STOP | Adaptive SE replay", size=25, weight="bold")
    fig.text(.085, .855, "12 regions from 3 held-out specimens · fixed measurement models", size=12)
    colors = {"disagreement": "#167864", "ridge_gain": "#4756a8", "always_dual": "#896037"}
    labels = {"disagreement": "BSE disagreement", "ridge_gain": "Predicted SE gain"}
    left.set_title("Acquisition cost vs. fraction error", loc="left", weight="bold", pad=14)
    right.set_title("Reporting coverage vs. wrong stops", loc="left", weight="bold", pad=14)
    left.set_xlabel("Acquisition cost (% of always SE)")
    left.set_ylabel("Fraction MAE (percentage points)")
    right.set_xlabel("Percent of cases reported")
    right.set_ylabel("Wrong stops among reported cases")
    for ax in (left, right):
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=.17)
    right.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    right.set_xticks([.25, .50, .75, 1])

    for method, color in [(m, colors[m]) for m in labels]:
        rows = [acquisition[f"{method}_batch_{k}"] for k in (1, 2, 3)]
        all_rows = [bse, *rows, dual]
        left.plot([r["cost_total"] / cost for r in all_rows], [r["mae_pp"] for r in all_rows],
                  marker="o", color=color, linewidth=2, label=labels[method])
        left.scatter([r["cost_total"] / cost for r in rows],
                     [r["pooled_matched"]["mae_mean"] for r in rows],
                     color=color, alpha=.7, marker="x", s=32)
    left.legend(loc="best", frameon=False, fontsize=9)
    for name in ("always_dual", "disagreement", "ridge_gain"):
        route = f"{name}_batch_2" if name != "always_dual" else name
        rows = [r for r in selective if r["route"] == route and r["criterion"].startswith("rank_")]
        label = "Always SE" if name == "always_dual" else f"{labels[name]} (6 SE)"
        right.plot([r["coverage"] for r in rows], [r["wrong_per_answer"] for r in rows],
                   marker="o", color=colors[name], linewidth=2, label=label)
    right.legend(loc="best", frameon=False, fontsize=9)
    right.set_ylim(-.03, 1.03)
    fig.text(.085, .095, "× marks exact pooled random means at the same acquisition cost and upgrade count.", size=10)
    fig.text(.085, .059, "Left uses batch quotas. Right ranks reporting risk after acquisition; wrong stops exceed 5 pp.", size=10)
    fig.savefig(args.output, dpi=175)


if __name__ == "__main__":
    main()
