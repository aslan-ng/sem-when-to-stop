"""Render held-out area calibration comparisons as an English PNG."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with (args.run / "summary.csv").open() as source:
        table = {
            (r["trial"], r["readout"]): r
            for r in csv.DictReader(source) if r["view"] == "dual"
        }
    with (args.run / "paired_deltas.csv").open() as source:
        paired = [
            r for r in csv.DictReader(source)
            if (r["trial"], r["view"], r["readout"])
            == ("Helios NanoLab seed 17", "dual", "soft_platt")
        ]
    paired.sort(key=lambda r: float(r["hard_error_pp"]))
    assert len(paired) == 12

    plt.rcParams.update({
        "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "#f3f6f4", "axes.facecolor": "#f3f6f4",
        "text.color": "#18322b", "axes.labelcolor": "#234038",
        "xtick.color": "#344a43", "ytick.color": "#344a43",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 6.4))
    fig.subplots_adjust(left=.085, right=.97, top=.75, bottom=.22, wspace=.45)
    fig.text(.085, .91, "SEM-STOP | Can pixel probabilities improve area estimates?", size=21, weight="bold")
    fig.text(.085, .855, "Same BSE + SE images and detector weights. All 12 regions reported in every run.", size=11)
    methods = [
        ("hard_reference", "Hard mask", "#477568"),
        ("soft_raw", "Raw probabilities", "#8d693b"),
        ("soft_platt", "Platt calibrated", "#5165b3"),
    ]
    for offset, (key, label, color) in enumerate(methods):
        records = [table[f"Helios NanoLab seed {seed}", key] for seed in (17, 41, 73)]
        xs = np.arange(3) + (offset - 1) * .24
        heights = [float(r["mae_pp"]) for r in records]
        left.bar(xs, heights, width=.21, color=color, label=label)
        for x, y, record in zip(xs, heights, records, strict=True):
            left.annotate(f'{record["within_5"]}/12', (x, y), xytext=(0, 3),
                          textcoords="offset points", ha="center", size=8)
    left.set_title("Area error and counts by seed", loc="left", weight="bold")
    left.set_xticks(range(3), ["Seed 17", "Seed 41", "Seed 73"])
    left.set_ylabel("Mean absolute error (percentage points)")
    left.set_ylim(0, left.get_ylim()[1] * 1.10)
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False, ncol=3, fontsize=8.5)

    x = np.array([float(r["hard_error_pp"]) for r in paired])
    y = np.array([float(r["method_error_pp"]) for r in paired])
    lim = max(x.max(), y.max()) * 1.11
    right.plot([0, lim], [0, lim], "--", color="#6d8179", linewidth=1)
    right.axvline(5, color="#849a91", linewidth=.8)
    right.axhline(5, color="#849a91", linewidth=.8)
    right.scatter(x, y, c=np.where(y <= x, "#237666", "#b56343"), s=45, zorder=3)
    right.set(xlim=(0, lim), ylim=(0, lim), xlabel="Hard-mask error (pp)", ylabel="Platt-calibrated error (pp)")
    right.set_title("Paired errors on the 12 regions (seed 17)", loc="left", weight="bold")
    right.text(.96, .05, "Below diagonal = improved", transform=right.transAxes, ha="right", fontsize=9)
    fig.text(.085, .08, "Bar labels count estimates with error at most 5 pp. The 5 pp boundaries are marked on the paired plot.", size=10)
    fig.text(.085, .048, "Calibration used cross-fitted predictions from training specimens only.", size=10)
    fig.savefig(args.output, dpi=172)


if __name__ == "__main__":
    main()
