"""Offline only. Enumerate equal-budget choices from completed batch scores."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def audit(path: Path) -> dict:
    """Use endpoint errors to enumerate every allocation independently per fold."""
    with (path / "roi_results.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["policy"] == "gain" and r["upgrades"] in {"0", "4"}
        ]
    errors = {
        (r["specimen"], int(r["index"]), int(r["upgrades"])): float(r["error_pp"])
        for r in rows
    }
    specimens = sorted({r["specimen"] for r in rows})
    if len(errors) != 24 or len(rows) != 24 or len(specimens) != 3:
        raise ValueError("Need both endpoint budgets for all 12 regions")
    results = {}
    for k in range(5):
        folds = []
        for name in specimens:
            folds.append(
                [
                    sum(errors[name, i, 4 if i in selected else 0] for i in range(4))
                    / 4
                    for selected in itertools.combinations(range(4), k)
                ]
            )
        scores = np.mean(list(itertools.product(*folds)), axis=1)
        results[k] = {
            "allocations": len(scores),
            "best_pp": float(scores.min()),
            "uniform_mean_pp": float(scores.mean()),
            "worst_pp": float(scores.max()),
        }
    return results


def plot(path: Path, bounds: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    summary = json.loads((path / "summary.json").read_text())
    settings = json.loads((path / "settings.json").read_text())
    budgets = range(5)
    costs = [summary[str(k)]["policies"]["gain"]["cost_proxy"] / 1e6 for k in budgets]
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    fig.suptitle(
        f"{settings['source'].upper()}   /   BSE pixel forest   •   full coverage",
        fontweight="bold",
    )
    ax.fill_between(
        costs,
        [bounds[k]["best_pp"] for k in budgets],
        [bounds[k]["worst_pp"] for k in budgets],
        color="#dde6ee",
        label="All possible allocations",
    )
    ax.plot(
        costs,
        [bounds[k]["uniform_mean_pp"] for k in budgets],
        color="#476479",
        ls="--",
        label="Exact random mean",
    )
    ax.plot(
        costs,
        [summary[str(k)]["policies"]["gain"]["mae_pp"] for k in budgets],
        color="#006b63",
        marker="o",
        label="Predicted gain",
    )
    ax.set(
        xlabel="Mean proxy cost per region (millions)",
        ylabel="Fraction MAE (pp)",
        title="Zero to four upgrades per specimen",
    )
    ax.legend(frameon=False, fontsize=9)
    half = summary["2"]
    names = [n for n in half["policies"] if not n.startswith("random_")]
    labels = [
        n.replace("qwen3.5:", "").replace("_", " ").replace("gain", "Predicted gain")
        for n in names
    ]
    values = [half["policies"][n]["mae_pp"] for n in names]
    values.append(half["random_distribution"]["mae_pp"]["mean"])
    labels.append("Random (20 seeds)")
    for i, v in enumerate(values):
        detail.scatter(v, i, color="#006b63" if i == 0 else "#a54826", s=55)
        detail.annotate(
            f"{v:.2f}", (v, i), xytext=(8, 0), textcoords="offset points", va="center"
        )
    detail.set_yticks(range(len(labels)), labels)
    detail.set(
        xlabel="Fraction MAE (pp)",
        title="Two upgrades per specimen",
        ylim=(len(labels) - 0.5, -0.5),
    )
    detail.margins(x=0.35)
    for axis in (ax, detail):
        axis.spines[["right", "top"]].set_visible(False)
        axis.grid(axis="x", alpha=0.18)
    with output.open("xb") as f:
        fig.savefig(f, format="png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    bounds = audit(args.run)
    print(json.dumps(bounds, indent=2))
    if args.plot:
        plot(args.run, bounds, args.plot)
