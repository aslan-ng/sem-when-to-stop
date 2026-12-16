"""Check matched controls and compare stopping outcomes from saved runs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(paths: list[Path]) -> tuple[str, dict]:
    """Reject incompatible settings and check realized cost and acceptance by fold."""
    records = {}
    previous = None
    for path in paths:
        settings = json.loads((path / "settings.json").read_text())
        model = settings.pop("model")
        settings.pop("study", None)
        if previous is not None and settings != previous:
            raise ValueError("Incompatible experiment settings")
        previous = settings
        stats = json.loads((path / "summary.json").read_text())
        with (path / "roi_results.csv").open() as f:
            rows = list(csv.DictReader(f))
        for name, s in stats.items():
            if "/" in name:
                continue
            if name.endswith(("numeric", "vision")):
                title = f"{model.split(':')[-1].upper()} {name.replace('_', ' ')}"
            elif name.startswith("gain_"):
                title = f"Gain > {name.split('_')[-1]} pp"
            else:
                title = {"always_se": "Always SE", "always_bse": "BSE only"}[name]
            if title in records:
                if s != {
                    k: v
                    for k, v in records[title].items()
                    if k not in ("full", "sampled_plans")
                }:
                    raise ValueError("Inconsistent common control")
                continue
            if "random_mae_pp" in s:
                for seed in settings["random_seeds"]:
                    for arm in ("random", "random_full"):
                        random = stats[f"{name}/{arm}/{seed}"]
                        for a, b in zip(
                            s["per_specimen"], random["per_specimen"], strict=True
                        ):
                            expected = a["coverage"] if arm == "random" else 1
                            if (
                                a["specimen"] != b["specimen"]
                                or b["coverage"] != expected
                                or not np.isclose(
                                    a["cost_proxy"], b["cost_proxy"], rtol=1e-12
                                )
                            ):
                                raise ValueError("Unmatched control")
                s = s.copy()
                s["full"] = stats[name + "/full"]["mae_pp"]
                s["sampled_plans"] = len(
                    {
                        tuple(
                            r["roi"]
                            for r in rows
                            if r["policy"] == f"{name}/random/{seed}"
                            and r["observations"] == "2"
                        )
                        for seed in settings["random_seeds"]
                    }
                )
            records[title] = s
    return previous["source"], records


def plot(source: str, records: dict, output: Path) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, max(5, len(records) * 0.49)),
        layout="constrained",
        sharey=True,
    )
    fig.suptitle(
        f"{source.upper()}   /   Selective stopping across three specimens",
        weight="bold",
    )
    y = np.arange(len(records))
    axes[0].set_yticks(y, list(records))
    axes[0].invert_yaxis()
    for ax, key, label, scale in zip(
        axes,
        ("cost_proxy", "coverage", "mae_pp"),
        ("Mean proxy cost (millions)", "Coverage (%)", "Accepted MAE (pp)"),
        (1e-6, 100, 1),
        strict=True,
    ):
        for i, s in enumerate(records.values()):
            if s[key] is None:
                ax.text(0, i, "No accepts", va="center")
                continue
            value = s[key] * scale
            ax.barh(
                i,
                value,
                height=0.58,
                color={
                    "coverage": "#347398",
                    "cost_proxy": "#37615b",
                    "mae_pp": "#a84d26",
                }[key],
            )
            ax.annotate(
                f"{value:.2f}" if key != "coverage" else f"{value:.0f}%",
                (value, i),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
            )
        ax.set_title(label)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.30)
        ax.tick_params(axis="y", length=0)
    with output.open("xb") as f:
        fig.savefig(f, format="png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    source, records = compare(args.runs)
    for label, s in records.items():
        print(label, json.dumps({k: v for k, v in s.items() if k != "per_specimen"}))
    if args.plot:
        plot(source, records, args.plot)
