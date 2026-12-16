"""Plot completed public HCCI summaries side by side, without pooling folds."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure

CONTROLS = {
    "training_mean": "Training mean",
    "always_low": "Low BSE",
    "always_high": "Low + high BSE",
    "random_upgrade": "Random upgrades",
    "quality_gate": "Quality gate",
    "quality_gate_abstain": "Gate with abstention",
}


def read_metrics(paths: list[Path]) -> dict[str, dict]:
    """Require a single completed run per policy and one evaluation tolerance."""
    rows = {}
    tolerances = set()
    for path in paths:
        summary = json.loads((path / "summary.json").read_text())
        tolerances.add(summary["tolerance_pp"])
        if summary["synthetic_demo"]:
            raise ValueError("Provide only public HCCI runs")
        policies = summary["policies"]
        run_file = path / "run.json"
        version = ""
        if run_file.is_file():
            # The initial release did not store a version in run.json.
            version = "v" + json.loads(run_file.read_text()).get("version", "0.1.0")
        order = [p for p in CONTROLS if p in policies]
        order.extend(p for p in policies if p not in CONTROLS)
        for policy in order:
            stats = policies[policy]
            if stats["n_rois"] != 12 or len(stats["per_specimen"]) != 3:
                raise ValueError("Expected 12 regions in three folds")
            if policy in CONTROLS:
                label = CONTROLS[policy]
                if policy != "training_mean":
                    label += " · " + summary["method"].capitalize()
            elif policy == "deterministic":
                label = "Deterministic"
            elif policy == "legacy-pruned":
                label = "Original rule, early stop"
            else:
                label = (
                    policy.replace("qwen3.5:", "Qwen 3.5 ")
                    .replace("b-", "B-")
                    .replace("-numeric", " numeric")
                    .replace("-vision", " visual")
                )
            if version:
                label += " · " + version
            if label in rows:
                raise ValueError(f"Duplicate policy {label}")
            rows[label] = stats
    if len(tolerances) != 1:
        raise ValueError("Use the same error tolerance for all runs")
    return rows


def plot(rows: dict[str, dict], output: Path) -> None:
    """Render aligned measures, retaining undefined error at zero coverage."""
    fig = Figure(figsize=(14, 3.0 + 0.45 * len(rows)))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.255, right=0.98, top=0.78, bottom=0.16, wspace=0.15)
    ink = "#142d40"
    fig.text(
        0.035,
        0.92,
        "SEM acquisition decisions on held-out specimens",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.864,
        "HCCI    /    12 regions    /    3 specimen folds    /    Coverage shows within tolerance (green) and wrong stops (red)",
        fontsize=11,
        color="#426176",
    )
    columns = [
        ("Accepted MAE (pp)", "mae_pp", 1),
        ("Mean cost (million µs × pixels)", "cost_proxy", 1e-6),
        ("Accepted coverage", "coverage", 100),
    ]
    for axis, (title, key, factor) in zip(axes, columns, strict=True):
        axis.set_title(title, loc="left", weight="bold", color=ink, fontsize=11, pad=14)
        values = [
            row[key] * factor if row[key] is not None else None for row in rows.values()
        ]
        scale = 100 if key == "coverage" else max(1, max(v or 0 for v in values))
        axis.set(xlim=(0, 1.32 * scale), ylim=(len(rows) - 0.5, -0.5))
        axis.set_axis_off()
        for y, (name, value) in enumerate(zip(rows, values, strict=True)):
            color = "#2164a4" if "v0.2.0" in name else "#54758e"
            if axis is axes[0]:
                axis.text(
                    -0.05 * scale,
                    y,
                    name,
                    ha="right",
                    va="center",
                    color=ink,
                    fontsize=10,
                )
            axis.barh(y, scale, height=0.42, color="#edf2f5")
            if key == "coverage":
                wrong = rows[name]["wrong_stop_fraction_of_all"] * 100
                correct = value - wrong
                axis.barh(y, correct, height=0.42, color="#00786b")
                axis.barh(y, wrong, left=correct, height=0.42, color="#be4d38")
            else:
                axis.barh(y, value or 0, height=0.42, color=color)
            label = (
                "undefined"
                if value is None
                else (f"{value:.1f}%" if key == "coverage" else f"{value:.2f}")
            )
            axis.text(
                (value or 0) + 0.035 * scale,
                y,
                label,
                va="center",
                color=ink,
                fontsize=10,
            )
    fig.text(
        0.035,
        0.085,
        "Errors average accepted regions within each specimen, then average nonempty folds. Read error together with coverage.",
        color=ink,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.045,
        "Cost includes all requested views, even on abstentions. The batch controls and sequential policies can spend different amounts.",
        color=ink,
        fontsize=10,
    )
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs", type=Path, nargs="+", help="Directories containing summary.json"
    )
    parser.add_argument("--output", type=Path, required=True, help="New PNG path")
    args = parser.parse_args()
    plot(read_metrics(args.runs), args.output)
