"""Draw the five figures of the final report from the saved results of both tracks.

Run from the repository root: python sem_cv/report/figures.py
Trains nothing and types in no result. Figure 5 also needs the prepared images and the score
maps that `micronet.py` and `ensembles.py` keep in `sem_cv/.cache/`. It is skipped without them.
"""

from __future__ import annotations

import csv
import itertools
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TRACK, ROOT = HERE.parent, HERE.parents[1]
OUT = HERE / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(TRACK / ".cache" / "matplotlib"))
sys.dont_write_bytecode = True

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# One meaning per color: grey = classical models, blue = uses a MicroNet network.
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e4e4e4", "#f1f1f1"
CLASSICAL, NETWORK, WRONG, RANGE = "#666666", "#257de0", "#f47230", "#c9c9c9"
SHAPES = {"AsCast": "o", "Q980_0h_WC": "s", "Q980_9h_AC": "^"}
TOLERANCE = 5.0
LEGAL = [f"random_{k}" for k in (1, 2, 3, 4)]  # the four legal purchases in one batch


# ---------------------------------------------------------------------------
# Saved rows and the official averages
# ---------------------------------------------------------------------------
def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        r["prediction"], r["reference"] = float(r["prediction"]), float(r["reference"])
        r["signed"] = 100 * (r["prediction"] - r["reference"])
        r["cost"] = float(r["cost_us_per_px"])
        r["iou"] = float(r["iou"]) if r.get("iou") else None
        r["accepted"] = r.get("accepted", "True") == "True"
    return rows


def group(rows: list[dict], key: str = "policy") -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def describe(rows: list[dict]) -> dict:
    """First the mean within each specimen, then over the specimens."""
    parts = group([r for r in rows if r["accepted"]], "specimen")
    by = {s: mean(abs(r["signed"]) for r in g) for s, g in sorted(parts.items())}
    kept = [r for g in parts.values() for r in g]
    masks = all(r["iou"] is not None for r in kept)
    return {
        "mae": mean(by.values()),
        "by_specimen": by,
        "accepted": len(kept),
        "wrong": sum(abs(r["signed"]) > TOLERANCE for r in kept),
        "iou": mean(mean(r["iou"] for r in g) for g in parts.values()) if masks else None,
        "cost": mean(r["cost"] for r in rows),
    }


def all_plans(groups: dict[str, list[dict]]) -> list[dict]:
    """The 64 purchase plans with the same cost: four legal choices in each of three batches."""
    names = sorted({r["specimen"] for r in groups["random_1"]})
    part = {(p, s): [r for r in groups[p] if r["specimen"] == s] for p in LEGAL for s in names}
    return [
        describe([r for p, s in zip(plan, names, strict=True) for r in part[p, s]])
        for plan in itertools.product(LEGAL, repeat=len(names))
    ]


# ---------------------------------------------------------------------------
# Shared look. Every figure is 8.8 inches wide, so its text stays readable on an A4 page.
# ---------------------------------------------------------------------------
WIDE = 8.8


def tidy(ax, grid: str = "x") -> None:
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    for side in ax.spines:
        ax.spines[side].set_visible(side == "bottom")
        ax.spines[side].set_color(GRID)


def title(ax, text: str, pad: float = 7) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=9.2, weight="bold", pad=pad)


def head(fig, text: str, note: str) -> None:
    inch = 1 / fig.get_figheight()
    fig.text(0.012, 1 - 0.10 * inch, text, ha="left", va="top", color=INK, fontsize=11.2, weight="bold")
    fig.text(0.012, 1 - 0.36 * inch, note, ha="left", va="top", color=MUTED, fontsize=8.2)


def room(fig, left: float, right: float, top: float, bottom: float, **gaps) -> None:
    """Margins in inches."""
    wide, high = fig.get_size_inches()
    fig.subplots_adjust(left=left / wide, right=1 - right / wide, top=1 - top / high, bottom=bottom / high, **gaps)


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    options = {"pil_kwargs": {"quality": 90}} if name.endswith(".jpg") else {"metadata": {"Software": None}}
    fig.savefig(OUT / name, dpi=220, facecolor="white", **options)
    plt.close(fig)
    print("wrote", (OUT / name).relative_to(ROOT).as_posix())


def look(color: str, filled: bool, size: float) -> dict:
    if filled:
        return {"ls": "", "ms": size, "color": color, "mec": "white", "mew": 1}
    return {"ls": "", "ms": size - 1.3, "mfc": "white", "mec": color, "mew": 1.7}


def dot(ax, x: float, y: float, color: str, filled: bool = True, size: float = 7.5) -> None:
    ax.plot(x, y, "o", zorder=4 if filled else 3, **look(color, filled, size))


def legend(ax, columns: int, above: float = 0.99, **options) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, above), ncols=columns, frameon=False, fontsize=8,
              labelcolor=MUTED, borderpad=0.2, **{"handletextpad": 0.2, "columnspacing": 1.2, **options})  # fmt: skip


# ---------------------------------------------------------------------------
# Figure 1: accuracy of every approach
# ---------------------------------------------------------------------------
METHODS = [  # policy, label, role
    ("early_fusion", "Joined BSE + SE features, ExtraTrees", "original"),
    ("se_extratrees", "SE only, ExtraTrees", ""),
    ("se_forest", "SE only, multiscale Random Forest", ""),
    ("se_ensemble", "SE only, both classical models", ""),
    ("equal_detectors", "Late fusion, 50% BSE + 50% SE", ""),
    ("late_fusion", "Late fusion, 25% BSE + 75% SE", "recommended without PyTorch"),
    ("resnet18", "SE only, frozen ResNet-18", ""),
    ("micronet", "SE only, fine-tuned MicroNet", "locked primary test"),
    ("micronet_fused", "25% BSE + 75% MicroNet", "recommended with PyTorch"),
    ("mixed_fusion.micronet", "25% BSE, 37.5% classical SE, 37.5% MicroNet", "strongest secondary analysis"),
    ("area_late_fusion.micronet", "Mean of two areas: late fusion and MicroNet", "lowest observed error"),
]


def accuracy(arms: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(WIDE, 5.25))
    room(fig, 3.05, 1.72, 1.06, 0.46)
    base = arms["training_mean"]["mae"]
    ax.axvline(base, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(base - 0.25, -0.74, f"training mean, no image: {base:.1f}", ha="right", va="center", color=MUTED, fontsize=7.8)
    side = ax.get_yaxis_transform()
    for y, (name, label, role) in enumerate(METHODS):
        soft, hard = arms[f"{name}/soft"], arms.get(f"{name}/hard")
        color = NETWORK if "micronet" in name or "resnet18" in name else CLASSICAL
        dot(ax, soft["mae"], y + (0.16 if hard else 0), color, filled=False)
        if hard:
            dot(ax, hard["mae"], y - 0.16, color)
        ax.text(-0.02, y - (0.16 if role else 0), label, transform=side, ha="right", va="center", color=INK, fontsize=8.6)
        ax.text(-0.02, y + 0.26, role, transform=side, ha="right", va="center", color=MUTED, fontsize=7.6)
        inside = [str(x["accepted"] - x["wrong"]) if x else "-" for x in (hard, soft)]
        for x, text in zip((1.10, 1.235, 1.385), (*inside, f"{hard['iou']:.2f}" if hard else "-"), strict=True):
            ax.text(x, y, text, transform=side, ha="center", va="center", color=INK, fontsize=8.8)
    for x, y, text in ((1.10, -0.74, "mask"), (1.235, -0.74, "mean"), (1.385, -0.90, "Mask\nIoU"), (1.1675, -1.13, "Within 5 pp")):
        ax.text(x, y, text, transform=side, ha="center", va="center", color=MUTED, fontsize=7.8)
    for color, label in ((CLASSICAL, "classical"), (NETWORK, "with a network")):
        ax.plot([], [], "o", label=f"{label}, mask area", **look(color, True, 7.5))
        ax.plot([], [], "o", label=f"{label}, mean score", **look(color, False, 7.5))
    legend(ax, 2)
    ax.set(xlim=(0, 18), ylim=(len(METHODS) - 0.45, -1.1), yticks=[])
    ax.set_xlabel("Mean area error (percentage points)", color=MUTED, fontsize=8.4)
    tidy(ax)
    head(fig, "Separate detector models and a pretrained network lowered the error",
         "The same 12 regions, two fast images each (0.8 µs/pixel). All comparisons are exploratory.")  # fmt: skip
    save(fig, "accuracy.png")


# ---------------------------------------------------------------------------
# Figure 2: cost, coverage and stopping
# ---------------------------------------------------------------------------
def tradeoff(original: dict, arms: dict, policies: dict) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 4.5), width_ratios=(1.32, 1))
    room(fig, 0.42, 0.14, 1.12, 0.46, wspace=0.42)
    full, plans = policies["1.0"]
    errors, base = [p["mae"] for p in plans], arms["training_mean"]["mae"]
    ax.plot([0.97, 18], [base, base], color=MUTED, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(1.0, base - 0.22, f"training mean, no image: {base:.1f}", va="top", color=MUTED, fontsize=7.8)
    ax.plot([0.6, 0.6], [min(errors), max(errors)], color=RANGE, lw=7, solid_capstyle="butt", zorder=2)
    for m, label, color, shift, align in (
        (original["bse_low"], "fast BSE only", CLASSICAL, (0, 7), ("center", "bottom")),
        (original["bse_low_plus_se_low"], "joined features (original)", CLASSICAL, (8, 1), ("left", "center")),
        (arms["late_fusion/hard"], "classical late fusion", CLASSICAL, (8, 0), ("left", "center")),
        (arms["micronet_fused/hard"], "25% BSE + 75% MicroNet", NETWORK, (8, 0), ("left", "center")),
        (original["bse_low_then_high"], "slow BSE", CLASSICAL, (0, -7), ("center", "top")),
    ):
        dot(ax, m["cost"], m["mae"], color, size=8.5)
        ax.annotate(f"{label}: {m['mae']:.1f}" if align[0] == "left" else f"{label}\n{m['mae']:.1f}", (m["cost"], m["mae"]), shift,
                    textcoords="offset points", ha=align[0], va=align[1], color=INK, fontsize=8)  # fmt: skip
    ax.plot(0.6, mean(errors), "_", ms=13, color=INK, mew=1.8, zorder=5)
    for name, label, shift in (("risk", "Risk", 4), ("gain", "Gain", -3), ("random", "64 plans, mean", 0), ("disagreement", "Disagreement", 0)):
        value = mean(errors) if name == "random" else full[name]["mae"]
        if name != "random":
            ax.plot(0.6, value, "D", ms=5.5, color=CLASSICAL, mec="white", mew=0.9, zorder=4)
        ax.annotate(f"{label}: {value:.1f}", (0.6, value), (-9, shift), textcoords="offset points",
                    ha="right", va="center", color=INK, fontsize=7.8)  # fmt: skip
    ax.set_xscale("log")
    ax.set(xlim=(0.15, 18), ylim=(0, 20), yticks=range(0, 21, 5))
    ax.set_xticks([], minor=True)
    ax.set_xticks([0.4, 0.6, 0.8, 10.4], ["0.4", "0.6", "0.8", "10.4"])
    ax.set_xlabel("Scan time (µs per pixel, logarithmic)", color=MUTED, fontsize=8.4)
    title(ax, "Mean area error (pp) and acquisition cost", pad=20)
    tidy(ax, "y")

    place, ticks = 0.0, []
    names = {"paired_everywhere": "SE everywhere (0.8)", "disagreement": "Disagreement (0.6)", "random": "64 plans, mean (0.6)",
             "gain": "Gain (0.6)", "risk": "Risk (0.6)"}  # fmt: skip
    for coverage, caption in (("1.0", "All 12 accepted"), ("0.75", "9 accepted, 3 handed back")):
        entry, plans = policies[coverage]
        bx.text(0, place - 0.12, caption, color=INK, fontsize=8, weight="bold", va="center", zorder=5,
                bbox={"fc": "white", "ec": "none", "pad": 1.2})  # fmt: skip
        place += 0.75
        for name, label in names.items():
            one = {k: mean(p[k] for p in plans) for k in ("wrong", "accepted")} if name == "random" else entry[name]
            right, left = one["accepted"] - one["wrong"], 12 - one["accepted"]
            spec = ".1f" if name == "random" else ".0f"
            for begin, size, color, ink in ((0, right, NETWORK, "white"), (right, one["wrong"], WRONG, INK), (one["accepted"], left, GRID, MUTED)):
                if size:
                    bx.barh(place, size, left=begin, height=0.68, color=color, ec="white", lw=1.4, zorder=3)
                    bx.text(begin + size / 2, place, format(size, ".0f" if color == GRID else spec),
                            ha="center", va="center", color=ink, fontsize=8, zorder=4)  # fmt: skip
            ticks.append((place, label))
            place += 0.84
        place += 0.5
    for color, label in ((NETWORK, "correct stop"), (WRONG, "wrong stop"), (GRID, "handed back")):
        bx.barh([0], [0], color=color, label=label)
    legend(bx, 3, 0.975, handlelength=0.9, handletextpad=0.4, columnspacing=1)
    bx.set(xlim=(0, 12), ylim=(place - 0.75, -0.6), xticks=range(0, 13, 3))
    bx.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    bx.set_xlabel("Regions", color=MUTED, fontsize=8.4)
    title(bx, "Stops with the classical late fusion", pad=20)
    tidy(bx)
    bx.tick_params(axis="y", colors=INK)
    head(fig, "A better measurement helped more than choosing where to buy the second image",
         "Grey bar: all 64 purchase plans of equal cost. Number after a rule: its cost in µs per pixel.")  # fmt: skip
    save(fig, "tradeoff.png")


# ---------------------------------------------------------------------------
# Figure 3: specimens and single regions
# ---------------------------------------------------------------------------
DECLARED = [  # method, label, color, filled marker. Each with the readout declared for it
    ("early_fusion/soft", "joined features (original)", CLASSICAL, False),
    ("late_fusion/hard", "classical late fusion", CLASSICAL, True),
    ("micronet/hard", "MicroNet, SE only", NETWORK, False),
    ("micronet_fused/hard", "25% BSE + 75% MicroNet", NETWORK, True),
]


def specimens(rows: dict[str, list[dict]], arms: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 3.45), width_ratios=(1.12, 1, 1, 1))
    room(fig, 0.88, 0.08, 1.26, 0.46, wspace=0.26)
    ax = axes[0]
    for k, specimen in enumerate(SHAPES):
        for j, (name, _, color, filled) in enumerate(DECLARED):
            value, y = arms[name]["by_specimen"][specimen], k * 1.25 + j * 0.25
            ax.plot([0, value], [y, y], color=GRID, lw=1.8, zorder=2)
            dot(ax, value, y, color, filled, size=6.8)
            ax.text(value + 1.3, y, f"{value:.1f}", va="center", color=INK, fontsize=7.4)
    ax.set(xlim=(0, 30), ylim=(3.48, -0.25), xticks=range(0, 31, 10))
    ax.set_yticks([k * 1.25 + 0.375 for k in range(3)], SHAPES)
    ax.set_xlabel("Mean area error (pp)", color=MUTED, fontsize=8.2)
    title(ax, "Error per specimen", pad=17)
    tidy(ax)
    ax.tick_params(axis="y", colors=INK)
    for _, label, color, filled in DECLARED:
        ax.plot([], [], "o", label=label, **look(color, filled, 7))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(0.002, 1 - 0.52 / 3.45), ncols=4,
               frameon=False, fontsize=8, labelcolor=MUTED, handletextpad=0.1, columnspacing=1.2)  # fmt: skip
    names = ("Original", "Classical late fusion", "BSE + MicroNet")
    for ax, (name, _, color, _), label in zip(axes[1:], (DECLARED[0], DECLARED[1], DECLARED[3]), names, strict=True):
        ax.fill_between([0, 70], [-5, 65], [5, 75], color=BAND, lw=0, zorder=0)
        ax.plot([0, 70], [0, 70], color=MUTED, lw=0.9, zorder=1)
        for r in rows[name]:
            ax.plot(100 * r["reference"], 100 * r["prediction"], SHAPES[r["specimen"]], ms=6, color=color,
                    mec="white", mew=0.9, zorder=3)  # fmt: skip
        ax.set(xlim=(0, 70), ylim=(0, 70), xticks=range(0, 61, 20), yticks=range(0, 61, 20), aspect="equal", anchor="N")
        ax.set_xlabel("Reference (%)", color=MUTED, fontsize=8.2)
        title(ax, label, pad=17)
        tidy(ax, "both")
        ax.text(0, 1.025, f"{arms[name]['accepted'] - arms[name]['wrong']} of 12 within 5 pp", transform=ax.transAxes,
                va="bottom", color=MUTED, fontsize=7.8)  # fmt: skip
    axes[1].set_ylabel("Predicted (%)", color=MUTED, fontsize=8.2, labelpad=1)
    for specimen, shape in SHAPES.items():
        axes[3].plot([], [], shape, ls="", ms=5.5, color=MUTED, mec="white", label=specimen)
    axes[3].legend(loc="lower right", frameon=False, fontsize=7, labelcolor=MUTED, handletextpad=0, borderpad=0, labelspacing=0.25)
    head(fig, "The error depends on the specimen, and AsCast stays the hardest",
         "Original: mean score. Others: mask area. This is the readout declared for each method. Grey band: within 5 pp.")  # fmt: skip
    save(fig, "specimens.png")


# ---------------------------------------------------------------------------
# Figure 4: complementary errors, and the rules against all equal-cost plans
# ---------------------------------------------------------------------------
def complementarity(rows: dict[str, list[dict]], measured: list[tuple[str, tuple]]) -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 4.25))
    room(fig, 1.08, 0.14, 1.24, 0.46, wspace=0.50)
    ax.axvspan(-TOLERANCE, TOLERANCE, color=BAND, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=1, zorder=1)
    classical = {r["roi"]: r for r in rows["se_ensemble/hard"]}
    place, ticks, last = 0.0, [], None
    for r in rows["micronet/hard"]:
        if r["specimen"] != last:
            place += 0.35 if last else 0
            ax.text(-0.025, place, r["specimen"], transform=ax.get_yaxis_transform(), ha="right", va="center",
                    color=MUTED, fontsize=7.8, weight="bold")  # fmt: skip
            place, last = place + 0.92, r["specimen"]
        a, b = classical[r["roi"]]["signed"], r["signed"]
        ax.plot([a, b], [place, place], color=RANGE, lw=1.4, zorder=2)
        dot(ax, a, place, CLASSICAL, size=7)
        dot(ax, b, place, NETWORK, size=7.4)
        ticks.append((place, r["roi"].removeprefix(f"{last}_").replace("_", " ")))
        place += 0.95
    ax.set(xlim=(-32, 32), ylim=(place - 0.3, -0.6))
    ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    ax.set_xlabel("Signed error of the mask area (pp)", color=MUTED, fontsize=8.4)
    ax.plot([], [], "o", label="classical, SE only", **look(CLASSICAL, True, 7))
    ax.plot([], [], "o", label="MicroNet, SE only", **look(NETWORK, True, 7.4))
    legend(ax, 2)
    title(ax, "Area error on the same fast SE images", pad=34)
    tidy(ax)
    ax.tick_params(axis="y", colors=INK)

    marks = {"disagreement": ("D", 5.8, "Disagreement"), "paired_everywhere": ("*", 10.5, "SE everywhere (0.8)"),
             "gain": ("s", 6, "Gain"), "risk": ("^", 7, "Risk")}  # fmt: skip
    for y, (label, (entry, plans)) in enumerate(measured):
        errors = [p["mae"] for p in plans]
        color = NETWORK if "MicroNet" in label else CLASSICAL
        bx.plot([min(errors), max(errors)], [y, y], color=RANGE, lw=9, solid_capstyle="butt", zorder=1)
        bx.plot(mean(errors), y, "|", ms=16, color=INK, mew=1.8, zorder=2)
        for name, (shape, size, _) in marks.items():
            if name in entry:  # the original program has no Disagreement rule
                bx.plot(entry[name]["mae"], y, shape, ms=size, color=color, mec="white", mew=0.9, zorder=4)
    bx.set(xlim=(0, 20), ylim=(len(measured) - 0.5, -0.5), xticks=range(0, 21, 5))
    bx.set_yticks(range(len(measured)), [n for n, _ in measured])
    bx.set_xlabel("Mean area error, all 12 accepted (pp)", color=MUTED, fontsize=8.4)
    bx.plot([], [], "|", ls="", ms=10, color=INK, mew=1.8, label="64 plans, mean")
    for shape, size, label in marks.values():
        bx.plot([], [], shape, ls="", ms=size, color=MUTED, mec="white", label=label)
    legend(bx, 3, columnspacing=0.9)
    title(bx, "Rules against all 64 plans of equal cost", pad=34)
    tidy(bx)
    bx.tick_params(axis="y", colors=INK)
    head(fig, "Both kinds of model make different errors, and the purchase rules stay weak",
         "Right: every saved purchase is kept and only the measurement changes. The MicroNet rows are a check in hindsight.")  # fmt: skip
    save(fig, "complementarity.png")


# ---------------------------------------------------------------------------
# Figure 5: one success and one failure on real images
# ---------------------------------------------------------------------------
def examples(rows: dict[str, list[dict]]) -> None:
    import numpy as np

    data, kept = TRACK / ".cache/processed", TRACK / ".cache/micronet"
    cases = [("Q980_0h_WC_Overview_Vilella", "Success"), ("AsCast_Overview_Vilella", "Failure")]
    networks = [kept / "predictions" / f"{roi}.npz" for roi, _ in cases]
    classical = [kept / "classical-maps" / f"{roi}.npz" for roi, _ in cases]
    if not all(p.exists() for p in networks + classical):
        print("skipped examples.jpg: the kept score maps are missing (run ensembles.py)")
        return
    saved = {(p, r["roi"]): r for p in ("late_fusion/hard", "micronet_fused/hard") for r in rows[p]}
    both, missed, extra = (np.array(c) for c in ((37, 125, 224), (244, 114, 48), (238, 127, 172)))
    fig, axes = plt.subplots(2, 4, figsize=(WIDE, 6.0))
    room(fig, 0.10, 0.10, 1.22, 0.34, wspace=0.04, hspace=0.21)
    for line, (roi, kind) in enumerate(cases):
        image = np.load(data / "images" / f"{roi}__se_low.npy").astype(float)
        truth = np.load(data / "labels" / f"{roi}.npy").astype(bool)
        low, high = np.percentile(image, [1, 99])
        grey = np.repeat((255 * np.clip((image - low) / (high - low), 0, 1))[..., None], 3, axis=2)
        maps, network = np.load(classical[line]), np.load(networks[line])
        bse = (maps["E bse_low"].astype(float) + maps["F bse_low"]) / 2
        se = (maps["E se_low"].astype(float) + maps["F se_low"]) / 2
        masks = {
            "late_fusion/hard": 0.25 * bse + 0.75 * se >= 0.5,
            "micronet_fused/hard": 0.25 * bse + 0.75 * network["micronet"].astype(float) >= 0.5,
        }
        tint = grey.copy()
        tint[truth] = 0.45 * grey[truth] + 0.55 * both
        panels = [(grey, f"{kind}, fast SE image", roi), (tint, "Reference mask", f"{100 * truth.mean():.1f}% carbide")]
        for name, label in (("late_fusion/hard", "Classical late fusion"), ("micronet_fused/hard", "25% BSE + 75% MicroNet")):
            mask, row = masks[name], saved[name, roi]
            if abs(mask.mean() - row["prediction"]) > 2e-5:  # maps are kept with fewer digits
                raise SystemExit(f"{roi}: the kept maps do not give the saved area of {name}")
            over = grey.copy()
            for where, color in ((mask & truth, both), (~mask & truth, missed), (mask & ~truth, extra)):
                over[where] = 0.45 * grey[where] + 0.55 * color
            panels.append((over, label, f"{100 * row['prediction']:.1f}%, error {row['signed']:+.1f} pp, IoU {row['iou']:.2f}"))
        for ax, (picture, name, text) in zip(axes[line], panels, strict=True):
            ax.imshow(picture.astype(np.uint8), interpolation="lanczos")
            ax.set_axis_off()
            ax.set_title(name, loc="left", color=INK, fontsize=8.6, weight="bold", pad=15)
            ax.text(0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom", color=MUTED, fontsize=7.6)
    for x, color, label in ((0.508, both, "found correctly"), (0.660, missed, "missed"), (0.760, extra, "marked by mistake")):
        fig.text(x, 1 - 0.62 / 6, "■", color=color / 255, fontsize=10, va="top")
        fig.text(x + 0.018, 1 - 0.635 / 6, label, color=MUTED, fontsize=8.2, va="top")
    head(fig, "MicroNet repairs one region and marks far too much in another",
         "Each tile is the central 1024 x 1024 pixel region. Contrast stretched for display.")  # fmt: skip
    fig.text(0.012, 0.016, "Images and masks: HCCI Microstructure Dataset v1, Bachmann, Stiefel, Müller and Mücklich, "
             "doi:10.5281/zenodo.21931379, CC BY 4.0. Cropped, contrast stretched, tinted.",
             color=MUTED, fontsize=7)  # fmt: skip
    save(fig, "examples.jpg")


def main() -> None:
    results = TRACK / "results"
    rows = group(read(results / "ensembles/roi_results.csv"))
    arms = {name: describe(part) for name, part in rows.items()}
    original = {name: describe(part) for name, part in group(read(results / "roi_results.csv")).items()}
    accuracy(arms)
    specimens(rows, arms)
    examples(rows)

    policy = ROOT / "sem_policy/results"
    if not (policy / "detector_policy/roi_results.csv").exists():
        print("skipped tradeoff.png and complementarity.png: the results of sem_policy are missing")
        return
    joined = read(policy / "roi_results.csv")
    saved = read(policy / "detector_policy/roi_results.csv")

    def policies(part: list[dict], coverage: str) -> tuple[dict, list[dict]]:
        groups = group([r for r in part if r["coverage_target"] == coverage])
        return {name: describe(g) for name, g in groups.items()}, all_plans(groups)

    frozen = [r for r in saved if r["comparison"] == "3 refitted rules"]

    def replace(method: str) -> list[dict]:
        """Keep every saved purchase and change only the measurement after a purchase."""
        new = {r["roi"]: r for r in rows[method]}
        return [{**r, **{k: new[r["roi"]][k] for k in ("prediction", "signed")}}
                if "se_low" in r["requested"].split(";") else r for r in frozen]  # fmt: skip

    tradeoff(original, arms, {c: policies(frozen, c) for c in ("1.0", "0.75")})
    complementarity(rows, [
        ("Joined features\n(original rules)", policies(joined, "1.0")),
        ("Classical late fusion\n(refitted rules)", policies(frozen, "1.0")),
        ("25% BSE + 75% MicroNet\nmask area", policies(replace("micronet_fused/hard"), "1.0")),
        ("25% BSE + 75% MicroNet\nmean score", policies(replace("micronet_fused/soft"), "1.0")),
    ])  # fmt: skip


if __name__ == "__main__":
    main()
