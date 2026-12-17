"""Build an offline evaluator from locked decisions. Never feed it to a policy."""

import base64
import csv
import json
from io import BytesIO
from math import isclose
from pathlib import Path

import numpy as np
from PIL import Image

from reliable_sem.core import Dataset, Replay, iou

from .stopping import LOW, SE, Estimators
from .tool_audit import audit


def png(pixels: np.ndarray, color: tuple[int, int, int] | None = None) -> str:
    """Keep the original crop resolution. Mask backgrounds are transparent."""
    if color is None:
        image = Image.fromarray(pixels)
    else:
        image = Image.new("RGBA", pixels.shape[::-1], color)
        image.putalpha(Image.fromarray(pixels.astype(np.uint8) * 255))
        image = image.convert("P", palette=Image.Palette.ADAPTIVE, colors=2)
    buf = BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def history(root: Path) -> list[dict]:
    """Load available earlier HCCI runs, skipping partial outputs and duplicate policies."""
    output = {}
    for path in sorted(
        root.glob("hcci-*/**/summary.json"), key=lambda p: p.stat().st_mtime
    ):
        folder = path.parent
        name = folder.name
        if name.startswith(("hcci-v0.5", "hcci-v0.7", "hcci-candidate")):
            continue
        doc = json.loads(path.read_text())
        if doc.get("synthetic_demo"):
            continue
        if name in ("otsu", "fitted"):
            version, experiment, policies = (
                "0.1",
                name.title() + " controls",
                doc["policies"],
            )
        elif name.startswith("hcci-v0.3.0-batch"):
            version, experiment, policies = (
                "0.3",
                "Two upgrades per four",
                doc["2"]["policies"],
            )
        elif name.startswith("hcci-v0.4.0-fusion"):
            version, experiment, policies = "0.4", "Low dwell", doc
        elif "policies" in doc:
            version = "0.2" if name.startswith("hcci-v0.2") else "0.1"
            experiment, policies = "Sequential", doc["policies"]
        else:
            continue
        for policy, stats in policies.items():
            if policy.startswith("random_") and policy not in (
                "random_17",
                "random_upgrade",
            ):
                continue
            output[version, experiment, policy] = {
                "version": version,
                "experiment": experiment,
                "policy": policy,
                "stats": stats,
                "run": str(folder.relative_to(root)),
            }
    return [output[k] for k in sorted(output)]


def reconstruct(ds: Dataset, config: dict) -> dict:
    """Rebuild masks with the original outer folds. Both views are evaluator assets."""
    regions = {}
    for held, train, test in ds.folds():
        print("Reconstructing", held, flush=True)
        model = Estimators.fit(train, ds, config)
        for region in test:
            roi = region["roi"]
            replay = Replay(region, ds.image)
            low = replay.request(LOW)
            bse = model.measure(low.image)
            replay.budget = replay.cost + config["extra_dwell_us"] * low.image.size
            high = replay.request(SE)
            se = model.measure(high.image, bse)
            truth = ds.label(roi)
            regions[roi] = {
                "specimen": held,
                "reference": float(truth.mean()),
                "iou": iou(se.mask, truth),
                "images": [png(low.image), png(high.image)],
                "mask": png(se.mask, (42, 243, 191)),
                "label": png(truth, (255, 179, 63)),
                "fractions": [bse.fraction, se.fraction],
                "costs": [float(low.accumulated_cost), float(high.accumulated_cost)],
                "dwell": [low.dwell_s * 1e6, high.dwell_s * 1e6],
                "episodes": {},
            }
    return regions


def check(value: float, expected: float, context: str) -> None:
    if not isclose(float(value), expected, abs_tol=1e-8):
        raise ValueError(f"{context} differs from reconstructed replay")


def verify_steps(steps: list, region: dict, row: dict) -> None:
    if len(steps) not in (1, 2):
        raise ValueError("Unexpected step count")
    for index, step in enumerate(steps):
        report = step["report"]
        if report["view"] != (LOW, SE)[index] or step["action"] not in (
            ("acquire",) if index < len(steps) - 1 else ("accept", "abstain")
        ):
            raise ValueError("Invalid acquisition sequence")
        check(report["fraction"], region["fractions"][index], "Trace fraction")
        check(report["cost_proxy"], region["costs"][index], "Trace cost")
    if (steps[-1]["action"] == "accept") != (row["accepted"] == "True"):
        raise ValueError("Inconsistent terminal decision")
    if row["requested"] != ";".join(s["report"]["view"] for s in steps):
        raise ValueError("Inconsistent acquisition history")
    check(row["cost_proxy"], region["costs"][len(steps) - 1], "CSV cost")
    check(
        row["prediction_fraction"], region["fractions"][len(steps) - 1], "CSV fraction"
    )
    check(row["reference_fraction"], region["reference"], "Reference")
    if len(steps) == 2:
        check(row["iou"], region["iou"], "Mask IoU")


def add_run(path: Path, regions: dict, policies: dict, config: dict) -> None:
    settings = json.loads((path / "settings.json").read_text())
    model = settings.pop("model")
    study = settings.pop("study", None)
    if settings != config:
        raise ValueError(f"Incompatible run settings in {path}")
    summary = json.loads((path / "summary.json").read_text())
    with (path / "roi_results.csv").open() as f:
        rows = {(r["roi"], r["policy"]): r for r in csv.DictReader(f)}
    traces = {}
    for line in (path / "traces.jsonl").read_text().splitlines():
        for episode in json.loads(line)["episodes"]:
            key = (episode["roi"], episode["policy"])
            if key in traces:
                raise ValueError("Duplicate trace")
            traces[key] = episode["steps"]
    counts = audit(path) if study else {}
    for name, stats in summary.items():
        if "/" in name:
            continue
        if name.endswith(("numeric", "vision")):
            title = f"Qwen {model.split(':')[-1].upper()} · {name.replace('_', ' ').title()}"
        elif name.startswith("gain_"):
            title = f"Gain > {name[5:]} pp"
        else:
            title = {"always_bse": "BSE only", "always_se": "Always SE"}[name]
        if title in policies:
            if stats != policies[title]["stats"] or name.endswith(
                ("numeric", "vision")
            ):
                raise ValueError(f"Conflicting runs for {title}")
            continue
        policies[title] = {
            "stats": stats,
            "run": path.name,
            "version": "0.7" if study else "0.5",
            "audit": counts.get(name),
        }
        for roi, region in regions.items():
            if name.startswith("always_"):
                # Fixed paths come from CSV, with no invented neighbor scores.
                views = rows[roi, name]["requested"].split(";")
                steps = [
                    {
                        "report": {
                            "view": view,
                            "cost_proxy": region["costs"][i],
                            "fraction": region["fractions"][i],
                        },
                        "action": "accept" if i == len(views) - 1 else "acquire",
                        "reason": "Fixed control. The acquisition path was set before measurement.",
                    }
                    for i, view in enumerate(views)
                ]
            else:
                steps = traces[roi, name]
            verify_steps(steps, region, rows[roi, name])
            region["episodes"][title] = steps


def replay_choices(policies: dict) -> list[dict]:
    """Map the short public menu onto existing recorded policy identifiers."""
    choices = []
    for key, title in (
        ("BSE only", "BSE Only"),
        ("Always SE", "Always Acquire SE"),
        ("Gain > 0 pp", "Rule-Based"),
    ):
        if key in policies:
            choices.append({"key": key, "title": title})
    for prefix, title in (("", "AI Agent"), ("Hybrid ", "AI Agent + Reliability Gate")):
        for size in ("4B", "9B"):
            for mode, label in (
                ("Vision", "Images + Measurements"),
                ("Numeric", "Measurements Only"),
            ):
                key = f"Qwen {size} · {prefix}{mode}"
                if key in policies:
                    choices.append(
                        {
                            "key": key,
                            "title": title,
                            "model": f"Qwen 3.5 · {size}",
                            "input": label,
                        }
                    )
    return choices


def collect(data: Path, root: Path, runs: list[Path] | None = None) -> dict:
    ds = Dataset(data)
    source = "synthetic" if ds.synthetic else "hcci"
    if not runs:
        latest = {}
        for path in sorted(
            root.glob(f"{source}-v0.[57].0-*/summary.json"),
            key=lambda p: p.stat().st_mtime,
        ):
            model = json.loads((path.parent / "settings.json").read_text())["model"]
            latest[path.parent.name.split("-")[1], model] = path.parent
        runs = list(latest.values())
    if not runs:
        raise ValueError(
            "No completed stopping run. Run python experiments/run_stopping.py first."
        )
    config = json.loads((runs[0] / "settings.json").read_text())
    config.pop("model")
    config.pop("study", None)
    if config["source"] != source:
        raise ValueError("Dataset and experiment source differ")
    regions = reconstruct(ds, config)
    policies = {}
    for path in runs:
        add_run(path, regions, policies, config)
    return {
        "source": source,
        "tolerance": config["tolerance_pp"],
        "regions": regions,
        "policies": policies,
        "choices": replay_choices(policies),
        "history": [] if ds.synthetic else history(root),
    }


def render(payload: dict, output: Path) -> None:
    template = Path(__file__).with_name("replay.html").read_text()
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as f:
        f.write(template.replace("__REPLAY_DATA__", data))
