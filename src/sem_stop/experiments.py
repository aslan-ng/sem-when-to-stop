"""Specimen-held-out evaluation of sequential acquisition policies."""

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, Replay, iou

from .environment import Episode
from .evaluation import UPSTREAM_COMMIT
from .policies import DeterministicPolicy, Policy, PrunedLegacyPolicy
from .segmentation import MeasurementSettings
from .uncertainty import RiskModel, fit_thresholds

CONTROLS = ("deterministic", "legacy-pruned")


def _score(episode: Episode, dataset: Dataset, region: dict) -> dict:
    """Read the held-out reference only after the decision is locked."""
    decision = episode.decision
    if decision is None:
        raise RuntimeError("Missing decision")
    truth = dataset.label(region["roi"])
    reference = float(truth.mean())
    prediction = None
    risk = {}
    if decision.accepted:
        prediction = episode.measured[decision.view].prediction(decision.method)
        risk = episode.risks[decision.view][decision.method]
    return {
        "specimen": region["specimen"],
        "roi": region["roi"],
        "accepted": decision.accepted,
        "reason": decision.reason,
        "view": decision.view,
        "method": decision.method,
        "prediction_fraction": prediction.fraction if prediction else None,
        "reference_fraction": reference,
        "estimated_mae_pp": risk.get("mae_pp"),
        "training_hits": risk.get("hits"),
        "fallback": decision.fallback,
        "error_pp": abs(prediction.fraction - reference) * 100 if prediction else None,
        "iou": iou(prediction.mask, truth) if prediction else None,
        "cost_proxy": episode.cost,
        "requested": ";".join(episode.observed),
        "n_observations": len(episode.observed),
    }


def run_policy(
    data: Path, results: Path, config: Path, name: str, vision: bool = False
) -> Path:
    """Save one fresh run of one policy across every specimen fold."""
    settings = yaml.safe_load(config.read_text())
    if name not in CONTROLS and name not in settings["models"]:
        raise ValueError("Model must be listed in the experiment configuration")
    if vision and name in CONTROLS:
        raise ValueError("Vision is a Qwen option")
    if name == "legacy-pruned":
        if "max_noise_ratio" not in settings:
            raise ValueError(
                "The legacy control needs max_noise_ratio from configs/legacy.yaml"
            )
        measurements = MeasurementSettings()
    else:
        measurements = MeasurementSettings(**settings["measurement"])
    for key in ("extra_dwell_us", "tolerance_pp"):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if type(settings["max_steps"]) is not int or settings["max_steps"] < 1:
        raise ValueError("Use a positive step limit")
    tolerance = settings["tolerance_pp"]
    policy_name = (
        name if name in CONTROLS else name + ("-vision" if vision else "-numeric")
    )
    dataset = Dataset(data)
    source = "demo" if dataset.synthetic else "hcci"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = (
        results
        / f"{source}-v0.2.0-{policy_name.replace(':', '-')}-{stamp}-{uuid4().hex[:8]}"
    )
    run.mkdir(parents=True, exist_ok=False)
    print(f"Saving {policy_name} to {run}", flush=True)
    metadata = {
        "policy": policy_name,
        "version": "0.2.0",
        "data": str(data),
        "synthetic_demo": dataset.synthetic,
        "upstream_commit": UPSTREAM_COMMIT,
        "config": settings,
    }
    (run / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    rows = []
    with (
        (run / "traces.jsonl").open("x") as traces,
        (run / "roi_results.csv").open("x", newline="") as csvfile,
    ):
        for held, train, test in dataset.folds():
            models = fit_thresholds(train, dataset)
            risk = RiskModel.fit(train, dataset, measurements, tolerance)
            for region in test:
                low_us = 1e6 * region["views"]["bse_low"]["dwell_s"]
                height, width = region["crop_yxhw"][-2:]
                budget = (low_us + settings["extra_dwell_us"]) * height * width
                episode = Episode(Replay(region, dataset.image, budget), models, risk)
                policy: Policy
                model = None
                if name == "deterministic":
                    policy = DeterministicPolicy(measurements.min_hits)
                elif name == "legacy-pruned":
                    policy = PrunedLegacyPolicy(tolerance, settings["max_noise_ratio"])
                else:
                    from .agent import AgentPolicy
                    from .models import OllamaModel

                    model = OllamaModel(name, episode, vision, settings["options"])
                    policy = AgentPolicy(model, settings["max_steps"], tolerance)
                policy.decide(episode)
                row = {
                    "policy": policy_name,
                    "held_out_specimen": held,
                    **_score(episode, dataset, region),
                    "inference_s": model.seconds if model else 0.0,
                }
                if not rows:
                    writer = csv.DictWriter(csvfile, fieldnames=list(row))
                    writer.writeheader()
                rows.append(row)
                writer.writerow(row)
                csvfile.flush()
                traces.write(
                    json.dumps(
                        {"roi": region["roi"], "events": episode.trace}, allow_nan=False
                    )
                    + "\n"
                )
                traces.flush()
                print(
                    f"{len(rows)}/{len(dataset.regions)} {row['roi']} {row['requested']} accepted={row['accepted']}",
                    flush=True,
                )

    summary = {
        "synthetic_demo": dataset.synthetic,
        "tolerance_pp": tolerance,
        "policies": summarize(rows, tolerance),
        "accepted_count": sum(r["accepted"] for r in rows),
        "wrong_stop_count": sum(
            r["accepted"] and r["error_pp"] > tolerance for r in rows
        ),
        "observations": sum(r["n_observations"] for r in rows),
        "inference_s": sum(r["inference_s"] for r in rows),
        "fallback_abstentions": sum(r["fallback"] for r in rows),
    }
    (run / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary["policies"][policy_name], indent=2))
    return run
