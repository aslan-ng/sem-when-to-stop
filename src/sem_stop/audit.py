"""Offline diagnostics only. Never import this module from a policy."""

import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import yaml

from reliable_sem.core import Dataset, iou

from .segmentation import MeasurementSettings
from .tools import METHODS, measure_carbide_fraction
from .uncertainty import RiskModel, fit_thresholds


def summarize_candidates(rows: list[dict], tolerance_pp: float) -> dict:
    """Compute absolute errors at fixed inputs and the hindsight availability ceiling."""
    metrics = {}
    for view in sorted({row["view"] for row in rows}):
        metrics[view] = {}
        for method in METHODS:
            group = [r for r in rows if r["view"] == view and r["method"] == method]
            # The official folds each contain exactly four regions.
            metrics[view][method] = {
                "mae_pp": float(np.mean([r["error_pp"] for r in group])),
                "iou": float(np.mean([r["iou"] for r in group])),
                "within_tolerance": sum(r["error_pp"] <= tolerance_pp for r in group),
            }

    ceilings = {}
    for views in [
        ("bse_low",),
        ("bse_low", "se_low"),
        ("bse_low", "bse_high"),
        ("bse_low", "se_low", "bse_high"),
        ("bse_low", "se_low", "se_high"),
        ("bse_low", "se_low", "bse_high", "se_high"),
    ]:
        ceilings["+".join(views)] = {
            name: len(
                {
                    r["roi"]
                    for r in rows
                    if r["view"] in views
                    and r["method"] in methods
                    and r["error_pp"] <= tolerance_pp
                }
            )
            for name, methods in (
                ("original", ("fitted", "otsu")),
                ("expanded", METHODS),
            )
        }
    initial = [r for r in rows if r["view"] == "bse_low"]
    reliability = {}
    for hits in sorted({r["training_hits"] for r in initial}):
        group = [r for r in initial if r["training_hits"] == hits]
        reliability[hits] = {
            "candidates": len(group),
            "within_tolerance": sum(r["error_pp"] <= tolerance_pp for r in group),
        }
    return {
        "fixed_view": metrics,
        "regions_with_any_accurate_candidate": ceilings,
        "low_bse_by_training_hits": reliability,
    }


def audit_measurements(data: Path, results: Path, config: Path) -> Path:
    """Score all methods and views separately from budget-limited policy runs."""
    settings = yaml.safe_load(config.read_text())
    measurement = MeasurementSettings(**settings["measurement"])
    dataset = Dataset(data)
    rows = []
    for specimen, train, test in dataset.folds():
        models = fit_thresholds(train, dataset)
        risk = RiskModel.fit(train, dataset, measurement, settings["tolerance_pp"])
        for region in test:
            roi = region["roi"]
            measured = {
                view: measure_carbide_fraction(
                    dataset.image(roi, view), view, models, measurement
                )
                for view in region["views"]
            }
            initial, _ = risk.estimate_measurement_risk(
                {"bse_low": measured["bse_low"]}, {}
            )
            reference = dataset.label(roi)
            for view, m in measured.items():
                for method, prediction in m.predictions.items():
                    rows.append(
                        {
                            "specimen": specimen,
                            "roi": roi,
                            "view": view,
                            "method": method,
                            "training_hits": initial[view][method]["hits"]
                            if view == "bse_low"
                            else None,
                            "fraction": prediction.fraction,
                            "error_pp": 100
                            * abs(prediction.fraction - float(reference.mean())),
                            "iou": iou(prediction.mask, reference),
                        }
                    )
    report = {
        "synthetic_demo": dataset.synthetic,
        "config": settings,
        "data": str(data),
        "scope": "Evaluator only. Counts of regions with any accurate candidate are hindsight upper bounds.",
        **summarize_candidates(rows, settings["tolerance_pp"]),
    }
    source = "demo" if dataset.synthetic else "hcci"
    run = results / f"{source}-candidate-audit-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    with (run / "candidates.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (run / "audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return run
