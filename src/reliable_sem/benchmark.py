"""Specimen-held-out benchmark with image-only policies and separate scoring."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from .core import Dataset, QualityGate, Replay, ThresholdModel, iou


def budget_matched_random(costs, selected, seed):
    """Random subset at exactly the same attainable budget; at most 4 held-out ROIs.

    Enumerate to avoid unequal frame sizes silently giving the random arm more cost.
    Among subsets with the same cost as the quality arm choose uniformly. The selected
    quality subset itself is a candidate, so a match always exists.
    """
    budget = sum(costs[i] for i in selected)
    candidates = []
    for bits in itertools.product((0, 1), repeat=len(costs)):
        subset = {i for i, bit in enumerate(bits) if bit}
        if np.isclose(sum(costs[i] for i in subset), budget, rtol=1e-12, atol=1e-6):
            candidates.append(subset)
    return candidates[int(np.random.default_rng(seed).integers(len(candidates)))]


def summarize(rows, tolerance_pp):
    """Equal ROI weight, then equal specimen weight; no tile/image pseudoreplication."""
    result = {}
    for policy in sorted({r["policy"] for r in rows}):
        selected = [r for r in rows if r["policy"] == policy]
        by_specimen = []
        for specimen in sorted({r["specimen"] for r in selected}):
            group = [r for r in selected if r["specimen"] == specimen]
            accepted = [r for r in group if r["accepted"]]
            by_specimen.append(
                {
                    "specimen": specimen,
                    "n_rois": len(group),
                    "coverage": len(accepted) / len(group),
                    "mae_pp": float(np.mean([r["error_pp"] for r in accepted]))
                    if accepted
                    else None,
                    "iou": float(np.mean([r["iou"] for r in accepted]))
                    if accepted and all(r["iou"] is not None for r in accepted)
                    else None,
                    "wrong_stop_fraction_of_all": sum(
                        r["error_pp"] > tolerance_pp for r in accepted
                    )
                    / len(group),
                    "wrong_stop_fraction_of_accepted": sum(
                        r["error_pp"] > tolerance_pp for r in accepted
                    )
                    / len(accepted)
                    if accepted
                    else None,
                    "cost_proxy": float(np.mean([r["cost_proxy"] for r in group])),
                }
            )

        def mean(key):
            values = [r[key] for r in by_specimen if r[key] is not None]
            return float(np.mean(values)) if values else None

        result[policy] = {
            "n_rois": len(selected),
            "per_specimen": by_specimen,
            **{
                k: mean(k)
                for k in [
                    "coverage",
                    "mae_pp",
                    "iou",
                    "wrong_stop_fraction_of_all",
                    "wrong_stop_fraction_of_accepted",
                    "cost_proxy",
                ]
            },
        }
    return result


def run(
    data_path,
    output,
    method="fitted",
    upgrade_fraction=0.5,
    tolerance_pp=5.0,
    seed=17,
    abstain=False,
):
    if not 0 <= upgrade_fraction <= 1:
        raise ValueError("Upgrade fraction must be in [0,1]")
    dataset = Dataset(data_path)
    rows = []
    pilot = []
    for held_out, train, test in dataset.folds():
        model = ThresholdModel(method).fit(train, dataset.image, dataset.label)
        gate = QualityGate().fit(train, dataset, method)
        assert held_out not in model.training_specimens | gate.training_specimens
        training_mean = float(np.mean([dataset.label(r["roi"]).mean() for r in train]))
        # Make initial observations for all ROIs. Their pixels/features alone determine upgrades.
        low_predictions = []
        for region in test:
            replay = Replay(region, dataset.image)
            observation = replay.request("bse_low")
            low_predictions.append(model.predict(observation.image, observation.view))
        scores = np.array([gate.error_score(p) for p in low_predictions])
        count = int(round(upgrade_fraction * len(test)))
        quality = set(np.argsort(-scores, kind="stable")[:count])
        costs = [
            r["views"]["bse_high"]["dwell_s"] * 1e6 * np.prod(r["crop_yxhw"][-2:])
            for r in test
        ]
        random = budget_matched_random(costs, quality, seed)
        policies = {
            "always_low": set(),
            "always_high": set(range(len(test))),
            "random_upgrade": random,
            "quality_gate": quality,
            "training_mean": set(),
        }
        if abstain:
            policies["quality_gate_abstain"] = quality
        for name, upgrades in policies.items():
            for i, region in enumerate(test):
                replay = Replay(region, dataset.image)
                low = replay.request(
                    "bse_low"
                )  # Always charge the already acquired low view.
                prediction = model.predict(low.image, low.view)
                if i in upgrades:
                    obs = replay.request("bse_high")
                    prediction = model.predict(obs.image, obs.view)
                fraction = (
                    training_mean if name == "training_mean" else prediction.fraction
                )
                # Abstention uses a conservative low-view risk score, no test labels.
                accepted = not (
                    name.endswith("abstain") and scores[i] * 100 > tolerance_pp
                )
                truth = dataset.label(region["roi"])  # evaluator only, after decisions
                rows.append(
                    {
                        "held_out_specimen": held_out,
                        "specimen": region["specimen"],
                        "roi": region["roi"],
                        "policy": name,
                        "prediction_fraction": fraction,
                        "reference_fraction": float(truth.mean()),
                        "error_pp": abs(fraction - float(truth.mean())) * 100,
                        "iou": None
                        if name == "training_mean"
                        else iou(prediction.mask, truth),
                        "accepted": accepted,
                        "cost_proxy": replay.cost,
                        "requested": ";".join(replay.requested),
                        "low_risk_score_pp": float(scores[i] * 100),
                    }
                )
        # Diagnostic evaluator-only pilot: never provided to any selection policy.
        for region in test:
            truth = dataset.label(region["roi"])
            errs = {
                view: 100
                * abs(
                    model.predict(dataset.image(region["roi"], view), view).fraction
                    - float(truth.mean())
                )
                for view in ("bse_low", "bse_high", "se_low", "se_high")
            }
            pilot.append(
                {
                    "roi": region["roi"],
                    "specimen": held_out,
                    **errs,
                    "low_sufficient": errs["bse_low"] <= tolerance_pp,
                    "rescued_by_high": errs["bse_low"] > tolerance_pp
                    and errs["bse_high"] <= tolerance_pp,
                }
            )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "roi_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "synthetic_demo": dataset.synthetic,
        "method": method,
        "upgrade_fraction": upgrade_fraction,
        "tolerance_pp": tolerance_pp,
        "seed": seed,
        "cost_units": "dwell_microseconds_times_registered_crop_pixels; not actual time or dose",
        "policies": summarize(rows, tolerance_pp),
        "pilot_diagnostics": pilot,
        "cautions": [
            "Only three specimens; report fold results, not pixel-level significance.",
            "Quality gate fitted to cross-fitted errors on training specimens; ranking is not calibrated uncertainty.",
            "Abstention reuses low-view predicted risk even after upgrade; deliberately conservative baseline.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        "SYNTHETIC SOFTWARE DEMO — NOT EXPERIMENTAL EVIDENCE"
        if dataset.synthetic
        else "Public HCCI subset: specimen-held-out evaluation"
    )
    for policy, result in summary["policies"].items():
        print(
            f"{policy:24s} MAE={result['mae_pp']} pp; coverage={result['coverage']:.2f}; cost={result['cost_proxy']:.0f}"
        )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/processed")
    p.add_argument("--output", default="results/baseline")
    p.add_argument("--method", choices=["fitted", "otsu"], default="fitted")
    p.add_argument("--upgrade-fraction", type=float, default=0.5)
    p.add_argument("--tolerance-pp", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--abstain", action="store_true")
    a = p.parse_args()
    run(
        a.data,
        a.output,
        a.method,
        a.upgrade_fraction,
        a.tolerance_pp,
        a.seed,
        a.abstain,
    )


if __name__ == "__main__":
    main()
