"""Compare area readouts and calibration at unchanged SEM acquisition cost."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from reliable_sem.core import Dataset, iou
from sem_stop.area_calibration import (
    PRIMARY, VIEWS, AreaCalibrator, CalibrationExample, Platt, blend, fit_components, pixel_metrics,
)


def load_index(folder):
    return json.loads((folder / "index.json").read_text())


def load_scores(folder, row):
    margins = np.load(folder / row["scores"], allow_pickle=False)
    raw = np.clip(margins + np.array(row["thresholds"], dtype=np.float32)[:, None, None], 0, 1)
    return margins, raw


def verify_split(rows, groups):
    for row in rows:
        other = groups - {row["held"]}
        expected = other - {row["specimen"]} if row["role"] == "calibration" else other
        assert set(row["trained"]) == expected
        assert (row["specimen"] == row["held"]) == (row["role"] == "test")


def csv_write(path, rows):
    with path.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows):
    by_trial = defaultdict(list)
    for r in rows:
        by_trial[r["trial"], r["view"], r["readout"]].append(r)
    result = []
    for (trial, view, readout), group in sorted(by_trial.items()):
        assert len(group) == 12 and len({r["roi"] for r in group}) == 12
        error = np.array([row["error_pp"] for row in group])
        signed = np.array([row["signed_error_pp"] for row in group])
        summary = dict(
            trial=trial, view=view, readout=readout, n=len(group),
            mae_pp=float(error.mean()), median_pp=float(np.median(error)),
            max_pp=float(error.max()), signed_bias_pp=float(signed.mean()),
            within_3=int((error <= 3).sum()), within_5=int((error <= 5).sum()),
            within_7=int((error <= 7).sum()),
        )
        for metric in ("iou", "brier", "nll", "ece10"):
            values = [r[metric] for r in group if r[metric] is not None]
            summary[metric] = float(np.mean(values)) if values else None
        result.append(summary)
    return result


def seed_median(rows):
    """Same ROI and readout across the three Helios fits. No mask fusion."""
    grouped = defaultdict(list)
    for r in rows:
        if r["trial"].startswith("Helios NanoLab seed "):
            grouped[r["roi"], r["view"], r["readout"]].append(r)
    result = []
    for group in grouped.values():
        if len(group) != 3:
            continue
        estimate = median(r["estimate"] for r in group)
        base = group[0]
        assert all(r["reference_fraction"] == base["reference_fraction"] for r in group)
        signed = 100 * (estimate - base["reference_fraction"])
        result.append(dict(
            base, trial="Helios median across seeds", estimate=estimate,
            signed_error_pp=signed, error_pp=abs(signed),
            iou=None, brier=None, nll=None, ece10=None,
        ))
    return result


def paired_deltas(rows):
    reference = {
        (r["trial"], r["view"], r["roi"]): r["error_pp"]
        for r in rows if r["readout"] == "hard_reference"
    }
    return [
        dict(
            trial=r["trial"], view=r["view"], readout=r["readout"], roi=r["roi"],
            specimen=r["specimen"], hard_error_pp=hard, method_error_pp=r["error_pp"],
            delta_pp=r["error_pp"] - hard,
            gained_hit=r["error_pp"] <= 5 < hard, lost_hit=hard <= 5 < r["error_pp"],
        )
        for r in rows if r["readout"] != "hard_reference"
        for hard in [reference[r["trial"], r["view"], r["roi"]]]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset("data/processed")
    calib = load_index(args.calibration)
    groups = {r["held"] for r in calib["records"]}
    verify_split(calib["records"], groups)
    tests, references = [], {"Helios NanoLab": {r["roi"]: dataset.label(r["roi"]) for r in dataset.regions}}
    for folder in args.test:
        index = load_index(folder)
        verify_split(index["records"], groups)
        assert index["score_keys"] == calib["score_keys"]
        label = f"{index['instrument']} seed {index['seed']}"
        tests.append((label, folder, index))
        instrument = index["instrument"]
        if instrument not in references:
            from run_adaptive_instrument_check import paired_views
            references[instrument] = {
                roi: parts[2] for roi, parts in paired_views(
                    args.archive, Path("data/raw/Metadata_All_Samples.xlsx"), instrument
                ).items()
            }
    rows, reliability, sensitivity, parameters = [], [], [], {}
    for held in sorted(groups):
        print(f"Fit calibration for holdout {held}", flush=True)
        inner = [r for r in calib["records"] if r["held"] == held and r["role"] == "calibration"]
        assert len(inner) == 8 and len({r["roi"] for r in inner}) == 8
        images = [
            CalibrationExample(*load_scores(args.calibration, r), references["Helios NanoLab"][r["roi"]])
            for r in inner
        ]
        rng = np.random.default_rng(1701)
        indices = [rng.choice(r.truth.size, 16384, replace=False) for r in images]
        components = fit_components(images, indices)
        learned = {view: AreaCalibrator(images, indices, view) for view in VIEWS}
        parameters[held] = {view: fit.parameters() for view, fit in learned.items()}
        one_specimen = {}
        for specimen in sorted(groups - {held}):
            ids = [i for i, r in enumerate(inner) if r["specimen"] == specimen]
            assert len(ids) == 4
            x = np.concatenate([blend(images[i].raw, "dual").ravel()[indices[i]] for i in ids])
            y = np.concatenate([images[i].truth.ravel()[indices[i]] for i in ids])
            one_specimen[specimen] = Platt(x, y)
        for name, folder, info in tests:
            for r in info["records"]:
                if r["role"] != "test" or r["held"] != held:
                    continue
                truth = references[info["instrument"]][r["roi"]]
                target = float(truth.mean())
                margins, raw = load_scores(folder, r)
                calibrated = [fit(p) for fit, p in zip(components, raw, strict=True)]
                for view, fit in learned.items():
                    med = blend(margins, view)
                    uncalibrated = blend(raw, view)
                    if view == "dual":
                        for specimen, limited_fit in one_specimen.items():
                            estimate = float(limited_fit(uncalibrated).mean(dtype=np.float64))
                            sensitivity.append(dict(
                                trial=name, held=held, roi=r["roi"], calibration_specimen=specimen,
                                estimate=estimate, reference_fraction=target,
                                error_pp=100 * abs(estimate - target),
                            ))
                    for method, estimate, mask, probability in fit.predictions(
                        med, uncalibrated, blend(calibrated, view), view
                    ):
                        signed = 100 * (estimate - target)
                        metrics = pixel_metrics(probability, truth) if probability is not None else {}
                        record = dict(
                            trial=name, specimen=held, roi=r["roi"], view=view, readout=method,
                            estimate=estimate, reference_fraction=target, signed_error_pp=signed,
                            error_pp=abs(signed), iou=iou(mask, truth) if mask is not None else None,
                            **{k: metrics.get(k) for k in ("brier", "nll", "ece10")},
                        )
                        rows.append(record)
                        if metrics:
                            for cell in metrics["bins"]:
                                reliability.append(dict(
                                    trial=name, specimen=held, roi=r["roi"], view=view,
                                    readout=method, **cell,
                                ))
    rows.extend(seed_median(rows))
    csv_write(args.out / "roi_results.csv", rows)
    csv_write(args.out / "paired_deltas.csv", paired_deltas(rows))
    csv_write(args.out / "reliability_bins.csv", reliability)
    csv_write(args.out / "calibration_group_sensitivity.csv", sensitivity)
    csv_write(args.out / "summary.csv", aggregate(rows))
    (args.out / "calibrators.json").write_text(json.dumps(parameters, indent=2))
    (args.out / "protocol.json").write_text(json.dumps(dict(
        primary_calibrated_readout=PRIMARY, pixel_sample_per_training_roi=16384,
        sampling_seed=1701, locked_calibration_seed=17, ranked_after_view="dual",
        input_runs=[str(folder) for _, folder, _ in tests],
    ), indent=2))


if __name__ == "__main__":
    main()
