"""Compare whole-region U-Net objectives at fixed image acquisition."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from reliable_sem.core import Dataset, iou
from sem_stop.adaptive_measurement import BSE, SE, FixedEstimators
from sem_stop.whole_roi import (
    ARMS, MASK_TEMPERATURE, SE_NEURAL_WEIGHT, TOLERANCE, UPDATE_COUNT, UPDATE_LR,
    AreaHead, extract_crop, fit_head, predictions,
)


def csv_write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--zeiss", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset("data/processed")
    instrument = "Zeiss Gemini" if args.zeiss else "Helios NanoLab"
    study = FixedEstimators(dataset, Path("results"), args.archive, args.weights,
                            args.threads, (instrument,) if args.zeiss else ())
    external = None
    if args.zeiss:
        from run_adaptive_instrument_check import paired_views
        external = paired_views(
            args.archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", instrument
        )

    rows, histories = [], []
    for held, (train, test) in study.folds.items():
        print(f"{instrument}, seed {args.seed}: hold out {held}", flush=True)
        funcs, members = study.fit(held, train, args.seed)
        assert len(train) == 8 and held not in members
        se = funcs["micronet", SE]
        warm = AreaHead(se.model)
        cache = {}

        def prepare(region, outer):
            roi = region["roi"]
            if outer and external is not None:
                images, costs, y = external[roi]
                cache_key = f"{instrument}:{roi}"
            else:
                images = {v: study.canonical[roi, v] for v in (BSE, SE)}
                costs = study.costs(region)
                y = study.labels[roi]
                cache_key = roi
            fixed_bse = (funcs["forest", BSE](cache_key, images[BSE])
                         + funcs["micronet", BSE](cache_key, images[BSE])) / 2
            fixed_se = funcs["forest", SE](cache_key, images[SE])
            other = 0.25 * fixed_bse + SE_NEURAL_WEIGHT * fixed_se
            crop = extract_crop(se.model, images[SE], other, y, se.recipe, se.threshold)
            # Verify the original full-resolution forward path before adapting its head.
            with torch.no_grad():
                rebuilt = predictions(warm, crop)[1].numpy() - se.threshold
            prior = se(cache_key, images[SE])
            if not np.allclose(prior, rebuilt, rtol=0, atol=1e-5):
                raise ValueError(f"Tiled head did not reproduce locked probabilities for {roi}")
            return crop, y, costs, other + SE_NEURAL_WEIGHT * prior

        for r in train:
            cache[r["roi"]] = prepare(r, False)[0]
        outer_inputs = {r["roi"]: prepare(r, True) for r in test}
        heads = {"locked": warm}
        for arm in ARMS:
            model = AreaHead(se.model)
            trajectory = fit_head(model, list(cache.values()), arm, args.seed)
            histories.extend(dict(held=held, arm=arm, roi=train[t["index"]]["roi"], **t)
                             for t in trajectory)
            heads[arm] = model
            torch.save(model.state_dict(), args.out / f"{held}--{arm}.pth")

        for r in test:
            roi = r["roi"]
            crop, truth, costs, prior = outer_inputs[roi]
            for arm, head in heads.items():
                with torch.no_grad():
                    _, probability, margin = predictions(head, crop)
                estimate = prior if arm == "locked" else margin.numpy()
                for route, values in (("dual", estimate), ("unet_se", probability.numpy() - se.threshold)):
                    mask = values >= 0
                    predicted = float(mask.mean())
                    target = float(truth.mean())
                    signed = 100 * (predicted - target)
                    rows.append(dict(
                        instrument=instrument, seed=args.seed, specimen=held, roi=roi, arm=arm,
                        route=route, estimate=predicted, reference=target, signed_error_pp=signed,
                        error_pp=abs(signed), iou=iou(mask, truth), cost=costs[BSE] + costs[SE],
                        warmstart_threshold=se.threshold,
                    ))
        print(f"Finished {held}", flush=True)

    csv_write(args.out / "roi_results.csv", rows)
    csv_write(args.out / "training_trace.csv", histories)
    summary = []
    for route in ("dual", "unet_se"):
        for arm in ("locked", *ARMS):
            subset = [r for r in rows if r["route"] == route and r["arm"] == arm]
            errors = [r["error_pp"] for r in subset]
            assert len({r["roi"] for r in subset}) == len(subset) == 12
            summary.append(dict(
                arm=arm, route=route, mae_pp=mean(errors), within_5=sum(e <= 5 for e in errors),
                within_3=sum(e <= 3 for e in errors), within_7=sum(e <= 7 for e in errors),
                max_pp=max(errors), signed_bias_pp=mean(r["signed_error_pp"] for r in subset),
                iou=mean(r["iou"] for r in subset), cost=mean(r["cost"] for r in subset),
            ))
    csv_write(args.out / "summary.csv", summary)
    (args.out / "settings.json").write_text(json.dumps(dict(
        instrument=instrument, seed=args.seed, threads=args.threads, arms=ARMS,
        steps=UPDATE_COUNT, lr=UPDATE_LR, tolerance_fraction=TOLERANCE,
        mask_temperature=MASK_TEMPERATURE,
    ), indent=2))


if __name__ == "__main__":
    main()
