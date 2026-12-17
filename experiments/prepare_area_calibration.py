"""Save full-resolution, locked SEM scores for post-hoc area calibration."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from reliable_sem.core import Dataset
from sem_stop.adaptive_measurement import BSE, SE, FAMILIES, FixedEstimators

SCORE_KEYS = [(f, v) for v in (BSE, SE) for f in FAMILIES]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--mode", required=True, choices=("crossfit", "outer", "zeiss"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dataset = Dataset("data/processed")
    instrument = "Zeiss Gemini" if args.mode == "zeiss" else None
    study = FixedEstimators(dataset, Path("results"), args.archive, args.weights,
                            args.threads, (instrument,) if instrument else ())
    pairs = None
    if instrument:
        from run_adaptive_instrument_check import paired_views
        pairs = paired_views(
            args.archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx", instrument
        )

    records = []
    with ExitStack() as stack:
        cached = {}
        if args.mode == "crossfit":
            if args.seed != 17:
                raise ValueError("The archived outer predictions are from seed 17")
            cached = {key: stack.enter_context(np.load(
                Path("results") / f"segmentation-study-{key[0]}" / f"{key[1]}_probabilities.npz"
            )) for key in SCORE_KEYS}

        def emit(held, role, train, test, predictors=None):
            trained = sorted({r["specimen"] for r in train})
            for r in test:
                roi = r["roi"]
                thresholds = [
                    study.selection[key][held]["selected"]["mae"][1] for key in SCORE_KEYS
                ]
                if predictors is None:
                    margins = [cached[key][f"mae/{roi}"] - threshold
                               for key, threshold in zip(SCORE_KEYS, thresholds, strict=True)]
                else:
                    images = pairs[roi][0] if pairs is not None else {
                        view: study.canonical[roi, view] for view in (BSE, SE)
                    }
                    cache_id = f"{instrument}:{roi}" if instrument else roi
                    margins = [predictors[key](cache_id, images[key[1]]) for key in SCORE_KEYS]
                filename = f"{held}--{role}--{roi}.npy"
                np.save(args.out / filename, np.stack(margins).astype(np.float32), allow_pickle=False)
                records.append(dict(
                    held=held, role=role, roi=roi, specimen=r["specimen"], trained=trained,
                    thresholds=thresholds, scores=filename,
                ))

        for held, (train, test) in study.folds.items():
            if args.mode == "crossfit":
                for validation in sorted({r["specimen"] for r in train}):
                    learn = [r for r in train if r["specimen"] != validation]
                    check = [r for r in train if r["specimen"] == validation]
                    print(f"{held} / calibration from predictions on {validation}", flush=True)
                    predictors, _ = study.fit(held, learn, args.seed)
                    emit(held, "calibration", learn, check, predictors)
                emit(held, "test", train, test)
            else:
                print(f"{args.mode} seed {args.seed} / hold out {held}", flush=True)
                predictors, _ = study.fit(held, train, args.seed)
                emit(held, "test", train, test, predictors)
    (args.out / "index.json").write_text(json.dumps(dict(
        seed=args.seed, instrument=instrument or "Helios NanoLab",
        score_keys=SCORE_KEYS, records=records,
    ), indent=2))


if __name__ == "__main__":
    main()
