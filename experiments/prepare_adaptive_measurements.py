"""Refit locked SEM estimators and collect specimen-cross-fitted replay endpoints."""

import argparse
import json
from pathlib import Path

from reliable_sem.core import Dataset
from sem_stop.adaptive_measurement import FixedEstimators


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--prior-results", type=Path, default=Path("results"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("crossfit", "replicate"), required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    study = FixedEstimators(Dataset(args.data), args.prior_results, args.archive,
                            args.weights, args.threads)
    rows = []
    for held, (train, test) in study.folds.items():
        if args.mode == "replicate":
            print(f"Seed {args.seed}: outer holdout {held}", flush=True)
            funcs, members = study.fit(held, train, args.seed, include_baseline=True)
            rows.extend(study.predict(held, members, funcs, test))
        else:
            for validate in sorted({r["specimen"] for r in train}):
                print(f"Outer {held} / inner validation {validate}", flush=True)
                learn = [r for r in train if r["specimen"] != validate]
                check = [r for r in train if r["specimen"] == validate]
                funcs, members = study.fit(held, learn, args.seed)
                rows.extend(study.predict(held, members, funcs, check))
    (args.out / "endpoints.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    if args.mode == "crossfit":
        (args.out / "held_out_endpoints.json").write_text(
            json.dumps(study.cached(), indent=2, allow_nan=False)
        )


if __name__ == "__main__":
    main()
