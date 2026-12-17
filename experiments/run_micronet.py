"""Compare fixed-view MicroNet masks on held-out HCCI specimens."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
import yaml
from PIL import Image

from reliable_sem.benchmark import summarize
from reliable_sem.core import Dataset, Replay, iou
from sem_stop.micronet import fit, predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/micronet.yaml"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    with args.weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != config["weights_sha256"]:
            raise ValueError("Encoder checksum differs from the declared weights")
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    device = torch.device(args.device)
    torch.set_num_threads(config["threads"])
    dataset = Dataset(args.data)
    source = "synthetic" if dataset.synthetic else "hcci"
    out = args.results / f"{source}-micronet-{uuid4().hex[:8]}"
    out.mkdir(parents=True)
    print(out, flush=True)
    settings = dict(config, source=source, torch=torch.__version__, device=args.device)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    rows = []
    for held, train, test in dataset.folds():
        pending = []
        for view in config["views"]:
            started = perf_counter()
            print(f"Fitting {view}, holding out {held}", flush=True)
            samples = [
                (dataset.image(r["roi"], view), dataset.label(r["roi"])) for r in train
            ]
            model = fit(samples, weights, config, device)
            artifacts = out / view
            artifacts.mkdir(exist_ok=True)
            torch.save(
                {"decoder": model.decoder.state_dict(), "mask": model.mask.state_dict()},
                artifacts / f"{held}-decoder.pth",
            )
            for region in test:
                roi = region["roi"]
                replay = Replay(region, dataset.image)
                replay.request("bse_low")
                observation = replay.request(view)
                mask = predict(model, observation.image, config)
                Image.fromarray(mask).save(artifacts / f"{roi}.png")
                row = {
                    "roi": roi,
                    "specimen": held,
                    "policy": f"micronet_{view}",
                    "prediction_fraction": float(mask.mean()),
                    "accepted": True,
                    "requested": ";".join(replay.requested),
                    "observations": len(replay.requested),
                    "cost_proxy": observation.accumulated_cost,
                }
                pending.append((mask, row))
            print(f"Finished {view} / {held} in {perf_counter() - started:.1f} s", flush=True)

        # References are for scoring only, after locking both sets of predictions.
        truth = {r["roi"]: dataset.label(r["roi"]) for r in test}
        for mask, row in pending:
            target = truth[row["roi"]]
            reference = float(target.mean())
            row.update(
                reference_fraction=reference,
                error_pp=100 * abs(row["prediction_fraction"] - reference),
                iou=iou(mask, target),
            )
            rows.append(row)
    with (out / "roi_results.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, config["tolerance_pp"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    for policy, scores in summary.items():
        print(f"{policy}: {scores['mae_pp']:.2f} pp MAE", flush=True)


if __name__ == "__main__":
    main()
