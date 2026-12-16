"""Run adaptive policies and matched controls for one local model at a time."""

import argparse
from pathlib import Path

import yaml

from sem_stop.stopping_experiment import run


def main() -> None:
    agents = yaml.safe_load(Path("configs/agents.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--model", choices=agents["models"])
    parser.add_argument(
        "--consistency",
        action="store_true",
        help="Run v0.7 revised and hybrid policies",
    )
    args = parser.parse_args()
    if args.consistency and not args.model:
        parser.error("--consistency requires --model")
    config = yaml.safe_load(Path("configs/fusion.yaml").read_text())
    config.pop("primary")
    config.update(yaml.safe_load(Path("configs/stopping.yaml").read_text()))
    config.update(model=args.model, options=agents["options"])
    if args.consistency:
        config["study"] = "consistency"
    try:
        run(args.data, args.results, config)
    finally:
        if args.model:
            from sem_stop.models import ollama

            ollama({"model": args.model, "messages": [], "keep_alive": 0})


if __name__ == "__main__":
    main()
