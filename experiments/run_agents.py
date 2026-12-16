"""Evaluate the sequential control or one local Qwen model at a time."""

import argparse
from pathlib import Path

import yaml

from sem_stop.experiments import CONTROLS, run_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--model",
        default="deterministic",
        help="deterministic, legacy-pruned or a configured Ollama model",
    )
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    if args.config is None:
        args.config = Path(
            "configs/legacy.yaml"
            if args.model == "legacy-pruned"
            else "configs/agents.yaml"
        )
    if (
        args.model not in CONTROLS
        and args.model not in yaml.safe_load(args.config.read_text())["models"]
    ):
        parser.error("Choose a local model from the configuration")
    if args.model in CONTROLS:
        run_policy(args.data, args.results, args.config, args.model, args.vision)
    else:
        from sem_stop.models import ollama

        try:
            run_policy(args.data, args.results, args.config, args.model, args.vision)
        finally:
            ollama({"model": args.model, "messages": [], "keep_alive": 0})


if __name__ == "__main__":
    main()
