"""Evaluate the sequential control or one local Qwen model at a time."""

import argparse
from pathlib import Path

import yaml

from sem_stop.experiments import run_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/agents.yaml"))
    parser.add_argument("--model", default="deterministic")
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    if (
        args.model != "deterministic"
        and args.model not in yaml.safe_load(args.config.read_text())["models"]
    ):
        parser.error("Choose a local model from the configuration")
    if args.model == "deterministic":
        run_policy(args.data, args.results, args.config, args.model, args.vision)
    else:
        from sem_stop.models import ollama

        try:
            run_policy(args.data, args.results, args.config, args.model, args.vision)
        finally:
            ollama({"model": args.model, "messages": [], "keep_alive": 0})


if __name__ == "__main__":
    main()
