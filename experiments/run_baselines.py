"""Run the five official SEM controls and optional gate with abstention."""

import argparse
from pathlib import Path

from sem_stop.evaluation import run_baselines


def main() -> None:
    """Read the experiment configuration from the repository root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    args = parser.parse_args()
    if not (args.data / "index.json").is_file():
        parser.error(f"Prepare {args.data} first using the instructions in README.md")
    run_baselines(args.data, args.results, args.config)


if __name__ == "__main__":
    main()
