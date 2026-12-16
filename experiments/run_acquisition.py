"""Run fixed-budget BSE acquisition, optionally with paired local Qwen policies."""

import argparse
from pathlib import Path

import yaml

from sem_stop.acquisition import run


def main() -> None:
    config = yaml.safe_load(Path("configs/acquisition.yaml").read_text())
    agents = yaml.safe_load(Path("configs/agents.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", choices=agents["models"], default=[])
    args = parser.parse_args()
    run(
        args.data,
        args.results,
        dict(**config, models=args.models, options=agents["options"]),
    )


if __name__ == "__main__":
    main()
