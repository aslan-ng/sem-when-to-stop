"""Evaluate direct fraction regression and low-dwell SEM segmentation."""

import argparse
from pathlib import Path

import yaml

from sem_stop.fusion_experiment import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/fusion.yaml"))
    args = parser.parse_args()
    run(args.data, args.results, yaml.safe_load(args.config.read_text()))


if __name__ == "__main__":
    main()
