"""Report which measurements could have met tolerance, with hindsight only."""

import argparse
from pathlib import Path

from sem_stop.audit import audit_measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/agents.yaml"))
    args = parser.parse_args()
    run = audit_measurements(args.data, args.results, args.config)
    print(f"Evaluator-only diagnostics saved in {run}")


if __name__ == "__main__":
    main()
