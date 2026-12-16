"""Create a portable, offline SEM replay from completed stopping runs."""

import argparse
from pathlib import Path

from sem_stop.demo import collect, render


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument(
        "--output", type=Path, default=Path("results/sem-stop-v0.7.0.html")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    render(collect(args.data, args.results, args.runs), args.output)
    print(args.output.resolve().as_uri())


if __name__ == "__main__":
    main()
