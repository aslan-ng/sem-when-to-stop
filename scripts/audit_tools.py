"""Audit completed agent and stopping runs. Accept explicit directories or auto-discover."""

import argparse
import json
from pathlib import Path

from sem_stop.tool_audit import audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="*")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = args.runs or sorted(
        p.parent for p in Path("results").glob("hcci-*qwen*/summary.json")
    )
    if not paths:
        parser.error("No completed agent runs")
    report = {str(path): audit(path) for path in paths}
    data = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with args.output.open("x") as f:
            f.write(data)
    else:
        print(data)


if __name__ == "__main__":
    main()
