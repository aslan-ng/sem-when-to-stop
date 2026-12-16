"""Reproduce the challenge controls without changing their fitting or scoring."""

import json
import math
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

from reliable_sem import benchmark
from reliable_sem.core import Dataset

UPSTREAM_COMMIT = "9521d94c5ecef9b7bf823643dae11a317b577593"


def run_baselines(data: Path, results: Path, config: Path) -> Path:
    """Run each configured method once and retain upstream CSV and JSON files."""
    settings = yaml.safe_load(config.read_text())
    methods = settings.pop("methods", None)
    if not isinstance(methods, list) or not methods or any(
        m not in ("fitted", "otsu") for m in methods
    ):
        raise ValueError("Specify a list of fitted or otsu methods")
    if len(set(methods)) != len(methods):
        raise ValueError("Duplicate methods would overwrite results")
    if set(settings) != {"upgrade_fraction", "tolerance_pp", "seed", "abstain"}:
        raise ValueError("Expected upgrade_fraction, tolerance_pp, seed and abstain")
    if type(settings["seed"]) is not int or settings["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(settings["abstain"], bool):
        raise ValueError("abstain must be a boolean")
    for key in ("upgrade_fraction", "tolerance_pp"):
        value = settings[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if settings["upgrade_fraction"] > 1:
        raise ValueError("upgrade_fraction must be at most 1")

    dataset = Dataset(data)
    source = "demo" if dataset.synthetic else "hcci"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = results / f"{source}-{stamp}-{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    print(f"Saving results to {run}", flush=True)
    metadata = {
        "upstream_commit": UPSTREAM_COMMIT,
        "data": str(data),
        "synthetic_demo": dataset.synthetic,
        "config": {"methods": methods, **settings},
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in ("numpy", "scipy", "Pillow", "openpyxl", "PyYAML")
        },
        "benchmark_wall_seconds": {},
    }
    for method in methods:
        print(f"Running {method}", flush=True)
        start = perf_counter()
        benchmark.run(data, run / method, method=method, **settings)
        metadata["benchmark_wall_seconds"][method] = perf_counter() - start
    (run / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return run
