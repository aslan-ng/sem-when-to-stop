"""SEM-STOP runner checks and regression against docs/baseline-results.md."""

import csv
import json
from pathlib import Path

import pytest
import yaml

from reliable_sem.demo import make_demo
from sem_stop.evaluation import run_baselines

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments.yaml"
PUBLIC = ROOT / "data/processed"


def test_demo_runs_are_distinct_and_identified(tmp_path: Path) -> None:
    data = tmp_path / "demo"
    make_demo(data, side=24)
    first = run_baselines(data, tmp_path, CONFIG)
    second = run_baselines(data, tmp_path, CONFIG)
    assert first != second
    for run in (first, second):
        metadata = json.loads((run / "run.json").read_text())
        assert metadata["synthetic_demo"] is True
        assert metadata["config"] == yaml.safe_load(CONFIG.read_text())
        assert set(metadata["benchmark_wall_seconds"]) == {"fitted", "otsu"}
    for method in ("fitted", "otsu"):
        csv_path = Path(method) / "roi_results.csv"
        assert (first / csv_path).read_bytes() == (second / csv_path).read_bytes()


@pytest.mark.parametrize("invalid", [{"methods": ["otsu", "otsu"]}, {"abstain": "false"}])
def test_invalid_configuration_fails_before_run(tmp_path: Path, invalid: dict) -> None:
    config = tmp_path / "invalid.yaml"
    config.write_text(yaml.safe_dump(yaml.safe_load(CONFIG.read_text()) | invalid))
    with pytest.raises(ValueError):
        run_baselines(tmp_path, tmp_path / "results", config)
    assert not (tmp_path / "results").exists()


@pytest.mark.skipif(not (PUBLIC / "index.json").exists(), reason="Prepare HCCI first")
def test_published_baselines(tmp_path: Path) -> None:
    """Compare to the published precision, including accepted-only errors."""
    run = run_baselines(PUBLIC, tmp_path, CONFIG)
    # Fitted and Otsu MAE (pp), followed by accepted count for each method.
    expected = {
        "training_mean": (14.26, 14.26, 12, 12),
        "always_low": (20.06, 15.67, 12, 12),
        "always_high": (20.97, 14.41, 12, 12),
        "random_upgrade": (19.48, 14.43, 12, 12),
        "quality_gate": (22.35, 15.09, 12, 12),
        "quality_gate_abstain": (50.90, 35.33, 1, 4),
    }
    for i, method in enumerate(("fitted", "otsu")):
        summary = json.loads((run / method / "summary.json").read_text())
        assert summary["synthetic_demo"] is False
        policies = summary["policies"]
        assert policies.keys() == expected.keys()
        with (run / method / "roi_results.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 72
        for name, reference in expected.items():
            policy = policies[name]
            assert round(policy["mae_pp"], 2) == reference[i]
            assert policy["coverage"] == pytest.approx(reference[i + 2] / 12)
            assert len(policy["per_specimen"]) == 3
            assert all(fold["n_rois"] == 4 for fold in policy["per_specimen"])
            selected = [r for r in rows if r["policy"] == name]
            assert len({r["roi"] for r in selected}) == 12
            assert all(r["specimen"] == r["held_out_specimen"] for r in selected)
        gate = policies["quality_gate"]["per_specimen"]
        random = policies["random_upgrade"]["per_specimen"]
        for left, right in zip(gate, random, strict=True):
            assert left["specimen"] == right["specimen"]
            assert left["cost_proxy"] == pytest.approx(right["cost_proxy"])
