import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from reliable_sem.core import Dataset
from reliable_sem.demo import make_demo
from sem_stop.fusion import LOW, SE, MeasurementModel, describe
from sem_stop.fusion_experiment import evaluate_fold, run


@pytest.fixture
def setup(tmp_path):
    path = tmp_path / "demo"
    make_demo(path, side=24)
    config = yaml.safe_load(Path("configs/fusion.yaml").read_text())
    config["forest"].update(trees=3, pixels=128)
    return Dataset(path), config


def test_registered_correlation():
    x = np.column_stack([np.arange(10), np.ones(10)])
    assert describe([x, x])[-2:] == pytest.approx([1, 0])
    assert describe([x, x[::-1]])[-2:] == pytest.approx([-1, 0])


def test_measurement_order(setup, monkeypatch):
    dataset, config = setup
    held, train, test = next(dataset.folds())
    ids = {r["roi"] for r in test}
    image, label, predict = dataset.image, dataset.label, MeasurementModel.predict
    calls = []

    def read(roi, view):
        assert view in (LOW, SE)
        if roi in ids:
            calls.append(view)
        return image(roi, view)

    def measure(self, channels, shape):
        calls.append(len(channels))
        return predict(self, channels, shape)

    def truth(roi):
        if roi in ids:
            assert calls == [LOW, 1, SE, 1, 2] * 4
        return label(roi)

    monkeypatch.setattr(dataset, "image", read)
    monkeypatch.setattr(dataset, "label", truth)
    monkeypatch.setattr(MeasurementModel, "predict", measure)
    rows, trace = evaluate_fold(dataset, held, train, test, config)
    assert len(rows) == 40
    assert set(trace["inner_ridge_mae_pp"]) == {"bse", "se", "fused"}
    for row in rows:
        r = next(r for r in test if r["roi"] == row["roi"])
        views = [LOW, SE] if row["policy"].startswith(("fused_", "se_")) else [LOW]
        assert row["requested"].split(";") == views
        assert row["observations"] == len(views)
        expected = np.cumsum([r["views"][v]["dwell_s"] * 1e6 * 24**2 for v in views])
        assert json.loads(row["cumulative_costs"]) == pytest.approx(expected)
        assert row["cost_proxy"] == pytest.approx(expected[-1])
        assert 0 <= row["prediction_fraction"] <= 1
        assert (row["iou"] is not None) == row["policy"].endswith("_hard")


def test_split_and_budget(setup):
    dataset, config = setup
    held, train, test = next(dataset.folds())
    with pytest.raises(ValueError, match="split"):
        evaluate_fold(dataset, held, train + test, test, config)
    config["extra_dwell_us"] = 0
    with pytest.raises(ValueError, match="budget"):
        evaluate_fold(dataset, held, train, test, config)


def test_full_run(setup, tmp_path):
    dataset, config = setup
    path = run(dataset.path, tmp_path, config)
    summary = json.loads((path / "summary.json").read_text())
    assert len(summary) == 10
    assert json.loads((path / "settings.json").read_text())["source"] == "synthetic"
    assert len((path / "traces.jsonl").read_text().splitlines()) == 3
    with (path / "roi_results.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 120
    for name, stats in summary.items():
        assert stats["coverage"] == 1
        assert len(stats["per_specimen"]) == 3
        assert stats["mae_pp"] == pytest.approx(
            np.mean([float(r["error_pp"]) for r in rows if r["policy"] == name])
        )
