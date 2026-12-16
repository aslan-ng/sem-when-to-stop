import csv
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from reliable_sem.core import Dataset, Replay
from reliable_sem.demo import make_demo
from sem_stop.stopping import LOW, SE, Estimate, Estimators, Reliability, episode, rule
from sem_stop.stopping_agent import choose
from sem_stop.stopping_experiment import controls, run


@pytest.fixture
def setup(tmp_path):
    make_demo(tmp_path / "demo", side=24)
    cfg = yaml.safe_load(Path("configs/fusion.yaml").read_text())
    cfg.update(yaml.safe_load(Path("configs/stopping.yaml").read_text()))
    cfg.update(model=None, random_seeds=[17, 0], options={})
    cfg["forest"].update(pixels=64, trees=3)
    return Dataset(tmp_path / "demo"), cfg


def test_inner_fits_are_disjoint(setup, monkeypatch):
    ds, cfg = setup
    held, train, _ = next(ds.folds())
    fit = Estimators.fit
    fits = []

    def track(cls, regions, dataset, config):
        fits.append({r["specimen"] for r in regions})
        return fit(regions, dataset, config)

    monkeypatch.setattr(Estimators, "fit", classmethod(track))
    allowed = {r["roi"] for r in train}
    image, label = ds.image, ds.label

    def read(roi, view):
        assert roi in allowed and view in (LOW, SE)
        return image(roi, view)

    def truth(roi):
        assert roi in allowed
        return label(roi)

    monkeypatch.setattr(ds, "image", read)
    monkeypatch.setattr(ds, "label", truth)
    risk = Reliability.fit(train, ds, cfg)
    assert risk.errors.shape == (8, 2)
    assert len(fits) == 2 and fits[0].isdisjoint(fits[1])
    assert held not in fits[0] | fits[1]


@pytest.mark.parametrize(
    ("action", "budget", "views"),
    [("accept", 0.5, [LOW]), ("abstain", 0, [LOW]), ("acquire", 0.5, [LOW, SE])],
)
def test_evidence_and_termination(setup, action, budget, views):
    ds, _ = setup
    reads = []

    def read(roi, view):
        reads.append(view)
        return ds.image(roi, view)

    replay = Replay(ds.regions[0], read)
    risk = Reliability(np.zeros((3, 2, 3)), np.array([[10, 2], [11, 3], [9, 4]]), 3, 5)

    def measure(image, low):
        return Estimate(0.25, (0, 0, 0), None if low is None else image > 0)

    def decide(report, images):
        assert len(images) == len(reads)
        assert not {"roi", "specimen", "mask", "reference", "label"} & report.keys()
        if len(images) == 1:
            assert ("acquire" in report["legal"]) == bool(budget)
            assert report["gain_pp"] == pytest.approx(7)
            return {"action": action}
        assert "gain_pp" not in report and "acquire" not in report["legal"]
        return rule(report, 2, 0)

    _, steps = episode(replay, measure, risk, decide, budget)
    assert reads == views
    assert steps[-1]["action"] == ("abstain" if action == "abstain" else "accept")
    assert steps[-1]["report"]["cost_proxy"] == replay.cost


def test_rule_and_cost_matching():
    report = {"legal": ["accept", "acquire", "abstain"], "hits": 1, "gain_pp": 2}
    assert rule(report, 2, 2)["action"] == "abstain"
    assert rule(report, 2, 0)["action"] == "acquire"
    costs = [0.3, 0.5, 0.3, 0.5]
    arms = controls({"pilot": ({0, 1}, {2})}, costs, list(range(20)))
    for name, (selected, accepted) in arms.items():
        if "random" in name:
            assert sum(costs[i] for i in selected) == pytest.approx(0.8)
            assert len(accepted) == (4 if "full" in name else 1)


def test_qwen_transport_and_illegal_action(monkeypatch):
    models = pytest.importorskip("sem_stop.models")
    calls = []

    def send(payload):
        calls.append(payload)
        return {
            "message": {"content": json.dumps({"action": "acquire", "reason": "gain"})}
        }

    monkeypatch.setattr(models, "ollama", send)
    for vision in (False, True):
        decision = choose(
            {"legal": ["accept", "abstain"]},
            (np.zeros((8, 8), dtype=np.uint8),) * 2,
            "mock",
            vision,
            {},
        )
        assert decision["invalid"] and decision["action"] == "abstain"
    assert len(calls[1]["messages"][1].pop("images")) == 2
    assert calls[0] == calls[1]


def test_complete_stopping_run(setup, tmp_path):
    ds, cfg = setup
    path = run(ds.path, tmp_path, cfg)
    scores = json.loads((path / "summary.json").read_text())
    assert scores["always_bse"]["upgrades"] == 0
    assert scores["always_se"]["upgrades"] == 12
    with (path / "roi_results.csv").open() as f:
        rows = list(csv.DictReader(f))
    for name in ("gain_0", "gain_2", "gain_5"):
        assert scores[name + "/full"]["accepted"] == 12
        for seed in cfg["random_seeds"]:
            other = scores[f"{name}/random/{seed}"]
            assert other["cost_proxy"] == pytest.approx(scores[name]["cost_proxy"])
            assert other["accepted"] == scores[name]["accepted"]
        assert scores[name]["accepted"] == sum(
            r["accepted"] == "True" for r in rows if r["policy"] == name
        )


def test_empty_coverage_remains_undefined(setup, tmp_path, monkeypatch):
    from scripts.report_stopping import compare
    from sem_stop import stopping_experiment

    ds, config = setup
    config.update(model="mock:4b", gain_thresholds_pp=[0])

    def abstain(report, images, **kwargs):
        return {"action": "abstain", "reason": "mock"}

    monkeypatch.setattr(stopping_experiment, "choose", abstain)
    result = run(ds.path, tmp_path, config)
    source, records = compare([result])
    assert source == "synthetic"
    for name in ("4B numeric", "4B vision"):
        stats = records[name]
        assert stats["coverage"] == 0
        assert stats["mae_pp"] is None
        assert stats["wrong_stop_fraction_of_accepted"] is None
        assert stats["random_mae_pp"] is None
        assert stats["sampled_plans"] == 1
        assert stats["full"] == records["BSE only"]["mae_pp"]


def test_rejected_upgrade_cannot_load_se(setup):
    ds, _ = setup
    replay = Replay(ds.regions[0], ds.image)
    risk = Reliability(np.zeros((3, 2, 3)), np.zeros((3, 2)), 3, 5)
    with pytest.raises(ValueError, match="Illegal"):
        episode(
            replay,
            lambda *_: Estimate(0, (0, 0, 0)),
            risk,
            lambda *_: {"action": "acquire"},
            0,
        )
    assert replay.requested == [LOW]
