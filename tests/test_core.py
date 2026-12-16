import json

import numpy as np
import pytest
from reliable_sem.benchmark import budget_matched_random, run, summarize
from reliable_sem.core import Dataset, QualityGate, Replay, ThresholdModel
from reliable_sem.demo import make_demo


@pytest.fixture
def dataset(tmp_path):
    make_demo(tmp_path / "demo", side=32)
    return Dataset(tmp_path / "demo")


def test_specimen_split_keeps_all_views_and_regions_together(dataset):
    seen = []
    for held_out, train, test in dataset.folds():
        assert {r["specimen"] for r in train}.isdisjoint({r["specimen"] for r in test})
        assert len(test) == 4 and len(train) == 8
        seen += [r["roi"] for r in test]
    assert len(seen) == len(set(seen)) == 12


def test_replay_charges_low_plus_high_no_duplicate_charge(dataset):
    region = dataset.regions[0]
    replay = Replay(region, dataset.image)
    low = replay.request("bse_low")
    replay.request("bse_high")
    expected = low.image.size * 1e6 * (region["views"]["bse_low"]["dwell_s"] + 1e-5)
    assert replay.cost == pytest.approx(expected)
    replay.request("bse_low")
    assert replay.cost == pytest.approx(expected)
    assert replay.requested == ["bse_low", "bse_high"]
    assert not low.image.flags.writeable


def test_no_unrequested_pixels_or_labels_in_observation(dataset):
    calls = []

    def loader(roi, view):
        calls.append(view)
        return dataset.image(roi, view)

    replay = Replay(dataset.regions[0], loader)
    obs = replay.request("bse_low")
    assert calls == ["bse_low"]
    assert set(vars(obs)) == {"image", "view", "dwell_s", "accumulated_cost"}
    assert not any("label" in x or "mask" in x for x in dir(replay))


def test_budget_rejects_before_loading_unrequested_pixels(dataset):
    calls = []
    replay = Replay(dataset.regions[0], lambda *args: calls.append(args), budget=0)
    with pytest.raises(ValueError, match="budget"):
        replay.request("bse_high")
    assert calls == [] and replay.cost == 0


def test_model_and_gate_never_read_test_labels(dataset):
    held, train, test = next(dataset.folds())
    allowed = {r["roi"] for r in train}
    label = dataset.label

    def guarded(roi):
        assert roi in allowed
        return label(roi)

    dataset.label = guarded
    model = ThresholdModel().fit(train, dataset.image, dataset.label)
    gate = QualityGate().fit(train, dataset, "fitted")
    assert held not in model.training_specimens | gate.training_specimens
    prediction = model.predict(dataset.image(test[0]["roi"], "bse_low"), "bse_low")
    assert np.isfinite(gate.error_score(prediction))


def test_pixels_not_specimen_or_labels_define_prediction_features(dataset):
    _, train, test = next(dataset.folds())
    model = ThresholdModel("otsu").fit(train, dataset.image, dataset.label)
    image = dataset.image(test[0]["roi"], "bse_low")
    before = model.predict(image, "bse_low")
    dataset.label = lambda _: np.zeros_like(image, dtype=bool)
    after = model.predict(image, "bse_low")
    assert before.features == after.features and before.fraction == after.fraction


def test_budget_matched_random_handles_unequal_frames():
    costs = [2.0, 3.0, 5.0, 7.0]
    for seed in range(10):
        selected = budget_matched_random(costs, {0, 1}, seed)
        assert sum(costs[i] for i in selected) == 5


def test_roi_then_specimen_macro_metrics():
    rows = [
        dict(policy="p", specimen="A", accepted=True, error_pp=e, iou=0.5, cost_proxy=1)
        for e in [0, 0, 0]
    ]
    rows += [
        dict(
            policy="p", specimen="B", accepted=True, error_pp=10, iou=0.1, cost_proxy=1
        )
    ]
    summary = summarize(rows, 5)["p"]
    assert summary["mae_pp"] == 5  # specimen macro average, not 2.5 from pooled ROIs
    assert summary["wrong_stop_fraction_of_all"] == 0.5


def test_empty_acceptance_is_null_not_zero_error():
    result = summarize(
        [
            dict(
                policy="p",
                specimen="A",
                accepted=False,
                error_pp=20,
                iou=0,
                cost_proxy=1,
            )
        ],
        5,
    )["p"]
    assert result["coverage"] == 0 and result["mae_pp"] is None


def test_end_to_end_demo_and_cost_controls(dataset, tmp_path):
    summary = run(dataset.path, tmp_path / "results", abstain=True)
    assert summary["synthetic_demo"] is True
    assert len(summary["pilot_diagnostics"]) == 12
    arms = summary["policies"]
    assert arms["quality_gate"]["cost_proxy"] == pytest.approx(
        arms["random_upgrade"]["cost_proxy"]
    )
    assert (
        arms["always_low"]["cost_proxy"]
        < arms["quality_gate"]["cost_proxy"]
        < arms["always_high"]["cost_proxy"]
    )
    assert all(p["n_rois"] == 12 for p in arms.values())
    assert json.loads((tmp_path / "results/summary.json").read_text())["synthetic_demo"]


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), 0])
def test_invalid_dwell_rejected(dataset, value):
    import copy

    region = copy.deepcopy(dataset.regions[0])
    region["views"]["bse_low"]["dwell_s"] = value
    with pytest.raises(ValueError, match="Dwell"):
        Replay(region, dataset.image)


@pytest.mark.parametrize("value", [-1, float("nan")])
def test_invalid_budget_rejected(dataset, value):
    with pytest.raises(ValueError, match="Budget"):
        Replay(dataset.regions[0], dataset.image, budget=value)
