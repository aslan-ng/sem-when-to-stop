"""Regression tests for training isolation, segmentation and action forecasts."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from reliable_sem.core import Dataset, Replay
from reliable_sem.demo import make_demo
from sem_stop.audit import audit_measurements
from sem_stop.environment import Episode
from sem_stop.policies import DeterministicPolicy
from sem_stop.segmentation import MeasurementSettings, extra_predictions
from sem_stop.tools import METHODS, analyze_microstructure
from sem_stop.uncertainty import RiskModel, fit_thresholds


def test_two_intensity_bands_and_polarity() -> None:
    image = np.zeros((128, 128))
    image[:, 64:] = 1
    settings = MeasurementSettings()
    bright = extra_predictions(image, True, settings, (0, 0.5))
    dark = extra_predictions(image, False, settings, (0, 0.5))
    for name in ("adaptive", "gmm"):
        assert bright[name].fraction == pytest.approx(0.5, abs=0.05)
        assert bright[name].mask[:, -5:].all()
        assert not bright[name].mask[:, :5].any()
        assert np.array_equal(bright[name].mask, ~dark[name].mask)
        assert 0 <= bright[name].features[0] <= 1


def test_local_threshold_compensates_for_background_gradient() -> None:
    x = np.linspace(0, 1, 256)
    target = (np.arange(256) // 16) % 2 == 1
    image = np.tile(0.65 * x + 0.35 * target, (64, 1))
    settings = MeasurementSettings(local_window=33, local_weight=1.0)
    local = extra_predictions(image, True, settings, (0, 0.2))["adaptive"]
    assert (local.mask == target).mean() > (
        (gaussian_filter(image, 1) > 0.5) == target
    ).mean()


def test_morphology_counts_diagonal_neighbors_and_handles_empty() -> None:
    mask = np.zeros((5, 5), dtype=bool)
    assert set(analyze_microstructure(mask).values()) == {0}
    mask[0, 0] = mask[1, 1] = mask[-1, -1] = True
    values = analyze_microstructure(mask)
    assert values["components_per_mpix"] == 2e6 / mask.size
    assert values["largest_share"] == pytest.approx(2 / 3)
    assert values["boundary_density"] == pytest.approx(8 / 40)


def test_crossfit_reads_only_training_and_predicts_other_specimen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sem_stop.uncertainty as uncertainty

    make_demo(tmp_path, side=24)
    dataset = Dataset(tmp_path)
    held, train, test = next(dataset.folds())
    specimen = {r["roi"]: r["specimen"] for r in train + test}
    image, label = dataset.image, dataset.label
    seen = []
    last_roi = None
    measure = uncertainty.measure_carbide_fraction

    def training_image(roi: str, view: str) -> np.ndarray:
        nonlocal last_roi
        assert specimen[roi] != held
        last_roi = roi
        return image(roi, view)

    def training_label(roi: str) -> np.ndarray:
        assert specimen[roi] != held
        return label(roi)

    def check_fit(pixels, view, models, settings):
        assert all(
            len(model.training_specimens) == 1
            and specimen[last_roi] not in model.training_specimens
            for model in models.values()
        )
        seen.append((last_roi, view))
        return measure(pixels, view, models, settings)

    monkeypatch.setattr(dataset, "image", training_image)
    monkeypatch.setattr(dataset, "label", training_label)
    monkeypatch.setattr(uncertainty, "measure_carbide_fraction", check_fit)
    model = RiskModel.fit(train, dataset, MeasurementSettings(), 5)
    assert len(seen) == len(set(seen)) == 8 * 4
    assert all(values.shape == (8, 4) for values in model.errors.values())


@pytest.fixture
def training(tmp_path: Path):
    make_demo(tmp_path, side=32)
    data = Dataset(tmp_path)
    _, train, test = next(data.folds())
    models = fit_thresholds(train, data)
    risk = RiskModel.fit(train, data, MeasurementSettings(), 5)
    return data, test[0], models, risk


def test_gain_is_paired_not_oracle_and_does_not_read_future_images(training) -> None:
    data, region, models, risk = training
    calls = []

    def loader(roi, view):
        calls.append(view)
        return data.image(roi, view)

    # All 3 neighbors have a perfect option on high BSE, but no fixed method
    # is perfect on all 3. A per-region hindsight minimum would misprice it.
    for errors in risk.errors.values():
        errors[:] = 15
    replay = Replay(region, loader, budget=11 * 32**2)
    episode = Episode(replay, models, risk)
    indices = risk._neighbors(episode.measured)
    for index, method in zip(indices, range(3), strict=True):
        risk.errors["bse_high"][index, method] = 0
    current, values = risk.estimate_measurement_risk(
        episode.measured, episode.available
    )
    assert calls == ["bse_low"]
    assert set(current) == {"bse_low"}
    assert values["bse_high"]["gain_pp"] == pytest.approx(20 / 3)
    assert values["se_low"]["gain_pp"] == 0
    assert current["bse_low"]["gmm"] == {"hits": 0, "loss_pp": 20, "mae_pp": 15}


def test_acquisition_can_resolve_an_earlier_conflict(training) -> None:
    data, region, models, risk = training
    for errors in risk.errors.values():
        errors[:] = 20
    risk.errors["bse_high"][:, METHODS.index("gmm")] = 1
    episode = Episode(Replay(region, data.image, budget=11 * 32**2), models, risk)
    episode.acquire_view("se_low")
    assert (
        max(
            abs(x)
            for x in episode.snapshot()["change_pp"]["se_low minus bse_low"].values()
        )
        > 0
    )
    DeterministicPolicy(2).decide(episode)
    assert episode.decision.accepted
    assert episode.decision.method == "gmm"
    assert episode.decision.view == "bse_high"
    assert (
        episode.trace[-1]["fraction"]
        == episode.measured["bse_high"].prediction("gmm").fraction
    )


def test_no_positive_gain_stops_immediately(training) -> None:
    data, region, models, risk = training
    for errors in risk.errors.values():
        errors[:] = 25
    episode = Episode(Replay(region, data.image, budget=11 * 32**2), models, risk)
    DeterministicPolicy(2).decide(episode)
    assert not episode.decision.accepted
    assert list(episode.observed) == ["bse_low"]


def test_offline_audit_is_separate_from_policy_results(tmp_path: Path) -> None:
    import json

    make_demo(tmp_path, side=24)
    config = Path(__file__).resolve().parents[1] / "configs/agents.yaml"
    run = audit_measurements(tmp_path, tmp_path, config)
    audit = json.loads((run / "audit.json").read_text())
    assert audit["synthetic_demo"] and not (run / "summary.json").exists()
    groups = audit["low_bse_by_training_hits"].values()
    assert sum(g["candidates"] for g in groups) == 12 * len(METHODS)
    assert sum(g["within_tolerance"] for g in groups) == sum(
        m["within_tolerance"] for m in audit["fixed_view"]["bse_low"].values()
    )
    assert len((run / "candidates.csv").read_text().splitlines()) == 1 + 12 * 4 * 4
    for counts in audit["regions_with_any_accurate_candidate"].values():
        assert 0 <= counts["original"] <= counts["expanded"] <= 12


@pytest.mark.parametrize(
    "invalid",
    [
        {"local_weight": 1.1},
        {"local_window": 4},
        {"neighbors": 0},
        {"neighbors": 2, "min_hits": 3},
        {"mixture_iterations": -1},
    ],
)
def test_invalid_settings(invalid: dict) -> None:
    with pytest.raises(ValueError):
        MeasurementSettings(**invalid)


def test_legacy_control_prunes_only_after_both_ranges_fail(training) -> None:
    from sem_stop.policies import PrunedLegacyPolicy

    data, region, models, risk = training
    first = data.image(region["roi"], "bse_low")
    # Force the first pair to disagree completely under both threshold methods.
    image = np.zeros_like(first)
    image[:, : image.shape[1] // 4] = 255
    images = {"bse_low": image, "se_low": 255 - image}
    for model in models.values():
        for view in images:
            model.parameters[view] = (0.5, True)
    replay = Replay(region, lambda _, view: images[view], budget=11 * image.size)
    episode = Episode(replay, models, risk)
    PrunedLegacyPolicy(tolerance_pp=5, max_noise_ratio=0).decide(episode)
    assert list(episode.observed) == ["bse_low", "se_low"]
    assert not episode.decision.accepted
    assert "range" in episode.decision.reason


def test_constant_image_cannot_be_accepted(training) -> None:
    _, region, models, risk = training
    replay = Replay(
        region, lambda *_: np.full((32, 32), 127, dtype=np.uint8), budget=11 * 32**2
    )
    episode = Episode(replay, models, risk)
    for method in METHODS:
        with pytest.raises(ValueError, match="constant"):
            episode.accept_measurement("bse_low", method, "no signal")
    assert episode.decision is None
