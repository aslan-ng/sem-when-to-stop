"""Exercise acquired-only evidence, cost accounting and decision integrity."""

import json
from pathlib import Path

import numpy as np
import pytest

from reliable_sem.core import Dataset, Replay, ThresholdModel
from reliable_sem.demo import make_demo
from sem_stop.environment import Episode
from sem_stop.experiments import run_policy
from sem_stop.policies import DeterministicPolicy
from sem_stop.segmentation import MeasurementSettings
from sem_stop.tools import METHODS, measure_carbide_fraction
from sem_stop.uncertainty import RiskModel


@pytest.fixture
def episode(tmp_path: Path) -> Episode:
    make_demo(tmp_path, side=32)
    dataset = Dataset(tmp_path)
    _, train, test = next(dataset.folds())
    allowed = {r["roi"] for r in train}

    def training_label(roi: str) -> np.ndarray:
        assert roi in allowed
        return dataset.label(roi)

    models = {
        method: ThresholdModel(method).fit(train, dataset.image, training_label)
        for method in ("otsu", "fitted")
    }
    return Episode(
        Replay(test[0], dataset.image, budget=32**2 * 11),
        models,
        RiskModel.fit(train, dataset, MeasurementSettings(), 5),
    )


def test_reports_and_charges(episode: Episode) -> None:
    low = episode.snapshot()
    initial = low["observed"]["bse_low"]
    assert low["cost"] == 32**2 * 0.5
    assert low["change_pp"] == {}
    assert set(low["available"]) == {"se_low", "se_high", "bse_high"}
    for method in METHODS:
        pred = episode.measured["bse_low"].prediction(method)
        assert initial["candidates"][method]["fraction"] == pred.mask.mean()
        assert initial["candidates"][method]["sensitivity_pp"] == 100 * pred.features[0]
    assert initial["disagreement_pp"] == pytest.approx(
        abs(
            initial["candidates"]["otsu"]["fraction"]
            - initial["candidates"]["fitted"]["fraction"]
        )
        * 100
    )
    assert "label" not in json.dumps(low)
    assert episode.acquire_view("bse_low") == low
    with pytest.raises(ValueError, match="not been acquired"):
        episode.accept_measurement("se_low", "otsu", "guess")
    with pytest.raises(ValueError, match="Choose"):
        episode.accept_measurement("bse_low", "made_up", "guess")
    high = episode.acquire_view("bse_high")
    assert abs(high["change_pp"]["bse_low minus bse_high"]["otsu"]) == pytest.approx(
        100
        * abs(
            high["observed"]["bse_high"]["candidates"]["otsu"]["fraction"]
            - initial["candidates"]["otsu"]["fraction"]
        )
    )
    assert list(episode.available) == ["se_low"]
    with pytest.raises(ValueError, match="budget"):
        episode.acquire_view("se_high")
    assert "se_high" not in episode.observed
    episode.acquire_view("se_low")
    assert episode.cost == 32**2 * 11
    assert not episode.available
    episode.accept_measurement("bse_low", "otsu", "stable")
    assert episode.trace[-1]["fraction"] == initial["candidates"]["otsu"]["fraction"]
    with pytest.raises(ValueError, match="ended"):
        episode.abstain("cannot undo acceptance")


def test_constant_image_and_terminal_abstention(episode: Episode) -> None:
    image = np.zeros((32, 32), dtype=np.uint8)
    measured = measure_carbide_fraction(image, "bse_low", episode._models)
    episode.measured["bse_low"] = measured
    report = episode.report("bse_low")
    assert report["noise_over_contrast"] is None
    assert report["contrast"] == report["noise"] == 0
    json.dumps(report, allow_nan=False)
    episode.abstain("no signal")
    assert episode.available == {}
    with pytest.raises(ValueError, match="ended"):
        episode.acquire_view("se_low")


def test_deterministic_stops_within_budget(episode: Episode) -> None:
    # Force a case with no viable current prediction and two beneficial purchases.
    episode._risk.errors["bse_low"][:] = 30
    episode._risk.errors["se_low"][:] = 20
    episode._risk.errors["bse_high"][:] = 10
    episode._risk.errors["se_high"][:] = 25
    episode.risks, episode.values = episode._risk.estimate_measurement_risk(
        episode.measured, episode.available
    )
    DeterministicPolicy(min_hits=2).decide(episode)
    assert not episode.decision.accepted
    assert list(episode.observed) == ["bse_low", "se_low", "bse_high"]


def test_synthetic_folds(tmp_path: Path) -> None:
    make_demo(tmp_path, side=24)
    config = Path(__file__).resolve().parents[1] / "configs/agents.yaml"
    run = run_policy(tmp_path, tmp_path, config, "deterministic")
    result = json.loads((run / "summary.json").read_text())
    assert result["synthetic_demo"]
    assert len(result["policies"]["deterministic"]["per_specimen"]) == 3
    assert len((run / "traces.jsonl").read_text().splitlines()) == 12


@pytest.mark.parametrize("vision", [False, True])
def test_mock_ollama_uses_only_acquired_data(
    episode: Episode, monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    pytest.importorskip("smolagents")
    import base64
    from io import BytesIO

    from PIL import Image

    from sem_stop.agent import AgentPolicy, make_tools
    from sem_stop.models import OllamaModel

    tools = {tool.name: tool for tool in make_tools(episode)}
    assert len(tools) == 8
    with pytest.raises(ValueError, match="not been acquired"):
        tools["measure_carbide_fraction"](view="se_high")

    calls = []

    def fake(payload: dict) -> dict:
        calls.append(payload)
        user = payload["messages"][-1]
        assert "synthetic_" not in json.dumps(payload)
        assert "reference_fraction" not in json.dumps(payload)
        schemas = {
            t["function"]["name"]: t["function"]["parameters"]["properties"]
            for t in payload["tools"]
        }
        assert schemas["accept_measurement"]["method"]["enum"] == list(METHODS)
        assert schemas["accept_measurement"]["view"]["enum"] == list(episode.observed)
        assert schemas["acquire_view"]["view"]["enum"] == list(episode.available)
        assert "gain_pp" in user["content"] and "boundary_density" in user["content"]
        if vision:
            assert len(user["images"]) == len(calls)
            for encoded, obs in zip(
                user["images"], episode.observed.values(), strict=True
            ):
                pixels = Image.open(BytesIO(base64.b64decode(encoded)))
                np.testing.assert_array_equal(np.asarray(pixels), obs.image)
        else:
            assert "images" not in user
        if len(calls) == 1:
            action, args = "acquire_view", {"view": "se_low"}
        else:
            action, args = (
                "accept_measurement",
                {"view": "se_low", "method": "gmm", "reason": "stable"},
            )
        return {
            "message": {
                "tool_calls": [{"function": {"name": action, "arguments": args}}]
            }
        }

    monkeypatch.setattr("sem_stop.models.ollama", fake)
    model = OllamaModel("mock", episode, vision, {})
    AgentPolicy(model, 3, 5).decide(episode)
    assert len(calls) == 2
    assert episode.decision.accepted and episode.decision.view == "se_low"
    assert (
        episode.trace[-1]["fraction"]
        == episode.measured["se_low"].prediction("gmm").fraction
    )


def test_invalid_choice_falls_back_to_abstention(
    episode: Episode, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("smolagents")
    from sem_stop.agent import AgentPolicy
    from sem_stop.models import OllamaModel

    bad_call = {
        "name": "accept_measurement",
        "arguments": {"view": "se_high", "method": "otsu", "reason": "unobserved"},
    }
    monkeypatch.setattr(
        "sem_stop.models.ollama",
        lambda _: {"message": {"tool_calls": [{"function": bad_call}]}},
    )
    AgentPolicy(OllamaModel("mock", episode, False, {}), 2, 5).decide(episode)
    assert not episode.decision.accepted
    assert list(episode.observed) == ["bse_low"]
    assert sum("error" in event for event in episode.trace) == 2


def test_mock_run_scores_only_after_decisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold out each specimen, never send its labels and keep abstention costs."""
    pytest.importorskip("smolagents")
    import csv

    make_demo(tmp_path, side=24)
    config = Path(__file__).resolve().parents[1] / "configs/agents.yaml"
    decisions = 0
    scored = []
    label = Dataset.label
    held_out = None
    folds = Dataset.folds

    def guarded_folds(dataset: Dataset):
        nonlocal held_out
        for held, train, test in folds(dataset):
            held_out = {r["roi"] for r in test}
            yield held, train, test

    def guarded_label(dataset: Dataset, roi: str) -> np.ndarray:
        if roi in held_out:
            assert decisions == len(scored) + 1
            scored.append(roi)
        return label(dataset, roi)

    def fake(payload: dict) -> dict:
        nonlocal decisions
        decisions += 1
        if decisions % 2:
            action = {"name": "abstain", "arguments": {"reason": "unstable"}}
        else:
            action = {
                "name": "accept_measurement",
                "arguments": {"view": "bse_low", "method": "otsu", "reason": "stable"},
            }
        return {"message": {"tool_calls": [{"function": action}]}}

    monkeypatch.setattr(Dataset, "folds", guarded_folds)
    monkeypatch.setattr(Dataset, "label", guarded_label)
    monkeypatch.setattr("sem_stop.models.ollama", fake)
    run = run_policy(tmp_path, tmp_path, config, "qwen3.5:4b")
    assert len(set(scored)) == decisions == 12
    summary = json.loads((run / "summary.json").read_text())
    assert summary["fallback_abstentions"] == 0
    assert summary["policies"]["qwen3.5:4b-numeric"]["coverage"] == 0.5
    with (run / "roi_results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            assert float(row["cost_proxy"]) > 0
            if row["accepted"] == "False":
                assert row["error_pp"] == row["prediction_fraction"] == ""
            else:
                assert float(row["error_pp"]) == pytest.approx(
                    100
                    * abs(
                        float(row["reference_fraction"])
                        - float(row["prediction_fraction"])
                    )
                )
