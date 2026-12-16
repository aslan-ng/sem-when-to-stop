import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from reliable_sem.demo import make_demo
from sem_stop.consistency import hybrid, revised
from sem_stop.stopping_experiment import run
from sem_stop.tool_audit import audit, legacy


@pytest.fixture
def cfg():
    config = yaml.safe_load(Path("configs/fusion.yaml").read_text())
    config.update(yaml.safe_load(Path("configs/stopping.yaml").read_text()))
    config.update(
        model="mock:4b",
        options={},
        study="consistency",
        random_seeds=[17],
        gain_thresholds_pp=[0],
    )
    config["forest"].update(trees=3, pixels=64)
    return config


@pytest.fixture
def transport(monkeypatch):
    models = pytest.importorskip("sem_stop.models")
    sent, replies = [], []

    def send(payload):
        sent.append(payload)
        return {"message": replies.pop(0)}

    monkeypatch.setattr(models, "ollama", send)
    return sent, replies


def call(name):
    return {
        "tool_calls": [{"function": {"name": name, "arguments": {"reason": "test"}}}]
    }


BSE = {"view": "bse_low", "hits": 2, "legal": ["accept", "abstain", "acquire"]}
IMAGES = (np.arange(64, dtype=np.uint8).reshape(8, 8),)


def test_inspection_then_acquisition_and_gate(cfg, transport):
    sent, replies = transport
    replies.extend([call("inspect_bse"), call("acquire_se")])
    decision = hybrid(BSE, IMAGES, cfg, True)
    assert [e["executed"] for e in decision["events"]] == ["inspect_bse", "acquire_se"]
    assert decision["action"] == "acquire"
    assert len(sent[0]["messages"][1]["images"]) == 1
    assert set(json.loads(sent[0]["messages"][1]["content"])) == {"view", "hits"}
    assert "inspect_bse" in json.loads(sent[1]["messages"][1]["content"])
    assert len(sent[1]["tools"]) == 2
    final = hybrid({"view": "se_low", "hits": 1}, IMAGES * 2, cfg, True)
    assert final["actor"] == "python_gate" and final["action"] == "abstain"
    assert len(sent) == 2


def test_gate_not_model_controls_acceptance(cfg, transport):
    sent, replies = transport
    replies.extend([call("stop_imaging"), call("stop_imaging")])
    assert hybrid(BSE, IMAGES, cfg, False)["action"] == "accept"
    assert hybrid({**BSE, "hits": 1}, IMAGES, cfg, False)["action"] == "abstain"
    assert "images" not in sent[0]["messages"][1]
    assert (
        hybrid({**BSE, "legal": ["accept", "abstain"]}, IMAGES, cfg, False)["action"]
        == "accept"
    )
    assert len(sent) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {},
        call("accept_measurement"),
        {"tool_calls": call("acquire_se")["tool_calls"] * 2},
        {
            "tool_calls": [
                {
                    "function": {
                        "name": "acquire_se",
                        "arguments": {"view": "se_high", "reason": "test"},
                    }
                }
            ]
        },
    ],
)
def test_unknown_missing_or_parallel_fails_closed(cfg, transport, bad):
    transport[1].append(bad)
    result = hybrid(BSE, IMAGES, cfg, False)
    assert result["invalid"] and result["action"] == "abstain"
    assert result["events"][0]["executed"] is None


def test_duplicate_inspection_and_code_conflict(cfg, transport):
    sent, replies = transport
    replies.extend(
        [
            call("inspect_bse"),
            call("inspect_bse"),
            {
                "content": json.dumps(
                    {
                        "action": "accept",
                        "reason_code": "uncertain",
                        "reason": "abstain",
                    }
                )
            },
        ]
    )
    assert hybrid(BSE, IMAGES, cfg, True)["invalid"]
    decision = revised(BSE, IMAGES, cfg, True)
    assert decision["mismatch"] and decision["action"] == "accept"
    assert "tools" not in sent[-1]


def test_legacy_counts():
    counts = Counter()
    legacy(
        [
            {"tool": "acquire_view"},
            {"calls": call("acquire_view")["tool_calls"]},
            {"tool": "acquire_view"},
            {"tool": "abstain", "fallback": True},
        ],
        counts,
    )
    assert (
        counts["automatic_bse"]
        == counts["requested.acquire_view"]
        == counts["executed.acquire_view"]
        == 1
    )
    assert counts["fallback"] == 1 and counts["executed.abstain"] == 0


def test_audited_demo(cfg, tmp_path, monkeypatch):
    from scripts.report_stopping import compare
    from sem_stop.demo import collect

    models = pytest.importorskip("sem_stop.models")

    def send(payload):
        if "tools" in payload:
            return {"message": call("acquire_se")}
        return {
            "message": {
                "content": json.dumps(
                    {"action": "abstain", "reason_code": "uncertain", "reason": "test"}
                )
            }
        }

    monkeypatch.setattr(models, "ollama", send)
    data = tmp_path / "demo"
    make_demo(data, side=24)
    path = run(data, tmp_path, cfg)
    result = audit(path)
    assert result["hybrid_vision"]["executed.acquire_se"] == 12
    assert result["hybrid_vision"]["model_requests"] == 12
    assert result["hybrid_vision"]["sequence.acquire_se"] == 12
    assert result["revised_numeric"]["model_json.abstain"] == 12
    assert compare([path])[1]["4B hybrid vision"]["upgrades"] == 12
    assert (
        collect(data, tmp_path)["policies"]["Qwen 4B · Hybrid Vision"]["version"]
        == "0.7"
    )
