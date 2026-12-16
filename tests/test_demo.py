import base64
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from reliable_sem.demo import make_demo
from sem_stop.demo import collect, png, render, verify_steps
from sem_stop.stopping_experiment import run


def test_mask_overlay_preserves_registration():
    mask = np.array([[True, False, True], [False, True, False]])
    data = base64.b64decode(png(mask, (42, 243, 191)).split(",")[1])
    rgba = np.asarray(Image.open(BytesIO(data)).convert("RGBA"))
    np.testing.assert_array_equal(rgba[:, :, 3], mask * 255)


def test_escaped_data_and_new_output(tmp_path):
    output = tmp_path / "example.html"
    render({"reason": "</script><script>throw Error()</script>"}, output)
    assert "<script>throw" not in output.read_text()
    assert "__REPLAY_DATA__" not in output.read_text()
    with pytest.raises(FileExistsError):
        render({}, output)


def test_reject_cost_mismatch_and_illegal_sequence():
    step = {
        "report": {"view": "bse_low", "cost_proxy": 3, "fraction": 0.5},
        "action": "accept",
    }
    region = {"fractions": [0.5], "costs": [4]}
    with pytest.raises(ValueError, match="Trace cost"):
        verify_steps([step], region, {})
    with pytest.raises(ValueError, match="sequence"):
        verify_steps([step, step], region, {})


def test_build_from_locked_cpu_run(tmp_path):
    data = tmp_path / "data"
    make_demo(data, side=24)
    config = yaml.safe_load(Path("configs/fusion.yaml").read_text())
    config.update(yaml.safe_load(Path("configs/stopping.yaml").read_text()))
    config["forest"].update(trees=3, pixels=64)
    config.update(random_seeds=[17], model=None, options={})
    with pytest.raises(ValueError, match="No completed"):
        collect(data, tmp_path)
    path = run(data, tmp_path, config)
    demo = collect(data, tmp_path)
    assert demo["source"] == "synthetic" and not demo["history"]
    assert len(demo["regions"]) == 12
    for r in demo["regions"].values():
        assert len(r["episodes"]) == 5
        assert len(r["episodes"]["Always SE"]) == 2
        assert len(r["episodes"]["BSE only"]) == 1
        assert "reference" not in r["episodes"]["Gain > 0 pp"][0]["report"]
    traces = path / "traces.jsonl"
    lines = traces.read_text().splitlines()
    fold = json.loads(lines[0])
    fold["episodes"][0]["steps"][0]["report"]["fraction"] = 2
    lines[0] = json.dumps(fold)
    traces.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="Trace fraction"):
        collect(data, tmp_path, [path])
