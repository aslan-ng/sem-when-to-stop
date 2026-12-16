import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from reliable_sem.core import Dataset
from reliable_sem.demo import make_demo
from sem_stop import acquisition
from sem_stop.ranking import rank, validate
from sem_stop.supervised import HIGH, LOW, PixelForest


@pytest.fixture
def settings():
    config = yaml.safe_load(Path("configs/acquisition.yaml").read_text())
    config["forest"].update(trees=3, pixels=128)
    return dict(**config, models=[], options={})


@pytest.mark.parametrize(
    "order", [[1, 1, 2, 3], [0, 1, 2, 4], [False, 1, 2, 3], [], [0, 1, 2, 3.0], "0123"]
)
def test_invalid_permutation(order):
    with pytest.raises(ValueError):
        validate(order)


def test_exact_budgets(settings):
    plans = acquisition.allocations({"gain": [2, 1, 3, 0]}, [10] * 4, settings)
    assert plans[2, "gain"] == {1, 2}
    assert len(plans) == 105
    for (count, _), selected in plans.items():
        assert len(selected) == count
    with pytest.raises(ValueError):
        acquisition.allocations({"gain": [2, 1, 3, 0]}, [10, 10, 9, 10], settings)


def test_no_test_labels_or_upgrades_before_lock(tmp_path, settings, monkeypatch):
    make_demo(tmp_path, side=24)
    ds = Dataset(tmp_path)
    held, train, test = next(ds.folds())
    held_ids = {r["roi"] for r in test}
    image, label = ds.image, ds.label
    locked = False
    reads = []

    def read(roi, view):
        if roi in held_ids:
            assert locked or view == LOW
            reads.append((roi, view))
        return image(roi, view)

    def truth(roi):
        assert locked or roi not in held_ids
        return label(roi)

    def decide(reports, images, *args):
        nonlocal locked
        assert len(reads) == len(reports) == len(images) == 4
        assert all(
            set(r)
            == {"index", "fraction", "sensitivity", "noise", "contrast", "gain_pp"}
            for r in reports
        )
        locked = True
        return {"gain": {"order": [1, 2, 0, 3]}}

    monkeypatch.setattr(ds, "image", read)
    monkeypatch.setattr(ds, "label", truth)
    monkeypatch.setattr(acquisition, "decide", decide)
    settings.update(budgets=[2], random_seeds=[])
    rows, _ = acquisition.fold(ds, held, train, test, settings)
    assert [roi for roi, v in reads if v == HIGH] == [test[i]["roi"] for i in (1, 2)]
    assert sum(r["observations"] for r in rows) == 6
    for r in rows:
        assert json.loads(r["cumulative_costs"])[-1] == r["cost_proxy"]
        assert 0 <= r["iou"] <= 1


@pytest.mark.parametrize("positive", [True, False])
def test_single_class(settings, positive):
    x = np.zeros((16, 16), dtype=np.uint8)
    model = PixelForest.fit(
        [{"roi": "a"}],
        lambda *_: x,
        lambda _: np.full(x.shape, positive),
        **settings["forest"],
    )
    pred = model.predict(x, LOW)
    assert pred.fraction == float(positive)
    assert np.isfinite(pred.features).all()


def test_image_transport(monkeypatch):
    models = pytest.importorskip("sem_stop.models")
    payloads = []

    def send(payload):
        payloads.append(payload)
        return {
            "message": {
                "content": json.dumps({"order": [0, 2, 1, 3], "reason": "gain"})
            }
        }

    monkeypatch.setattr(models, "ollama", send)
    for images in ([], [np.zeros((8, 8), dtype=np.uint8)] * 4):
        assert rank([{}] * 4, images, "test", {})["order"] == (0, 2, 1, 3)
    assert len(payloads[1]["messages"][1].pop("images")) == 4
    assert payloads[0] == payloads[1]
    monkeypatch.setattr(models, "ollama", lambda _: {"message": {}})
    with pytest.raises(ValueError):
        rank([{}] * 4, [], "test", {})


def test_batch_artifacts_and_exact_random_mean(tmp_path, settings):
    from scripts.audit_acquisition import audit

    make_demo(tmp_path / "demo", side=20)
    settings["random_seeds"] = [17, 0]
    result = acquisition.run(tmp_path / "demo", tmp_path / "results", settings)
    assert len((result / "traces.jsonl").read_text().splitlines()) == 3
    summary = json.loads((result / "summary.json").read_text())
    half = summary["2"]["policies"]
    assert half["gain"]["coverage"] == 1
    assert half["gain"]["cost_proxy"] == pytest.approx(half["random_17"]["cost_proxy"])
    bounds = audit(result)
    assert bounds[2]["allocations"] == 216
    assert bounds[2]["uniform_mean_pp"] == pytest.approx(
        (bounds[0]["best_pp"] + bounds[4]["best_pp"]) / 2
    )
    assert bounds[2]["best_pp"] <= half["gain"]["mae_pp"] <= bounds[2]["worst_pp"]
