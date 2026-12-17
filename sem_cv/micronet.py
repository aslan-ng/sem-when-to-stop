"""Track A, experiment 2: a pretrained MicroNet segmentation network on the SE images.

A U-Net whose ResNet-50 encoder starts from the published MicroNet weights is fine-tuned on the
training specimens, then scored alone and as the SE part of the late fusion. Network and recipe
are the defaults of the MicroNet authors. Every arm, number and rule was fixed before any
held-out region was predicted. Optional: it needs PyTorch, torchvision and a weight file that
the README names. Run `detector_models.py` first: its saved results serve as references.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

# One thread on each of the eight fast cores. This has to be set before PyTorch loads.
os.environ.setdefault("KMP_AFFINITY", "granularity=fine,compact,1,0")

import numpy as np
from scipy.ndimage import uniform_filter

try:
    import torch
    import torchvision
    from torch import nn
    from torch.nn import functional
except ImportError as error:
    raise SystemExit(
        "This optional program needs PyTorch and torchvision:\n"
        "python -m pip install -r sem_cv/requirements-micronet.txt"
    ) from error

sys.dont_write_bytecode = True
import detector_models as dm
from detector_models import BSE, E_B, F_B, SE, TOLERANCE_PP, TRACK, Dataset, Replay, base, normalize

MICRONET = TRACK / ".cache" / "micronet"  # weight files and kept score maps, ignored by Git

THREADS = 8
torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)

WEIGHTS = MICRONET / "resnet50_pretrained_microscopynet_v1.1.pth.tar"
WEIGHTS_URL = (
    "https://nasa-public-data.s3.amazonaws.com/microscopy_segmentation_models/" + WEIGHTS.name
)
WEIGHTS_SHA256 = "866d748420c99ccdd2ab988f2dcba12a5070b7c909d26bb3897a1ef65dca7402"

STORE = MICRONET / "resnet50-maps"

SEEDS = (17, 18, 19)  # three networks, averaged
STEPS = 400  # every step holds one crop from each training region
CROP = 256
LEARNING_RATES = (2e-4, 1e-5)  # the second one for the last fifth of the steps
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet, as in MicroNet training

NET = "MicroNet"
ARMS = {  # arm -> weight of each score map. Weights sum to 1.
    "micronet": {NET: 1.0},
    "micronet_fused": {E_B: 0.125, F_B: 0.125, NET: 0.75},
}
PRIMARY, REFERENCE = "micronet/hard", "se_ensemble/hard"
SAVED_ARMS = ("early_fusion", "se_extratrees", "se_forest", "se_ensemble", "late_fusion")
QUESTIONS = {  # question -> (new arm, old arm), compared at the same readout
    "MicroNet instead of both classical models, on SE": ("micronet", "se_ensemble"),
    "MicroNet instead of the multiscale forest, on SE": ("micronet", "se_forest"),
    "MicroNet as the SE part of the late fusion": ("micronet_fused", "late_fusion"),
}
CONTROL_QUESTION = "MicroNet weights instead of random weights"


# ---------------------------------------------------------------------------
# Network: U-Net with a ResNet-50 encoder, as built by segmentation_models_pytorch
# ---------------------------------------------------------------------------
class Stage(nn.Module):
    """Double the size, join the encoder features of that size, then convolve twice."""

    def __init__(self, below: int, skip: int, out: int):
        super().__init__()

        def convolve(a: int, b: int) -> nn.Sequential:
            layer = nn.Conv2d(a, b, 3, padding=1, bias=False)
            nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
            return nn.Sequential(layer, nn.BatchNorm2d(b), nn.ReLU(inplace=True))

        self.join, self.refine = convolve(below + skip, out), convolve(out, out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = functional.interpolate(x, scale_factor=2, mode="nearest")
        return self.refine(self.join(x if skip is None else torch.cat([x, skip], 1)))


class UNet(nn.Module):
    def __init__(self, weights: dict | None):
        super().__init__()
        self.encoder = torchvision.models.resnet50(weights=None)
        if weights is not None:
            self.encoder.load_state_dict(weights)  # strict: every entry has to match
        self.encoder.fc = nn.Identity()  # the classification head is not used
        sizes = ((2048, 1024, 256), (256, 512, 128), (128, 256, 64), (64, 64, 32), (32, 0, 16))
        self.decoder = nn.ModuleList(Stage(*s) for s in sizes)
        self.head = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Carbide logit of every pixel."""
        e = self.encoder
        f1 = e.relu(e.bn1(e.conv1(x)))
        f2 = e.layer1(e.maxpool(f1))
        f3 = e.layer2(f2)
        f4 = e.layer3(f3)
        x = e.layer4(f4)
        for stage, skip in zip(self.decoder, (f4, f3, f2, f1, None)):
            x = stage(x, skip)
        return self.head(x)


def load_weights() -> dict:
    base.check(WEIGHTS.is_file(), f"download {WEIGHTS_URL} to {WEIGHTS.parent}")
    digest = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    base.check(digest == WEIGHTS_SHA256, "the MicroNet weight file is not the recorded one")
    return torch.load(WEIGHTS, map_location="cpu", weights_only=True)  # runs no stored code


def to_input(images: np.ndarray) -> torch.Tensor:
    """(n, height, width) grey images in 0..1 as a normalized three-channel batch."""
    x = torch.from_numpy(images.astype(np.float32))[:, None]
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (MEAN, STD))
    return ((x - mean) / std).to(memory_format=torch.channels_last)


def dice_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """0.7 cross-entropy + 0.3 Dice over the whole batch."""
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return 0.7 * functional.binary_cross_entropy_with_logits(logits, target) + 0.3 * dice


# ---------------------------------------------------------------------------
# Training crops
# ---------------------------------------------------------------------------
def cut(image: np.ndarray, mask: np.ndarray, size: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """The same random square in one of its eight orientations, from image and mask."""
    y, x = (int(rng.integers(n - size + 1)) for n in image.shape)
    turns, flip = int(rng.integers(4)), rng.random() < 0.5

    def take(a: np.ndarray) -> np.ndarray:
        a = np.rot90(a[y : y + size, x : x + size], turns)
        return a[:, ::-1] if flip else a

    return take(image), take(mask)


def disturb(a: np.ndarray, rng) -> np.ndarray:
    """Noise, brightness or gamma, blur or sharpening, and contrast, each by chance."""
    if rng.random() < 0.5:
        a = a + rng.normal(0, np.sqrt(rng.uniform(10, 50)) / 255, a.shape)
    if rng.random() < 0.5:
        if rng.random() < 0.5:
            a = a + rng.uniform(-0.25, 0.25)
        else:
            a = np.clip(a, 0, 1) ** rng.uniform(0.8, 1.2)
    if rng.random() < 0.5:
        local = uniform_filter(a, 3)
        if rng.random() < 0.5:
            a = local
        else:
            alpha, light = rng.uniform(0.2, 0.5), rng.uniform(0.5, 1.0)
            a = (1 - alpha) * a + alpha * ((9 + light) * a - 9 * local)
    if rng.random() < 0.25:
        a = a * rng.uniform(0.7, 1.3)
    return np.clip(a, 0, 1)


def train_network(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    weights: dict | None,
    seed: int,
    steps: int = STEPS,
    crop: int = CROP,
    log=None,
) -> tuple[UNet, list[float]]:
    torch.manual_seed(seed)
    rng, losses = np.random.default_rng(seed), []
    net = UNet(weights).to(memory_format=torch.channels_last).train()
    optimizer = torch.optim.Adam(net.parameters(), lr=LEARNING_RATES[0], fused=True)
    for step in range(steps):
        if step == round(0.8 * steps):
            for group in optimizer.param_groups:
                group["lr"] = LEARNING_RATES[1]
        crops = [cut(image, mask, crop, rng) for image, mask in zip(images, masks)]
        x = to_input(np.stack([disturb(a, rng) for a, _ in crops]))
        y = torch.from_numpy(np.stack([m for _, m in crops]).astype(np.float32))[:, None]
        loss = dice_bce(net(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if log:
            log(step, losses)
    return net.eval(), losses


def score_map(net: UNet, image: np.ndarray) -> np.ndarray:
    """Carbide score of every pixel of one whole region."""
    with torch.inference_mode():
        return torch.sigmoid(net(to_input(normalize(image)[None])))[0, 0].double().numpy()


def fingerprint(net: UNet) -> str:
    digest = hashlib.sha256()
    for value in net.state_dict().values():
        digest.update(value.contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------
def training_code() -> str:
    """Hash of everything that shapes a trained network and its score map."""
    parts = (Stage, UNet, to_input, dice_bce, cut, disturb, train_network, score_map)
    numbers = (STEPS, CROP, LEARNING_RATES, MEAN, STD, WEIGHTS_SHA256, THREADS)
    text = "".join(inspect.getsource(part) for part in parts) + repr(numbers)
    return hashlib.sha256(text.encode()).hexdigest()


def network_maps(
    dataset: Dataset, train: list[dict], held_out: dict, name: str, weights: dict | None,
    seed: int, store: Path | None, **options,
) -> tuple[dict, dict[str, np.ndarray]]:  # fmt: skip
    """Train one network on the training regions and map the held-out SE images.

    With a store the result is kept at once, so an interrupted run goes on where it stopped.
    A kept result is used again only if the training code and its numbers are unchanged.
    """
    specimens = "+".join(sorted({r["specimen"] for r in train}))
    path = store / f"{name}__{specimens}__seed{seed}.npz" if store else None
    if path and path.is_file():
        with np.load(path) as kept:
            entry = json.loads(str(kept["entry"]))
            base.check(entry["training_code"] == training_code(), f"{path.name} is outdated")
            return entry, {roi: kept[roi].astype(float) for roi in held_out}
    start = time.perf_counter()
    images = [normalize(dataset.image(r["roi"], SE)) for r in train]
    masks = [dataset.label(r["roi"]) for r in train]
    net, losses = train_network(images, masks, weights, seed, **options)
    maps = {roi: score_map(net, image) for roi, image in held_out.items()}
    tenth = max(len(losses) // 10, 1)
    entry = {
        "arm": name,
        "trained_on": specimens,
        "seed": seed,
        "steps": len(losses),
        "loss_first_tenth": float(np.mean(losses[:tenth])),
        "loss_last_tenth": float(np.mean(losses[-tenth:])),
        "seconds": round(time.perf_counter() - start, 1),
        "fingerprint": fingerprint(net),
        "training_code": training_code(),
    }
    if path:
        part = path.with_suffix(".part.npz")
        exact = {roi: m.astype(np.float32) for roi, m in maps.items()}  # PyTorch works in float32
        np.savez(part, entry=np.array(json.dumps(entry)), **exact)
        part.replace(path)
        print(json.dumps(entry), flush=True)
    return entry, maps


def measure_fold(
    dataset: Dataset, train: list[dict], test: list[dict], name: str, weights: dict | None,
    pixels, forests: dict, store: Path | None = None, **options,
) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Finish one fold's acquisitions and predictions without held-out labels."""
    images, paid = {}, {}
    for region in test:
        roi, replay = region["roi"], Replay(region, dataset.image)
        images[roi] = {v: replay.request(v).image for v in (BSE, SE)}  # pay first
        paid[roi] = {
            "specimen": region["specimen"],
            "roi": roi,
            "requested": ";".join(replay.requested),
            "cost_proxy": float(replay.cost),
            "cost_us_per_px": float(replay.cost / images[roi][SE].size),
        }
    held_out = {roi: views[SE] for roi, views in images.items()}
    log, singles = [], []
    for seed in SEEDS:
        entry, maps = network_maps(
            dataset, train, held_out, name, weights, seed, store, **options
        )
        log.append(entry)
        singles.append(maps)
    records = []
    for roi in images:
        maps = {NET: sum(m[roi] for m in singles) / len(singles)}
        results = [(name, *dm.fuse(maps, ARMS["micronet"]))]
        for entry, single in zip(log, singles):
            results.append((f"{name}_seed{entry['seed']}", single[roi], single[roi] >= 0.5))
        if forests:
            maps |= {c: pixels.score_map(tree, c, images[roi]) for c, tree in forests.items()}
            results.append(("micronet_fused", *dm.fuse(maps, ARMS["micronet_fused"])))
        for policy, score, mask in results:
            for readout, area in (("hard", mask.mean()), ("soft", score.mean())):
                records.append(
                    {
                        **paid[roi],
                        "policy": f"{policy}/{readout}",
                        "prediction": float(area),
                        "mask": mask if readout == "hard" else None,
                    }
                )
    return records, log


def run(
    dataset: Dataset, name: str, weights: dict | None, store: Path | None = None,
    expected: dict | None = None, **options,
) -> tuple[list[dict], list[dict], dict]:  # fmt: skip
    """All folds. The arm `micronet` also fits the two BSE models again, for the fusion."""
    pixels, folds, rows, log = dm.Pixels(dataset), list(dataset.folds()), [], []
    parts = (E_B, F_B) if name == "micronet" else ()
    forests = [{c: pixels.fit(c, train) for c in parts} for _, train, _ in folds]
    if expected is not None:  # checked before the long training starts
        same = len(pixels.models) == 6 and all(expected[k] == v for k, v in pixels.models.items())
        base.check(same, "the BSE models differ from detector_models.py")
        print("The six BSE models equal those of detector_models.py", flush=True)
    for (_, train, test), trees in zip(folds, forests):
        records, entries = measure_fold(
            dataset, train, test, name, weights, pixels, trees, store, **options
        )
        rows += base.score(dataset, records)  # opens held-out labels, predictions are frozen
        log += entries
    return rows, log, pixels.models


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def by_etchant(rows: list[dict], policy: str) -> dict:
    """Area error, bias and mask overlap for the two etchants, averaged like the MAE."""
    result = {}
    for etchant in ("Nital", "Vilella"):
        group = [r for r in rows if r["policy"] == policy and r["roi"].endswith(etchant)]
        if group:
            keys = {"mae_pp": "error_pp", "bias_pp": "signed_error_pp", "iou": "iou"}
            result[etchant] = {k: base.macro_mean(group, key) for k, key in keys.items()}
    return result


def build_summary(rows: list[dict]) -> dict:
    """Everything that follows from the saved region rows alone."""
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    metrics = {p: dm.describe_policy([r for r in rows if r["policy"] == p]) for p in policies}
    questions = dict(QUESTIONS)
    if "random_start/hard" in metrics:
        questions[CONTROL_QUESTION] = ("micronet", "random_start")
    answers = {
        question: {
            readout: dm.compare(rows, f"{a}/{readout}", f"{b}/{readout}")
            for readout in ("hard", "soft")
        }
        for question, (a, b) in questions.items()
    }

    def tests(a: str, b: str, change: dict) -> dict:
        new, old = metrics[a], metrics[b]
        passed = {
            "area_error_helped": change["verdict"] == "helped",
            "no_more_wrong_stops": new["wrong_stops"] <= old["wrong_stops"],
            "mask_overlap_not_lower": new["iou"] >= old["iou"],
        }
        return {"new": a, "old": b, **passed, "all_three": all(passed.values())}

    return {
        "metrics": metrics,
        "comparisons": answers,
        "decision": {
            q: tests(f"{a}/hard", f"{b}/hard", answers[q]["hard"])
            for q, (a, b) in QUESTIONS.items()
        },
        "by_etchant": {
            p: by_etchant(rows, p)
            for p in (PRIMARY, REFERENCE, "micronet_fused/hard", "late_fusion/hard")
        },
    }


def settings() -> dict:
    return {
        "input": "SE low, clipped to its own 1st and 99th percentile",
        "architecture": "U-Net, ResNet-50 encoder, decoder channels 256 128 64 32 16, one output",
        "encoder_start": "MicroNet v1.1",
        "trained_layers": "all",
        "seeds": SEEDS,
        "steps": STEPS,
        "batch": "one crop from each of the 8 training regions",
        "crop_px": CROP,
        "optimizer": "Adam",
        "learning_rates": LEARNING_RATES,
        "learning_rate_drop_at": 0.8,
        "loss": "0.7 binary cross-entropy + 0.3 Dice",
        "normalization": {"mean": MEAN, "std": STD},
        "prediction": "whole region at once, mean of the three networks",
        "mask_threshold": 0.5,
        "tolerance_pp": TOLERANCE_PP,
        "arms": {
            arm: {p if p == NET else f"{p[0]} {'+'.join(p[1])}": w for p, w in weights.items()}
            for arm, weights in ARMS.items()
        },
        "device": f"CPU, {THREADS} threads, KMP_AFFINITY={os.environ['KMP_AFFINITY']}",
    }


# ---------------------------------------------------------------------------
# Self-test on synthetic images
# ---------------------------------------------------------------------------
def self_test() -> None:
    check, rng = base.check, np.random.default_rng(0)
    weights = load_weights()
    torch.manual_seed(0)
    net, scratch = UNet(weights), UNet(None)
    inner = net.encoder.state_dict()
    check(len(inner) == len(weights) - 2, "unexpected number of encoder entries")
    check(all(torch.equal(inner[k], weights[k]) for k in inner), "encoder is not MicroNet")
    check(not torch.equal(scratch.encoder.conv1.weight, weights["conv1.weight"]), "control")
    check(net.eval()(torch.zeros(1, 3, 96, 96)).shape == (1, 1, 96, 96), "output size")
    print("ok  weight file verified, every encoder entry loaded, output in image size")

    mask = base.Synthetic().labels["s1_r0"]
    seen = set()
    for _ in range(200):
        a, m = cut(mask.astype(float), mask, 64, rng)
        check(a.shape == (64, 64) and np.array_equal(a, m.astype(float)), "image and mask split")
        b = disturb(a, rng)
        check(b.shape == a.shape and np.isfinite(b).all(), "bad crop values")
        check(0 <= b.min() and b.max() <= 1, "crop outside [0, 1]")
        seen.add(cut(np.arange(9.0).reshape(3, 3), np.zeros((3, 3)), 3, rng)[0].tobytes())
    check(len(seen) == 8, "not all eight orientations occur")
    print("ok  crops: image and mask stay aligned, eight orientations, values in [0, 1]")

    z, t = torch.tensor([[2.0, -1.0, 0.5]]), torch.tensor([[1.0, 0.0, 1.0]])
    p = 1 / (1 + np.exp(-z.numpy()))
    direct = -np.mean(t.numpy() * np.log(p) + (1 - t.numpy()) * np.log(1 - p)) * 0.7
    direct += 0.3 * (1 - (2 * (p * t.numpy()).sum() + 1) / (p.sum() + t.numpy().sum() + 1))
    check(np.isclose(dice_bce(z, t).item(), direct, atol=1e-6), "wrong loss")
    maps = {c: rng.random((32, 32)) for c in (E_B, F_B, NET)}
    score, fused = dm.fuse(maps, ARMS["micronet_fused"])
    expected = 0.25 * (maps[E_B] + maps[F_B]) / 2 + 0.75 * maps[NET]
    check(np.allclose(score, expected, rtol=0, atol=1e-12), "wrong fused score")
    check((fused == (expected >= 0.5))[np.abs(expected - 0.5) > 1e-12].all(), "wrong mask")
    check(all(sum(w.values()) == 1 for w in ARMS.values()), "weights must sum to 1")
    print("ok  loss and 25/75 fusion against direct calculations")

    quick = {"steps": 2, "crop": 64}
    for specimen, train, test in base.Synthetic().folds():

        def measure(data):
            pixels = dm.Pixels(data)
            forests = {c: pixels.fit(c, train) for c in (E_B, F_B)}
            return measure_fold(data, train, test, "micronet", weights, pixels, forests, **quick)

        data = base.Synthetic()  # fresh data and caches, so every use shows up as a read
        frozen, log = measure(data)
        reads = [view for roi, view in data.reads if roi in {r["roi"] for r in test}]
        check("label" not in reads, "a held-out label was read before scoring")
        check(sorted(reads) == sorted((BSE, SE) * len(test)), "reads differ from requests")
        again, log_again = measure(base.Synthetic(inverted_labels=specimen))
        same = all(a["prediction"] == b["prediction"] for a, b in zip(frozen, again, strict=True))
        prints = [[e["fingerprint"] for e in entries] for entries in (log, log_again)]
        check(same and prints[0] == prints[1], "held-out labels changed a network or a result")
    print("ok  split isolation: held-out labels unread and irrelevant, two equal runs agree")

    with tempfile.TemporaryDirectory() as folder:
        store = Path(folder)
        rows, log, trees = run(base.Synthetic(), "micronet", weights, store, **quick)
        kept = run(base.Synthetic(), "micronet", weights, store, **quick)  # from the kept maps
        check(kept == (rows, log, trees), "kept maps give another result")
        control, control_log, _ = run(base.Synthetic(), "random_start", None, **quick)
        prints = {e["fingerprint"] for e in log + control_log}
        check(len(prints) == 18 and len(trees) == 6, "models are not distinct")
        check(len(rows) == 12 * 2 * 5 and len(control) == 12 * 2 * 4, "wrong number of rows")
        for row in rows + control:
            low = 0.3 if row["roi"][-1] in "01" else 0.5
            check(row["requested"] == f"{BSE};{SE}", "wrong request sequence")
            check(np.isclose(row["cost_us_per_px"], 2 * low), "wrong charge")
            check((row["iou"] is None) == row["policy"].endswith("soft"), "only masks have an IoU")
        for policy in {r["policy"] for r in rows}:
            group = [r for r in rows if r["policy"] == policy]
            direct = np.mean([np.mean([r["error_pp"] for r in group if r["specimen"] == s])
                              for s in ("s0", "s1", "s2")])  # fmt: skip
            check(np.isclose(dm.describe_policy(group)["mae_pp"], direct), "wrong aggregate")

        def stand_in(arm):  # saved rows are replaced by copies of the synthetic ones
            kinds = [r for r in rows if r["policy"].startswith("micronet_seed17/")]
            return [{**r, "policy": f"{arm}/{r['policy'].split('/')[1]}"} for r in kinds]

        named = [r for arm in SAVED_ARMS for r in stand_in(arm)] + rows
        named = [{**r, "roi": r["roi"] + ("_Nital", "_Vilella")[int(r["roi"][-1]) % 2]}
                 for r in named]  # fmt: skip
        check(finish(named, log, {}, store)["comparisons"].keys() == QUESTIONS.keys(), "summary")
        renamed = [{**r, "roi": r["roi"] + ("_Nital", "_Vilella")[int(r["roi"][-1]) % 2]}
                   for r in control]  # fmt: skip
        check(CONTROL_QUESTION in finish(named + renamed, log, {}, store)["comparisons"], "control")
    print("ok  requests, charges, 18 distinct networks, resuming, aggregates, summary and files")

    data = base.Synthetic(size=256)
    _, train, test = next(data.folds())
    images = [normalize(data.image(r["roi"], SE)) for r in train]
    net, losses = train_network(images, [data.label(r["roi"]) for r in train], weights, 17, 60, 64)
    overlap = [
        base.iou(score_map(net, data.image(r["roi"], SE)) >= 0.5, data.label(r["roi"]))
        for r in test
    ]
    check(np.mean(losses[-6:]) < 2 / 3 * np.mean(losses[:3]), "the loss did not fall")
    check(min(overlap) > 0.6, f"the network learned too little: IoU {overlap}")
    print(f"ok  learns: loss {losses[0]:.2f} -> {losses[-1]:.2f}, IoU from {min(overlap):.2f}")
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def provenance(data: Path, saved: Path) -> dict:
    origin = dm.provenance(data, TRACK / "results" / "roi_results.csv")
    code = (TRACK / n for n in ("micronet.py", "detector_models.py", "run.py"))
    return {
        **{k: origin[k] for k in ("source", "input_sha256", "starter_sha256")},
        "code_sha256": base.sha256(*code),
        "reused_rows_sha256": base.sha256(saved / "roi_results.csv"),
        "micronet_url": WEIGHTS_URL,
        "micronet_sha256": WEIGHTS_SHA256,
    }


def finish(rows: list[dict], log: list[dict], extra: dict, out: Path) -> dict:
    """Write the region rows and the summary that follows from them."""
    out.mkdir(parents=True, exist_ok=True)
    dm.write_rows(rows, out / "roi_results.csv")
    base.check(dm.read_rows(out / "roi_results.csv") == rows, "the CSV lost information")
    summary = {
        "track": "sem_cv",
        "experiment": "pretrained MicroNet network on SE",
        "status": "EXPERIMENTAL",
        "data": rows[0]["data"],
        "settings": settings(),
        **build_summary(rows),
        "networks": log,
        **extra,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": dm.scipy.__version__,
            "scikit-learn": dm.sklearn.__version__,
        },
    }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRACK / ".cache" / "processed")
    saved = TRACK / "results" / "detector_models"
    parser.add_argument("--saved", type=Path, default=saved, help="classical results")
    parser.add_argument("--out", type=Path, default=TRACK / "results" / "micronet")
    parser.add_argument("--maps", type=Path, default=STORE, help="kept score maps")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    dataset, weights = Dataset(args.data), load_weights()
    base.require_standard_input(dataset)
    base.check(not dataset.synthetic, "the real run needs the real HCCI subset")
    origin, start = provenance(args.data, args.saved), time.perf_counter()
    saved = json.loads((args.saved / "summary.json").read_text(encoding="utf-8"))
    old = [r for r in dm.read_rows(args.saved / "roi_results.csv")
           if r["policy"].split("/")[0] in (*SAVED_ARMS, "training_mean")]  # fmt: skip
    base.check(len(old) == 12 * (2 * len(SAVED_ARMS) + 2), f"saved rows: {len(old)}")
    old = [{**r, "source": "detector_models.py, saved"} for r in old]
    args.maps.mkdir(parents=True, exist_ok=True)

    rows, log, trees = run(dataset, "micronet", weights, args.maps, saved["model_fingerprints"])
    rows = [{**r, "source": "micronet.py"} for r in rows]
    answer = build_summary(rows + old)["comparisons"][next(iter(QUESTIONS))]["hard"]["verdict"]
    if answer == "helped":
        print("The planned control follows: the same networks from random weights", flush=True)
        control, control_log, _ = run(dataset, "random_start", None, args.maps)
        rows += [{**r, "source": "micronet.py"} for r in control]
        log += control_log
    extra = {
        "checks": {"bse_models_equal": len(trees), "control_was_run": answer == "helped"},
        "runtime_s": round(time.perf_counter() - start, 1),
        "training_s": round(sum(e["seconds"] for e in log), 1),
        "bse_model_fingerprints": trees,
        "provenance": origin,
    }
    for policy, m in finish(rows + old, log, extra, args.out)["metrics"].items():
        overlap = "" if m["iou"] is None else f"  IoU {m['iou']:.2f}"
        print(f"{policy:<26}{m['mae_pp']:6.2f} pp  {m['within_tolerance']:2d}/12{overlap}")
    print(f"Wrote roi_results.csv and summary.json to {args.out}")


if __name__ == "__main__":
    main()
