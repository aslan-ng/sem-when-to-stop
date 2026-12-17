"""Track A, experiment 3: a frozen ResNet-18 MicroNet encoder with a small U-Net decoder.

A cheaper transfer from the same image collection. One decoder is trained per held-out specimen,
on the SE images of the other two. The setting was fixed before any network was scored. This
script only keeps the score maps: `ensembles.py` scores them. Same requirements as `micronet.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import tempfile
import time
from pathlib import Path

import micronet as c  # first: it sets the threads
import numpy as np
import torch
import torchvision
from micronet import BSE, SE, Dataset, Replay, base, normalize
from torch import nn
from torch.nn import functional

WEIGHTS = c.MICRONET / "resnet18_imagenet-micronet_weights.pth"
WEIGHTS_URL = (
    "https://huggingface.co/jstuckner/microscopy-resnet18-imagenet-micronet/resolve/"
    "bed9ea4ebde26528ec5820a589b3dd9f4892adff/" + WEIGHTS.name
)
WEIGHTS_SHA256 = "f9ba47f142a81585f8980bd08c85da807f46dcf2db449c439954adbeb44ba82d"
STORE = c.MICRONET / "resnet18-maps"

SEED, STEPS, CROP = 17, 96, 256
LEARNING_RATE, WEIGHT_DECAY = 1e-3, 0.01
TILE, CONTEXT = 256, 128  # both are multiples of the network's stride of 32


class FrozenUNet(nn.Module):
    def __init__(self, weights: dict):
        super().__init__()
        self.encoder = torchvision.models.resnet18(weights=None)
        self.encoder.fc = nn.Identity()  # the file holds no classification head
        self.encoder.load_state_dict(weights)  # strict: every entry has to match
        self.encoder.requires_grad_(False)
        sizes = ((512, 256, 128), (128, 128, 64), (64, 64, 32), (32, 64, 16), (16, 0, 16))
        self.decoder = nn.ModuleList(c.Stage(*s) for s in sizes)
        self.head = nn.Conv2d(16, 1, 3, padding=1)
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode: bool = True) -> FrozenUNet:
        super().train(mode)
        self.encoder.eval()  # its BatchNorm statistics stay those of the published file
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Carbide logit of every pixel."""
        e = self.encoder
        with torch.no_grad():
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
    base.check(digest == WEIGHTS_SHA256, "the ResNet-18 weight file is not the recorded one")
    return torch.load(WEIGHTS, map_location="cpu", weights_only=True)  # runs no stored code


def is_frozen(net: FrozenUNet, weights: dict) -> bool:
    """Every encoder weight and BatchNorm statistic still equals the published file."""
    state = net.encoder.state_dict()
    return state.keys() == weights.keys() and all(torch.equal(state[k], weights[k]) for k in state)


def bce_dice(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy + Dice over the whole batch."""
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)
    return functional.binary_cross_entropy_with_logits(logits, target) + dice


def train_decoder(
    images: list[np.ndarray],
    masks: list[np.ndarray],
    weights: dict,
    fold: int,
    steps: int = STEPS,
    crop: int = CROP,
) -> tuple[FrozenUNet, list[float]]:
    """Every step sees one crop of each training region, in one of eight orientations."""
    rng, losses = np.random.default_rng([SEED, fold]), []
    torch.manual_seed(int(rng.integers(2**31)))
    net = FrozenUNet(weights).to(memory_format=torch.channels_last).train()
    trained = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for _ in range(steps):
        crops = [c.cut(image, mask, crop, rng) for image, mask in zip(images, masks)]
        x = c.to_input(np.stack([a for a, _ in crops]))
        y = torch.from_numpy(np.stack([m for _, m in crops]).astype(np.float32))[:, None]
        loss = bce_dice(net(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return net.eval(), losses


def score_map(net: nn.Module, image: np.ndarray) -> np.ndarray:
    """Carbide score of every pixel. Each tile is predicted with context and keeps its middle."""
    padded = np.pad(normalize(image), CONTEXT, mode="reflect")
    score = np.empty(image.shape, np.float32)
    with torch.inference_mode():
        for y in range(0, image.shape[0], TILE):
            for x in range(0, image.shape[1], TILE):
                window = padded[y : y + TILE + 2 * CONTEXT, x : x + TILE + 2 * CONTEXT]
                tile = torch.sigmoid(net(c.to_input(window[None])))[0, 0].numpy()
                inner = tile[CONTEXT:-CONTEXT, CONTEXT:-CONTEXT]
                score[y : y + TILE, x : x + TILE] = inner
    return score


def code_hash() -> str:
    """Hash of everything that shapes a trained decoder and its score map."""
    parts = (c.Stage, FrozenUNet, c.to_input, c.cut, bce_dice, train_decoder, score_map)
    numbers = (SEED, STEPS, CROP, LEARNING_RATE, WEIGHT_DECAY, TILE, CONTEXT)
    numbers += (c.MEAN, c.STD, WEIGHTS_SHA256, c.THREADS)
    text = "".join(inspect.getsource(part) for part in parts) + repr(numbers)
    return hashlib.sha256(text.encode()).hexdigest()


def measure_fold(
    dataset: Dataset, fold: int, held_out: str, train: list[dict], test: list[dict],
    weights: dict, store: Path, **options,
) -> tuple[dict, dict[str, np.ndarray]]:  # fmt: skip
    """Pay for the held-out views, train one decoder and map the held-out SE images.

    Reads no held-out label. The result is kept at once and used again while the code is the same.
    """
    path = store / f"resnet18__held_out_{held_out}.npz"
    if path.is_file():
        with np.load(path) as kept:
            entry = json.loads(str(kept["entry"]))
            base.check(entry["code_sha256"] == code_hash(), f"{path.name} is outdated")
            return entry, {r["roi"]: kept[r["roi"]] for r in test}
    images, paid = {}, {}
    for region in test:
        replay = Replay(region, dataset.image)
        image = [replay.request(view).image for view in (BSE, SE)][-1]  # BSE is paid for too
        images[region["roi"]] = image
        paid[region["roi"]] = {
            "requested": ";".join(replay.requested),
            "cost_us_per_px": float(replay.cost / image.size),
        }
    start = time.perf_counter()
    net, losses = train_decoder(
        [normalize(dataset.image(r["roi"], SE)) for r in train],
        [dataset.label(r["roi"]) for r in train],
        weights, fold, **options,
    )  # fmt: skip
    trained = time.perf_counter()
    maps = {roi: score_map(net, image) for roi, image in images.items()}
    done = time.perf_counter()
    base.check(is_frozen(net, weights), "training changed the encoder")
    base.check(all(np.isfinite(m).all() for m in maps.values()), "a score is not finite")
    tenth = max(len(losses) // 10, 1)
    entry = {
        "network": "resnet18",
        "held_out": held_out,
        "trained_on": sorted({r["specimen"] for r in train}),
        "seed": [SEED, fold],
        "steps": len(losses),
        "loss_first_tenth": float(np.mean(losses[:tenth])),
        "loss_last_tenth": float(np.mean(losses[-tenth:])),
        "training_s": round(trained - start, 1),
        "inference_s": round(done - trained, 1),
        "encoder_unchanged": True,
        "fingerprint": c.fingerprint(net),
        "code_sha256": code_hash(),
        "regions": {
            roi: {**paid[roi], "hard": float((m >= 0.5).mean()), "soft": float(m.mean(dtype=float))}
            for roi, m in maps.items()
        },
    }
    part = path.with_suffix(".part.npz")
    np.savez_compressed(part, entry=np.array(json.dumps(entry)), losses=losses, **maps)
    part.replace(path)
    return entry, maps


def run(dataset: Dataset, weights: dict, store: Path, **options) -> tuple[list[dict], dict]:
    store.mkdir(parents=True, exist_ok=True)
    entries, maps = [], {}
    for fold, (held_out, train, test) in enumerate(dataset.folds()):
        entry, part = measure_fold(dataset, fold, held_out, train, test, weights, store, **options)
        entries.append(entry)
        maps |= part
    return entries, maps


# ---------------------------------------------------------------------------
# Self-test on synthetic images
# ---------------------------------------------------------------------------
def self_test() -> None:
    check, rng, weights = base.check, np.random.default_rng(0), load_weights()
    torch.manual_seed(0)
    net = FrozenUNet(weights).train()
    check(is_frozen(net, weights), "encoder is not the published one")
    before = {k: v.clone() for k, v in net.state_dict().items()}
    x = c.to_input(rng.random((2, 64, 64)))
    y = torch.from_numpy((rng.random((2, 1, 64, 64)) > 0.5).astype(np.float32))
    logits = net(x)
    check(logits.shape == (2, 1, 64, 64) and torch.isfinite(logits).all().item(), "output")
    trained = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    bce_dice(logits, y).backward()
    check(all(p.grad is None for p in net.encoder.parameters()), "gradient in the encoder")
    check(all(p.grad is not None and p.grad.abs().sum() > 0 for p in trained), "no gradient")
    optimizer.step()
    moved = {k for k, v in net.state_dict().items() if not torch.equal(v, before[k])}
    check(moved and not any(k.startswith("encoder") for k in moved), "wrong layers were trained")
    check(not any(m.training for m in net.encoder.modules()), "BatchNorm would be updated")
    print("ok  weights verified, one step trains the decoder and leaves the encoder unchanged")

    z, t = torch.tensor([[2.0, -1.0, 0.5]]), torch.tensor([[1.0, 0.0, 1.0]])
    p, q = 1 / (1 + np.exp(-z.numpy())), t.numpy()
    direct = -np.mean(q * np.log(p) + (1 - q) * np.log(1 - p))
    direct += 1 - (2 * (p * q).sum() + 1) / (p.sum() + q.sum() + 1)
    check(np.isclose(bce_dice(z, t).item(), direct, atol=1e-6), "wrong loss")

    class Mirror(nn.Module):  # its sigmoid returns the normalized image itself
        def forward(self, x):
            return torch.logit((x[:, :1] * c.STD[0] + c.MEAN[0]).clamp(1e-6, 1 - 1e-6))

    for shape in ((96, 96), (512, 768)):
        image = (255 * rng.random(shape)).astype(np.uint8)
        gap = np.abs(score_map(Mirror(), image) - normalize(image)).max()
        check(gap < 1e-5, f"tiles are misplaced: {gap}")
    net.eval()
    image = base.Synthetic(size=512).images["s0_r0", SE]
    tiled, whole = score_map(net, image), c.score_map(net, image)
    inside = np.s_[CONTEXT:-CONTEXT, CONTEXT:-CONTEXT]
    gap = np.abs(tiled - whole)[inside].mean()
    shifted = np.abs(np.roll(tiled, 1, axis=1) - whole)[inside].mean()
    check(gap < 0.2 * shifted, f"tiles and whole region disagree: {gap:.4f}, {shifted:.4f}")
    print("ok  loss against a direct calculation, tiles put every pixel back in its place")

    quick = {"steps": 2, "crop": 64}
    for fold, (specimen, train, test) in enumerate(base.Synthetic().folds()):
        results = []
        for data in (base.Synthetic(), base.Synthetic(inverted_labels=specimen)):
            with tempfile.TemporaryDirectory() as folder:
                args = (data, fold, specimen, train, test, weights, Path(folder))
                first, kept = measure_fold(*args, **quick), measure_fold(*args, **quick)
            check(first[0] == kept[0], "a kept result differs")
            check(all(np.array_equal(first[1][r], kept[1][r]) for r in first[1]), "kept maps")
            reads = [view for roi, view in data.reads if roi in {r["roi"] for r in test}]
            check(sorted(reads) == sorted((BSE, SE) * len(test)), "held-out reads")
            results.append(first)
        (a, maps_a), (b, maps_b) = results
        check(a["fingerprint"] == b["fingerprint"], "held-out labels changed the decoder")
        check(all(np.array_equal(maps_a[r], maps_b[r]) for r in maps_a), "held-out labels used")
        check(specimen not in a["trained_on"], "the held-out specimen is in training")
        check(all(v["requested"] == f"{BSE};{SE}" for v in a["regions"].values()), "requests")
    print("ok  held-out labels unread and irrelevant, both views paid for, kept results reused")

    data = base.Synthetic(size=256)
    _, train, test = next(data.folds())
    images = [normalize(data.image(r["roi"], SE)) for r in train]
    net, losses = train_decoder(images, [data.label(r["roi"]) for r in train], weights, 0, 60, 96)
    overlap = [base.iou(score_map(net, data.images[r["roi"], SE]) >= 0.5, data.labels[r["roi"]])
               for r in test]  # fmt: skip
    check(np.mean(losses[-6:]) < 2 / 3 * np.mean(losses[:3]), f"loss did not fall: {losses[::10]}")
    print(f"ok  learns: loss {losses[0]:.2f} -> {losses[-1]:.2f}, IoU from {min(overlap):.2f}")
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=c.TRACK / ".cache" / "processed")
    parser.add_argument("--maps", type=Path, default=STORE, help="kept score maps")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    dataset = Dataset(args.data)
    base.require_standard_input(dataset)
    base.check(not dataset.synthetic, "the real run needs the real HCCI subset")
    for entry in run(dataset, load_weights(), args.maps)[0]:  # no area or score is printed
        print(json.dumps({k: v for k, v in entry.items() if k != "regions"}), flush=True)


if __name__ == "__main__":
    main()
