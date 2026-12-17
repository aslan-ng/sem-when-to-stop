"""Fit a U-Net decoder with a frozen or partially fine-tuned MicroNet encoder."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from reliable_sem.core import normalize


class CarbideUNet(nn.Module):
    def __init__(self, encoder_weights: dict) -> None:
        super().__init__()
        self.encoder = resnet18()
        self.encoder.fc = nn.Identity()
        self.encoder.load_state_dict(encoder_weights)
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        self.decoder = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(inputs, outputs, 3, padding=1),
                nn.GroupNorm(4, outputs),
                nn.ReLU(),
            )
            for inputs, outputs in ((768, 64), (192, 32), (96, 16), (80, 8))
        )
        self.mask = nn.Conv2d(8, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def decoder_input(self, image: torch.Tensor) -> torch.Tensor:
        learn_encoder = self.encoder.layer4[0].conv1.weight.requires_grad
        with torch.set_grad_enabled(learn_encoder and torch.is_grad_enabled()):
            net = self.encoder
            x1 = net.relu(net.bn1(net.conv1((image - self.mean) / self.std)))
            x2 = net.layer1(net.maxpool(x1))
            x3 = net.layer2(x2)
            x4 = net.layer3(x3)
            x = net.layer4(x4)
        for block, skip in zip(self.decoder[:3], (x4, x3, x2), strict=True):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        x = F.interpolate(x, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat((x, x1), dim=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.decoder[-1](self.decoder_input(image))
        return F.interpolate(
            self.mask(x), size=image.shape[-2:], mode="bilinear", align_corners=False
        )


def training_patch(image: np.ndarray, mask: np.ndarray, size: int, rng) -> np.ndarray:
    top = rng.integers(image.shape[0] - size + 1)
    left = rng.integers(image.shape[1] - size + 1)
    region = np.s_[top : top + size, left : left + size]
    pair = np.stack((image[region], mask[region]))
    pair = np.rot90(pair, rng.integers(4), axes=(-2, -1))
    if rng.integers(2):
        pair = pair[..., ::-1]
    return pair


def fit(
    pairs: list, weights: dict, config: dict, device: torch.device, extra: tuple = ()
) -> CarbideUNet:
    seed = config["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    size = config["tile"] + 2 * config["context"]
    model = CarbideUNet(weights).to(device)
    decoder = list(model.decoder.parameters()) + list(model.mask.parameters())
    params = [{"params": decoder, "lr": config["learning_rate"]}]
    if config.get("encoder_lr"):
        model.encoder.layer4.requires_grad_(True)
        params.append({"params": model.encoder.layer4.parameters(), "lr": config["encoder_lr"]})
    optimizer = torch.optim.AdamW(params)
    original = [(normalize(image).astype(np.float32), mask) for image, mask in pairs]
    expanded = [(normalize(image).astype(np.float32), mask) for image, mask in extra]
    area_weight = config.get("area_weight", 0.0)
    for _ in range(config["steps"]):
        selected = original
        if expanded:
            count = len(original) // 2
            selected = (
                [original[i] for i in rng.choice(len(original), count, replace=False)]
                + [expanded[i] for i in rng.choice(len(expanded), count, replace=True)]
            )
        batch = np.stack([training_patch(image, mask, size, rng) for image, mask in selected])
        if config.get("photometric"):
            image = batch[:, 0]
            scale = rng.uniform(0.8, 1.2, (len(batch), 1, 1))
            offset = rng.uniform(-0.06, 0.06, (len(batch), 1, 1))
            noise = rng.normal(0, 0.015, image.shape)
            image[:] = np.clip(scale * image + offset + noise, 0, 1)
        batch = torch.from_numpy(batch).to(device)
        target = batch[:, 1:2]
        logits = model(batch[:, 0:1])
        probs = logits.sigmoid()
        intersection = (probs * target).sum(dim=(1, 2, 3))
        area = (probs + target).sum(dim=(1, 2, 3))
        dice_loss = 1 - ((2 * intersection + 1) / (area + 1)).mean()
        loss = F.binary_cross_entropy_with_logits(logits, target) + dice_loss
        if area_weight:
            bias = (probs - target).mean(dim=(1, 2, 3)).abs().mean()
            loss = loss + area_weight * bias
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


def predict(model: CarbideUNet, image: np.ndarray, config: dict) -> np.ndarray:
    return predict_probability(model, image, config) >= config["threshold"]


@torch.inference_mode()
def predict_probability(model: CarbideUNet, image: np.ndarray, config: dict) -> np.ndarray:
    tile = config["tile"]
    context = config["context"]
    height, width = image.shape
    pad_bottom = (-height) % tile
    pad_right = (-width) % tile
    image = np.pad(
        normalize(image).astype(np.float32),
        ((context, context + pad_bottom), (context, context + pad_right)),
        mode="reflect",
    )
    size = tile + 2 * context
    coordinates = [
        (y, x) for y in range(0, height, tile) for x in range(0, width, tile)
    ]
    output = np.empty((height + pad_bottom, width + pad_right), dtype=np.float32)
    for start in range(0, len(coordinates), 8):
        locations = coordinates[start : start + 8]
        batch = np.stack([image[y : y + size, x : x + size] for y, x in locations])
        batch = torch.from_numpy(batch[:, None]).to(model.mean.device)
        scores = model(batch)[:, 0].sigmoid()
        scores = scores[:, context : context + tile, context : context + tile].cpu().numpy()
        for (y, x), score in zip(locations, scores, strict=True):
            output[y : y + tile, x : x + tile] = score
    return output[:height, :width]
