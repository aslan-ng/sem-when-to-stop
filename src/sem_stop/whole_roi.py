"""Whole-region supervision of the final U-Net decoder block."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reliable_sem.core import normalize

SE_NEURAL_WEIGHT = 0.375
TOLERANCE = 0.05
MASK_TEMPERATURE = 0.05
SEGMENTATION_WEIGHT = 1.0
AREA_WEIGHT = 4.0
UPDATE_LR = 0.003
UPDATE_COUNT = 32
ARMS = {
    "pixel_only": (0.0, 0.0),
    "roi_mae": (AREA_WEIGHT, 0.0),
    "roi_excess5": (0.0, AREA_WEIGHT),
    "roi_mae_excess5": (AREA_WEIGHT, AREA_WEIGHT),
}


@dataclass
class Crop:
    features: torch.Tensor
    other_margin: torch.Tensor
    truth: torch.Tensor
    threshold: float
    grid: tuple[int, int]
    tile: int


@torch.no_grad()
def extract_crop(model, image, other_margin, truth, recipe, threshold):
    """Cache normalized decoder activations plus a one-cell bilinear halo."""
    tile, context = recipe["tile"], recipe["context"]
    h, w = image.shape
    if h % tile or w % tile or context < 2 or context % 2:
        raise ValueError("Expected complete aligned tiles and even context")
    x = np.pad(normalize(image).astype(np.float32), context, mode="reflect")
    side = tile + 2 * context
    xy = [(y, x) for y in range(0, h, tile) for x in range(0, w, tile)]
    conv, norm, _ = model.decoder[-1]
    lo = context // 2 - 1
    hi = lo + tile // 2 + 2
    parts = []
    for i in range(0, len(xy), 8):
        batch = np.stack([x[y:y + side, x0:x0 + side] for y, x0 in xy[i:i + 8]])
        features = conv(model.decoder_input(torch.from_numpy(batch[:, None])))
        standardized = F.group_norm(features, norm.num_groups, eps=norm.eps)
        parts.append(standardized[:, :, lo:hi, lo:hi].contiguous())
    return Crop(
        torch.cat(parts), torch.from_numpy(other_margin.astype(np.float32)),
        torch.from_numpy(truth.astype(np.float32)), threshold, (h // tile, w // tile), tile,
    )


class AreaHead(nn.Module):
    """Train the last decoder normalization affine terms and mask classifier."""

    def __init__(self, model):
        super().__init__()
        norm = model.decoder[-1][1]
        self.scale = nn.Parameter(norm.weight.detach().clone())
        self.shift = nn.Parameter(norm.bias.detach().clone())
        self.kernel = nn.Parameter(model.mask.weight.detach().clone())
        self.bias = nn.Parameter(model.mask.bias.detach().clone())

    def forward(self, crop):
        x = (crop.features * self.scale[None, :, None, None]
             + self.shift[None, :, None, None]).relu()
        logits = F.conv2d(x, self.kernel, self.bias)
        logits = F.interpolate(logits, scale_factor=2, mode="bilinear", align_corners=False)
        interior = logits[:, 0, 2:-2, 2:-2]
        ny, nx = crop.grid
        return interior.reshape(ny, nx, crop.tile, crop.tile).permute(0, 2, 1, 3).reshape(
            ny * crop.tile, nx * crop.tile
        )


def predictions(head, crop):
    logits = head(crop)
    probability = logits.sigmoid()
    margin = crop.other_margin + SE_NEURAL_WEIGHT * (probability - crop.threshold)
    return logits, probability, margin


def roi_penalty(margin, target):
    """Compute one scalar error over the entire region, in fraction units."""
    soft_fraction = (margin / MASK_TEMPERATURE).sigmoid().mean()
    error = (soft_fraction - target.mean()).abs()
    return error, (error - TOLERANCE).clamp_min(0)


def objective(head, crop, area_weight, excess_weight):
    logits, probability, margin = predictions(head, crop)
    target = crop.truth
    dice = 1 - (2 * (probability * target).sum() + 1) / (
        (probability + target).sum() + 1
    )
    segmentation = F.binary_cross_entropy_with_logits(logits, target) + dice
    area, excess = roi_penalty(margin, target)
    loss = SEGMENTATION_WEIGHT * segmentation + area_weight * area + excess_weight * excess
    return loss, segmentation, area, excess


def fit_head(head, crops, arm, seed):
    optimizer = torch.optim.AdamW(head.parameters(), lr=UPDATE_LR, weight_decay=0)
    rng = np.random.default_rng(seed)
    trace = []
    order = np.concatenate([
        rng.permutation(len(crops)) for _ in range((UPDATE_COUNT + len(crops) - 1) // len(crops))
    ])
    for step, index in enumerate(order[:UPDATE_COUNT], 1):
        loss, segmentation, area, excess = objective(head, crops[index], *ARMS[arm])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(dict(step=step, index=int(index), pixel_loss=float(segmentation.detach()),
                          area_error_pp=100 * float(area.detach()),
                          excess_pp=100 * float(excess.detach())))
    return trace
