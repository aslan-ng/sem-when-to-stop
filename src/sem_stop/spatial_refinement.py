"""Learn spatial corrections to a locked, paired-detector SEM estimator."""

from dataclasses import dataclass
from math import log

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from reliable_sem.core import normalize
from sem_stop.area_calibration import blend

RESOLUTION = 256
TEMPERATURE = 0.075
CHECKPOINT_EPOCHS = (4, 8, 12)
ARMS = {
    "early_pixel": (False, "pixel"),
    "cross_pixel": (True, "pixel"),
    "cross_area": (True, "area"),
    "cross_tail": (True, "tail"),
    "cross_group_tail": (True, "group_tail"),
}
PREPROCESSING = ("none", "affine", "spectral")


@dataclass
class Inputs:
    features: torch.Tensor
    locked: torch.Tensor
    detector_difference: torch.Tensor


def prepare_inputs(margins: np.ndarray, bse: np.ndarray, se: np.ndarray) -> Inputs:
    """Use each view's normalized intensity, local variation, and both base scores."""
    images = torch.from_numpy(np.stack([normalize(bse), normalize(se)]).astype(np.float32))
    scores = torch.from_numpy(margins)
    factor = margins.shape[-1] // RESOLUTION
    if margins.shape != (4, RESOLUTION * factor, RESOLUTION * factor) or factor < 1:
        raise ValueError(f"Expected four aligned square score maps, got {margins.shape}")
    mean = F.avg_pool2d(images, factor)
    std = (F.avg_pool2d(images.square(), factor) - mean.square()).clamp_min(0).sqrt()
    pooled_scores = F.avg_pool2d(scores, factor)
    bse_features = torch.cat((2 * mean[0:1] - 1, 4 * std[0:1], 2 * pooled_scores[:2]))
    se_features = torch.cat((2 * mean[1:2] - 1, 4 * std[1:2], 2 * pooled_scores[2:]))
    difference = scores[2:].mean(dim=0) - scores[:2].mean(dim=0)
    return Inputs(torch.cat((bse_features, se_features)), torch.from_numpy(blend(margins, "dual")), difference)


def conv(in_channels, out_channels, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation),
        nn.GroupNorm(4, out_channels), nn.SiLU(),
    )


class SpatialRefiner(nn.Module):
    def __init__(self, cross_modal: bool):
        super().__init__()
        self.cross_modal = cross_modal
        if cross_modal:
            self.bse_stem = conv(4, 8)
            self.se_stem = conv(4, 8)
            self.channel_gate = nn.Sequential(nn.Conv2d(16, 8, 1), nn.SiLU(), nn.Conv2d(8, 16, 1))
            self.spatial_gate = nn.Conv2d(16, 2, 1)
        else:
            self.stem = conv(8, 16)
        self.local = conv(16, 8)
        self.dilated = conv(16, 8, dilation=3)
        self.coarse = conv(16, 8)
        self.output = nn.Conv2d(24, 2, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, locked, detector_difference):
        if self.cross_modal:
            left = self.bse_stem(features[:, :4])
            right = self.se_stem(features[:, 4:])
            pair = torch.cat((left, right), dim=1)
            channel = self.channel_gate(pair.mean(dim=(2, 3), keepdim=True)).tanh()
            spatial = self.spatial_gate(pair).tanh()
            # Rectify each stream with a bounded contribution from the other.
            stem = torch.cat((left + 0.5 * channel[:, :8] * spatial[:, :1] * right,
                              right + 0.5 * channel[:, 8:] * spatial[:, 1:] * left), dim=1)
        else:
            stem = self.stem(features)
        coarse = self.coarse(F.avg_pool2d(stem, 8))
        coarse = F.interpolate(coarse, size=stem.shape[-2:], mode="bilinear", align_corners=False)
        correction = self.output(torch.cat((self.local(stem), self.dilated(stem), coarse), dim=1))
        correction = F.interpolate(correction, size=locked.shape[-2:], mode="bilinear", align_corners=False)
        delta_se_share = 0.25 * correction[:, 0].tanh()
        residual = 0.18 * correction[:, 1].tanh()
        return locked + delta_se_share * detector_difference + residual, delta_se_share


def phase_loss(margin, truth, mode):
    """Separate the pixel term from a whole-crop region measurement."""
    logits = margin / TEMPERATURE
    probability = logits.sigmoid()
    pixel = F.binary_cross_entropy_with_logits(logits, truth, reduction="none").mean(dim=(1, 2))
    dimensions = (1, 2)
    error = (probability.mean(dim=dimensions) - truth.mean(dim=dimensions)).abs()
    excess = (error - 0.05).clamp_min(0)
    if mode == "area":
        pixel = pixel + 4 * error
    elif mode in ("tail", "group_tail"):
        pixel = pixel + error + 4 * excess
    if mode == "group_tail":
        return 0.25 * (torch.logsumexp(pixel / 0.25, dim=0) - log(len(pixel))), error
    return pixel.mean(), error


def spectral_appearance(images, donor):
    """Mix low-frequency amplitudes from a paired training donor, retaining phase."""
    source = torch.fft.fftshift(torch.fft.fft2(images), dim=(-2, -1))
    target = torch.fft.fftshift(torch.fft.fft2(donor), dim=(-2, -1))
    h, w = images.shape[-2:]
    rh, rw = int(0.02 * h), int(0.02 * w)
    region = (..., slice(h // 2 - rh, h // 2 + rh + 1), slice(w // 2 - rw, w // 2 + rw + 1))
    bands = source[region]
    amplitude = 0.5 * (bands.abs() + target[region].abs())
    source[region] = torch.polar(amplitude, torch.angle(bands))
    return torch.fft.ifft2(torch.fft.ifftshift(source, dim=(-2, -1))).real.clamp(-1, 1)


def train_refiner(examples, specimens, architecture, objective, seed, preprocessing="affine"):
    """Use one full ROI per training specimen per step, with paired augmentation."""
    if preprocessing not in PREPROCESSING:
        raise ValueError(f"Unknown preprocessing arm: {preprocessing}")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SpatialRefiner(architecture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    groups = [np.flatnonzero(np.asarray(specimens) == g) for g in sorted(set(specimens))]
    if len(groups) != 2 or any(len(group) != 4 for group in groups):
        raise ValueError("Training requires two groups of four cross-fitted regions")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=4 * CHECKPOINT_EPOCHS[-1], eta_min=0.0002)
    snapshots, trace = {}, []

    def transform(array, turns, flip):
        rotated = torch.rot90(array, turns, dims=(-2, -1))
        return rotated.flip((-1,)) if flip else rotated

    for epoch in range(1, CHECKPOINT_EPOCHS[-1] + 1):
        epoch_metrics = []
        for pair in zip(*(rng.permutation(group) for group in groups), strict=True):
            batch = []
            for idx, donor_idx in (pair, pair[::-1]):
                inputs, truth = examples[idx]
                turns, flip = rng.integers(4), rng.integers(2)
                features = transform(inputs.features, turns, flip).clone()
                # Consume the same four draws as the affine control in every arm.
                jitter = [(rng.uniform(0.9, 1.1), rng.uniform(-0.08, 0.08)) for _ in range(2)]
                if preprocessing == "affine":
                    for channel, (gain, offset) in zip((0, 4), jitter, strict=True):
                        features[channel] = (features[channel] * gain + offset).clamp(-1, 1)
                elif preprocessing == "spectral":
                    donor = examples[donor_idx][0].features[[0, 4]]
                    features[[0, 4]] = spectral_appearance(features[[0, 4]], donor)
                batch.append((features, *(transform(t, turns, flip) for t in
                                          (inputs.locked, inputs.detector_difference, truth))))
            features, locked, difference, truth = [torch.stack(items) for items in zip(*batch, strict=True)]
            optimizer.zero_grad(set_to_none=True)
            margin, _ = model(features, locked, difference)
            loss, errors = phase_loss(margin, truth, objective)
            loss = loss + 0.25 * (margin - locked).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            epoch_metrics.append([float(loss.detach()), float(errors.mean().detach()) * 100])
        loss, area = np.mean(epoch_metrics, axis=0)
        trace.append(dict(epoch=epoch, loss=float(loss), train_soft_mae_pp=float(area)))
        if epoch in CHECKPOINT_EPOCHS:
            snapshots[epoch] = {key: value.detach().clone() for key, value in model.state_dict().items()}
    return snapshots, trace
