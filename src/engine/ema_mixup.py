"""Exponential Moving Average (EMA) and Batch-Level MixUp / CutMix with Mix Taper.

Inspired by best-practice training-from-scratch recipes for fine-grained visual classification:
- ModelEMA: maintains smoothed shadow weights (decay=0.999) for lower-variance validation/test.
- MixUp (alpha=0.2) + CutMix (alpha=1.0) with linear Mix Taper to zero in final epochs.
- Compatible with both Cross-Entropy and Class-Weighted Focal Loss via convex loss combination.
"""

from __future__ import annotations

import copy
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


class ModelEMA:
    """Maintains an Exponential Moving Average copy of model parameters and buffers."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(self.decay).add_(model_v, alpha=1.0 - self.decay)
            else:
                ema_v.copy_(model_v)


def _rand_bbox(size: Tuple[int, ...], lam: float) -> Tuple[int, int, int, int]:
    _, _, h, w = size
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    cx = np.random.randint(w)
    cy = np.random.randint(h)

    bbx1 = int(np.clip(cx - cut_w // 2, 0, w))
    bby1 = int(np.clip(cy - cut_h // 2, 0, h))
    bbx2 = int(np.clip(cx + cut_w // 2, 0, w))
    bby2 = int(np.clip(cy + cut_h // 2, 0, h))
    return bbx1, bby1, bbx2, bby2


def apply_mixup_cutmix(
    images: torch.Tensor,
    targets: torch.Tensor,
    mixup_alpha: float = 0.2,
    cutmix_alpha: float = 1.0,
    cutmix_share: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply either MixUp or CutMix to a batch and return (mixed_x, y_a, y_b, lam)."""
    batch_size = images.size(0)
    perm = torch.randperm(batch_size, device=images.device)
    y_a = targets
    y_b = targets[perm]

    if np.random.rand() < cutmix_share and cutmix_alpha > 0.0:
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        bbx1, bby1, bbx2, bby2 = _rand_bbox(images.size(), lam)
        mixed = images.clone()
        mixed[:, :, bby1:bby2, bbx1:bbx2] = images[perm, :, bby1:bby2, bbx1:bbx2]
        # Adjust lambda strictly to remaining area ratio
        area = images.size(2) * images.size(3)
        lam = 1.0 - ((bbx2 - bbx1) * (bby2 - bby1) / max(area, 1))
    else:
        lam = float(np.random.beta(mixup_alpha, mixup_alpha)) if mixup_alpha > 0.0 else 1.0
        mixed = lam * images + (1.0 - lam) * images[perm]

    return mixed, y_a, y_b, lam


def get_tapered_mix_prob(
    epoch: int,
    total_epochs: int,
    base_prob: float = 0.4,
    taper_start_ratio: float = 0.70,
    taper_end_ratio: float = 0.88,
) -> float:
    """Linearly taper MixUp/CutMix probability to 0 in late epochs for sharp fine-tuning."""
    if base_prob <= 0.0:
        return 0.0
    start_ep = int(total_epochs * taper_start_ratio)
    end_ep = int(total_epochs * taper_end_ratio)
    if epoch <= start_ep:
        return base_prob
    if epoch >= end_ep:
        return 0.0
    progress = (epoch - start_ep) / max(end_ep - start_ep, 1)
    return base_prob * (1.0 - progress)

