"""Class-Weighted Cross-Entropy and Multi-Class Focal Loss.

Addresses severe class imbalance in ISIC/HAM10000 (where benign `nv` dominates
and malignant/rare classes like `mel`, `scc`, `df`, `vasc` are underrepresented).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CLASSES


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = len(CLASSES),
    method: str = "effective_num",
    beta: float = 0.999,
) -> torch.Tensor:
    """Compute normalized class weights from training labels ONLY.

    Parameters
    ----------
    method : str
        - "effective_num": Class-Balanced weight (Cui et al., CVPR 2019), smooth and stable.
        - "inverse_freq" : Standard N / (K * n_c) inverse frequency weight.
    """
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)

    if method == "effective_num":
        effective_num = 1.0 - np.power(beta, counts)
        weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    elif method == "inverse_freq":
        weights = counts.sum() / (num_classes * counts)
    else:
        raise ValueError(f"Unknown weighting method: {method}")

    # Normalize so mean weight = 1.0 (keeps gradient scale comparable to standard CE)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss with optional class weights (alpha) and label smoothing."""

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        label_smoothing: float = 0.05,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Per-sample cross-entropy (with optional label smoothing)
        ce_loss = F.cross_entropy(
            logits,
            targets,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        # True-class probability p_t for modulating factor (1 - p_t)^gamma
        probs = F.softmax(logits, dim=1)
        p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-7, max=1.0)
        focal_factor = torch.pow(1.0 - p_t, self.gamma)

        loss = focal_factor * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    loss_name: str = "focal",
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.05,
) -> nn.Module:
    """Factory function to create standard CE, weighted CE, or Focal Loss."""
    if loss_name == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    if loss_name == "focal":
        return MultiClassFocalLoss(
            alpha=class_weights, gamma=gamma, label_smoothing=label_smoothing
        )
    raise ValueError(f"Unknown loss_name '{loss_name}'. Choose from: ce, weighted_ce, focal.")

