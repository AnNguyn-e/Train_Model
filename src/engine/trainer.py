"""Unified Training Engine for Fair Comparison Across All Models.

Guarantees identical training protocol across Baseline, MHCT, and Proposed Custom models:
- Deterministic seeding (`seed_everything`)
- Two-phase Transfer Learning (Warmup head/attention -> Full fine-tuning with Differential LR)
- Mixed Precision (AMP FP16) for fast Kaggle GPU execution
- Comprehensive medical metrics per epoch (Acc, Macro P/R/F1, Macro AUC, High-Risk Recalls)
- Best checkpoint saved strictly by Validation Macro F1-score
"""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_TO_IDX, CLASSES, DEFAULT_SEED, HIGH_RISK_CLASSES
from src.models.architectures import count_parameters


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Fix all random seeds for reproducible and fair model comparison."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass
class TrainConfig:
    exp_name: str
    model_name: str
    loss_name: str = "focal"
    epochs: int = 35
    warmup_epochs: int = 0
    lr_head: float = 1e-3
    lr_backbone: float = 1e-3
    lr_warmup: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 10
    seed: int = DEFAULT_SEED
    use_amp: bool = True


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, float]:
    """Compute core medical classification metrics including high-risk class Recalls."""
    y_pred = np.argmax(y_prob, axis=1)
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    # Macro One-vs-Rest ROC-AUC
    try:
        metrics["macro_auc"] = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["macro_auc"] = float("nan")

    # Per-class Recall for high-risk malignant/pre-malignant classes
    per_class_recall = recall_score(
        y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0
    )
    for cls_name in HIGH_RISK_CLASSES:
        metrics[f"recall_{cls_name}"] = float(per_class_recall[CLASS_TO_IDX[cls_name]])

    return metrics


class Trainer:
    """Shared training loop used identically by Baseline, MHCT, and Custom Proposed models."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        config: TrainConfig,
        output_dir: Path,
        device: str | None = None,
    ) -> None:
        self.model = model
        self.criterion = criterion
        self.config = config
        self.output_dir = Path(output_dir) / config.exp_name
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)
        self.criterion.to(self.device)
        self.amp_enabled = config.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

    def _set_backbone_trainable(self, trainable: bool) -> None:
        backbone_params, _ = self.model.get_param_groups()
        for p in backbone_params:
            p.requires_grad = trainable

    def _build_optimizer(self, phase: str) -> torch.optim.Optimizer:
        backbone_params, head_params = self.model.get_param_groups()
        if phase == "warmup":
            return torch.optim.AdamW(
                head_params, lr=self.config.lr_warmup, weight_decay=self.config.weight_decay
            )
        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": self.config.lr_backbone},
                {"params": head_params, "lr": self.config.lr_head},
            ],
            weight_decay=self.config.weight_decay,
        )

    def _run_train_epoch(
        self, loader: DataLoader, optimizer: torch.optim.Optimizer
    ) -> float:
        self.model.train()
        total_loss = 0.0
        n_samples = 0

        for images, targets in tqdm(loader, desc="Train", leave=False):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, targets)

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=2.0)
            self.scaler.step(optimizer)
            self.scaler.update()

            bs = images.size(0)
            total_loss += loss.item() * bs
            n_samples += bs

        return total_loss / max(n_samples, 1)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray]:
        """Evaluate model on Validation or Test loader and return loss, metrics, y_true, y_prob."""
        self.model.eval()
        total_loss = 0.0
        n_samples = 0
        all_targets: List[np.ndarray] = []
        all_probs: List[np.ndarray] = []

        for images, targets in tqdm(loader, desc="Eval ", leave=False):
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            with torch.amp.autocast(self.device.type, enabled=self.amp_enabled):
                logits = self.model(images)
                loss = self.criterion(logits, targets)
                probs = torch.softmax(logits, dim=1)

            bs = images.size(0)
            total_loss += loss.item() * bs
            n_samples += bs
            all_targets.append(targets.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs, axis=0)
        metrics = compute_classification_metrics(y_true, y_prob)
        return total_loss / max(n_samples, 1), metrics, y_true, y_prob

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, float]:
        """Execute 2-phase Transfer Learning and save best model by Val Macro F1."""
        seed_everything(self.config.seed)
        history: List[Dict[str, float]] = []
        best_f1 = -1.0
        best_epoch = 0
        no_improve = 0
        start_time = time.time()

        param_stats = count_parameters(self.model)
        print("=" * 74)
        print(
            f"EXPERIMENT: {self.config.exp_name} | Model: {self.config.model_name} | "
            f"Loss: {self.config.loss_name} | Params: {param_stats['total_params']:,}"
        )
        print("=" * 74)

        # Phase 1: Warmup (freeze backbone)
        if self.config.warmup_epochs > 0:
            self._set_backbone_trainable(False)
            optimizer = self._build_optimizer("warmup")
            scheduler = None
        else:
            self._set_backbone_trainable(True)
            optimizer = self._build_optimizer("finetune")
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.config.epochs, eta_min=1e-6
            )

        for epoch in range(1, self.config.epochs + 1):
            # Transition from Warmup -> Full Fine-Tuning
            if self.config.warmup_epochs > 0 and epoch == self.config.warmup_epochs + 1:
                print(f"\n>>> [Epoch {epoch}] Switching to Phase 2: Full Fine-Tuning (Unfreezing Backbone)")
                self._set_backbone_trainable(True)
                optimizer = self._build_optimizer("finetune")
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, self.config.epochs - self.config.warmup_epochs),
                    eta_min=1e-6,
                )

            train_loss = self._run_train_epoch(train_loader, optimizer)
            val_loss, val_metrics, _, _ = self.evaluate(val_loader)
            if scheduler is not None:
                scheduler.step()

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            history.append(row)

            print(
                f"Epoch {epoch:02d}/{self.config.epochs:02d} | "
                f"TrLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
                f"Acc: {val_metrics['accuracy']:.4f} | MacroF1: {val_metrics['macro_f1']:.4f} | "
                f"AUC: {val_metrics['macro_auc']:.4f} | Rec(mel): {val_metrics['recall_mel']:.4f}"
            )

            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_name": self.config.model_name,
                        "model_state_dict": self.model.state_dict(),
                        "val_metrics": val_metrics,
                        "config": asdict(self.config),
                    },
                    self.output_dir / "best_model.pt",
                )
            else:
                no_improve += 1
                if no_improve >= self.config.early_stopping_patience:
                    print(f"[EarlyStopping] No Val Macro F1 improvement for {no_improve} epochs.")
                    break

        elapsed_min = (time.time() - start_time) / 60.0
        pd.DataFrame(history).to_csv(self.output_dir / "history.csv", index=False)

        summary = {
            **asdict(self.config),
            **param_stats,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "train_time_min": round(elapsed_min, 2),
        }
        (self.output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"\n[FINISHED] {self.config.exp_name} | Best Val Macro F1: {best_f1:.4f} "
            f"(Epoch {best_epoch}) | Time: {elapsed_min:.1f} min\n"
        )
        return summary

