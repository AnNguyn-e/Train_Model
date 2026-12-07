"""Comprehensive Medical Evaluation Metrics & Publication-Quality Plots (300 DPI).

Generates:
- Multi-model Learning Curves (Loss & Val Macro F1)
- Dual Confusion Matrix (Raw counts + Row-normalized Recall %)
- 8-Class One-vs-Rest ROC-AUC Curves + Macro ROC
- Per-class Clinical Classification Report (Precision, Recall/Sensitivity, Specificity, F1, AUC)
- Error Analysis Grid (Top confident misclassifications, prioritizing High-Risk False Negatives)
- Post-training Feature Space Visualization (UMAP / t-SNE)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.manifold import TSNE
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CLASS_FULL_NAMES, CLASSES, DEFAULT_SEED, HIGH_RISK_CLASSES

sns.set_theme(style="whitegrid", context="notebook")


def plot_learning_curves(history_files: Dict[str, Path], save_path: Path) -> None:
    """Compare Validation Loss and Validation Macro F1 curves across multiple models."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, csv_path in history_files.items():
        if not Path(csv_path).exists():
            continue
        hist = pd.read_csv(csv_path)
        axes[0].plot(hist["epoch"], hist["val_loss"], marker="o", markersize=3, label=label)
        axes[1].plot(hist["epoch"], hist["val_macro_f1"], marker="o", markersize=3, label=label)

    axes[0].set_title("Validation Loss Comparison Across Models", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Loss")
    axes[0].legend()

    axes[1].set_title("Validation Macro F1-Score Comparison", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    """Plot side-by-side raw counts and row-normalized (%) confusion matrices."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[0]
    )
    axes[0].set_title(f"{title} — Counts", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Predicted Label")
    axes[0].set_ylabel("True Label")

    sns.heatmap(
        cm_norm, annot=True, fmt=".1f", cmap="YlGnBu", xticklabels=CLASSES, yticklabels=CLASSES, ax=axes[1]
    )
    axes[1].set_title(f"{title} — Normalized Recall (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    """Plot One-vs-Rest ROC curves for all 8 classes plus Macro-Average ROC."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n_classes = len(CLASSES)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8.5, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, n_classes))

    fpr_dict, tpr_dict = {}, {}
    for i, cls_name in enumerate(CLASSES):
        if y_bin[:, i].sum() == 0:
            continue
        fpr_dict[i], tpr_dict[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr_dict[i], tpr_dict[i])
        lw = 2.4 if cls_name in HIGH_RISK_CLASSES else 1.5
        ax.plot(
            fpr_dict[i], tpr_dict[i], color=colors[i], lw=lw,
            label=f"{cls_name.upper()} (AUC = {roc_auc:.3f})",
        )

    # Macro-average ROC
    all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in fpr_dict]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in fpr_dict:
        mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
    mean_tpr /= max(len(fpr_dict), 1)
    macro_auc = auc(all_fpr, mean_tpr)

    ax.plot(
        all_fpr, mean_tpr, color="black", linestyle="--", lw=2.5,
        label=f"Macro-Average (AUC = {macro_auc:.3f})",
    )
    ax.plot([0, 1], [0, 1], color="gray", linestyle=":", lw=1.2)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)")
    ax.set_title(f"Multi-Class ROC Curves (One-vs-Rest) — {title}", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def export_classification_report(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_csv: Path,
) -> pd.DataFrame:
    """Export per-class Precision, Recall (Sensitivity), Specificity, F1, AUC, and Support."""
    save_csv = Path(save_csv)
    save_csv.parent.mkdir(parents=True, exist_ok=True)

    y_pred = np.argmax(y_prob, axis=1)
    n_classes = len(CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))

    prec = precision_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)
    rec = recall_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=list(range(n_classes)), average=None, zero_division=0)

    rows = []
    for i, cls_name in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        specificity = tn / max(tn + fp, 1)
        try:
            cls_auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
        except ValueError:
            cls_auc = float("nan")

        rows.append(
            {
                "Class": cls_name,
                "Full_Name": CLASS_FULL_NAMES[cls_name],
                "High_Risk": cls_name in HIGH_RISK_CLASSES,
                "Support": int(cm[i, :].sum()),
                "Precision": round(float(prec[i]), 4),
                "Recall_Sensitivity": round(float(rec[i]), 4),
                "Specificity": round(float(specificity), 4),
                "F1_Score": round(float(f1[i]), 4),
                "AUC_OvR": round(float(cls_auc), 4) if not np.isnan(cls_auc) else np.nan,
            }
        )

    report_df = pd.DataFrame(rows)
    report_df.to_csv(save_csv, index=False)
    return report_df


def plot_error_analysis(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: Path,
    top_k: int = 8,
) -> pd.DataFrame:
    """Visualize top confident misclassifications, prioritizing high-risk malignant misses."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    y_pred = np.argmax(y_prob, axis=1)
    conf = np.max(y_prob, axis=1)

    err_df = test_df.copy().reset_index(drop=True)
    err_df["true_cls"] = [CLASSES[i] for i in y_true]
    err_df["pred_cls"] = [CLASSES[i] for i in y_pred]
    err_df["confidence"] = conf
    err_df["is_error"] = y_true != y_pred
    err_df["is_high_risk_true"] = err_df["true_cls"].isin(HIGH_RISK_CLASSES)

    mistakes = err_df[err_df["is_error"]].sort_values(
        by=["is_high_risk_true", "confidence"], ascending=[False, False]
    )
    top_mistakes = mistakes.head(top_k).reset_index(drop=True)

    if top_mistakes.empty:
        print("[INFO] No misclassifications found for Error Analysis.")
        return top_mistakes

    ncols = 4
    nrows = int(np.ceil(len(top_mistakes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 3.6))
    axes = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes):
        ax.axis("off")
        if idx < len(top_mistakes):
            row = top_mistakes.iloc[idx]
            bgr = cv2.imread(str(row["image_path"]))
            if bgr is not None:
                rgb = cv2.cvtColor(cv2.resize(bgr, (224, 224)), cv2.COLOR_BGR2RGB)
                ax.imshow(rgb)
            ax.set_title(
                f"True: {row['true_cls'].upper()} | Pred: {row['pred_cls'].upper()}\n"
                f"Conf: {row['confidence']*100:.1f}% ({row['image_id']})",
                fontsize=9.5,
                color="darkred" if row["is_high_risk_true"] else "black",
                fontweight="bold" if row["is_high_risk_true"] else "normal",
            )

    plt.suptitle(
        "Error Analysis: Top Confident Misclassifications (High-Risk Classes Highlighted)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return top_mistakes


@torch.no_grad()
def plot_post_training_feature_space(
    model: nn.Module,
    loader: DataLoader,
    df: pd.DataFrame,
    device: torch.device,
    title: str,
    save_path: Path,
    max_samples: int = 3000,
    seed: int = DEFAULT_SEED,
) -> None:
    """Extract penultimate logits/features after training and visualize 2D UMAP (or t-SNE)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    feats_list: List[np.ndarray] = []

    # Hook before final classification output to capture learned representation
    captured: List[torch.Tensor] = []
    target_layer = model.get_gradcam_target_layer()
    handle = target_layer.register_forward_hook(
        lambda _m, _inp, out: captured.append(out.mean(dim=(2, 3)).detach().cpu())
    )

    try:
        for images, _ in tqdm(loader, desc="Extracting learned features", leave=False):
            captured.clear()
            _ = model(images.to(device, non_blocking=True))
            if captured:
                feats_list.append(captured[0].numpy())
    finally:
        handle.remove()

    if not feats_list:
        return

    X_feat = np.concatenate(feats_list, axis=0)
    n_total = min(len(X_feat), len(df))
    X_feat = X_feat[:n_total]
    df_sub = df.iloc[:n_total].reset_index(drop=True)

    if n_total > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_samples, replace=False)
        X_feat = X_feat[idx]
        df_sub = df_sub.iloc[idx].reset_index(drop=True)

    try:
        import umap
        proj = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.1, random_state=seed).fit_transform(X_feat)
        method_name = "UMAP 2D"
    except ImportError:
        proj = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto").fit_transform(X_feat)
        method_name = "t-SNE 2D"

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.scatterplot(
        x=proj[:, 0], y=proj[:, 1], hue=df_sub["dx"], hue_order=CLASSES,
        palette="tab10", s=16, alpha=0.7, ax=ax,
    )
    ax.set_title(f"{method_name} Learned Feature Space (Post-Training) — {title}", fontsize=12, fontweight="bold")
    ax.legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=1.4)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

