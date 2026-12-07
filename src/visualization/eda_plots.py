"""EDA, Preprocessing Comparison, and Dimensionality Reduction (PCA / t-SNE / UMAP) Plots.

All figures are saved at 300 DPI for direct inclusion in the final project report.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.config import CLASS_FULL_NAMES, CLASSES, DEFAULT_SEED, IMG_SIZE
from src.data.image_preprocess import (
    color_constancy_shades_of_gray,
    crop_black_borders,
    get_train_transforms,
    remove_hair_dullrazor,
)

sns.set_theme(style="whitegrid", context="notebook")


def plot_class_distribution_comparison(df: pd.DataFrame, save_path: Path) -> None:
    """Compare 8-class counts BEFORE (HAM10000 only) vs AFTER external data enrichment."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    ham_counts = df[df["data_source"] == "ham10000"]["dx"].value_counts().reindex(CLASSES, fill_value=0)
    total_counts = df["dx"].value_counts().reindex(CLASSES, fill_value=0)

    plot_df = pd.DataFrame(
        {
            "Class": CLASSES * 2,
            "Count": list(ham_counts.values) + list(total_counts.values),
            "Dataset": ["HAM10000 (Before)"] * len(CLASSES)
            + ["Enriched 8-Class (After)"] * len(CLASSES),
        }
    )

    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=plot_df, x="Class", y="Count", hue="Dataset", palette="viridis", ax=ax)
    ax.set_title("Class Distribution: HAM10000 (Before) vs Enriched 8-Class Dataset (After)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Skin Lesion Class")
    ax.set_ylabel("Number of Images")

    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=8)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_split_distribution(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Visualize stratified 70/15/15 class counts across Train / Val / Test splits."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, part in [("Train (70%)", train_df), ("Val (15%)", val_df), ("Test (15%)", test_df)]:
        counts = part["dx"].value_counts().reindex(CLASSES, fill_value=0)
        for cls_name, cnt in counts.items():
            rows.append({"Class": cls_name, "Count": int(cnt), "Split": name})

    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(data=pd.DataFrame(rows), x="Class", y="Count", hue="Split", palette="Set2", ax=ax)
    ax.set_title("Leakage-Free Stratified Group Split Distribution (70% / 15% / 15%)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Skin Lesion Class")
    ax.set_ylabel("Number of Images")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=2, fontsize=7.5)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_clinical_metadata_eda(df: pd.DataFrame, save_dir: Path) -> None:
    """Generate clinical metadata & exogenous feature plots (Age, Body Site Heatmap, UV Risk)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. Age distribution by class (Violin + Boxplot)
    fig, ax = plt.subplots(figsize=(11, 5))
    valid_age = df.dropna(subset=["age"])
    sns.violinplot(
        data=valid_age, x="dx", y="age", order=CLASSES, palette="muted", inner="quartile", ax=ax
    )
    ax.set_title("Patient Age Distribution Across 8 Skin Lesion Classes", fontsize=13, fontweight="bold")
    ax.set_xlabel("Skin Lesion Class")
    ax.set_ylabel("Age (years)")
    plt.tight_layout()
    fig.savefig(save_dir / "eda_age_by_class.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Body Localization x Class Heatmap (normalized % per class)
    loc_ct = pd.crosstab(df["localization"], df["dx"], normalize="columns") * 100.0
    loc_ct = loc_ct.reindex(columns=CLASSES, fill_value=0.0)
    top_locs = df["localization"].value_counts().head(12).index
    loc_ct = loc_ct.loc[loc_ct.index.isin(top_locs)]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    sns.heatmap(loc_ct, annot=True, fmt=".1f", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title("Anatomical Localization Heatmap (% within each Class)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Skin Lesion Class")
    ax.set_ylabel("Body Localization")
    plt.tight_layout()
    fig.savefig(save_dir / "eda_localization_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Exogenous UV Exposure Risk x Class (Stacked Percentage Bar)
    if "uv_exposure_risk" in df.columns:
        uv_order = ["high_uv", "medium_uv", "low_uv", "unknown"]
        uv_ct = pd.crosstab(df["dx"], df["uv_exposure_risk"], normalize="index") * 100.0
        uv_ct = uv_ct.reindex(index=CLASSES, columns=uv_order, fill_value=0.0)

        fig, ax = plt.subplots(figsize=(10, 5))
        uv_ct.plot(
            kind="bar",
            stacked=True,
            color=["#d95f02", "#fc8d62", "#66c2a5", "#bdbdbd"],
            ax=ax,
        )
        ax.set_title("Exogenous Feature: UV Exposure Risk Zone by Lesion Class (%)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Skin Lesion Class")
        ax.set_ylabel("Percentage (%)")
        ax.legend(title="UV Exposure Zone", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.xticks(rotation=0)
        plt.tight_layout()
        fig.savefig(save_dir / "eda_uv_exposure_by_class.png", dpi=300, bbox_inches="tight")
        plt.close(fig)


def plot_sample_grid(
    df: pd.DataFrame,
    save_path: Path,
    samples_per_class: int = 3,
    seed: int = DEFAULT_SEED,
) -> None:
    """Display representative sample images for all 8 classes."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(CLASSES), samples_per_class, figsize=(samples_per_class * 3.0, len(CLASSES) * 2.5))
    for r, cls_name in enumerate(CLASSES):
        sub = df[df["dx"] == cls_name]
        chosen = sub.sample(n=min(samples_per_class, len(sub)), random_state=seed)
        for c in range(samples_per_class):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(chosen):
                row = chosen.iloc[c]
                img = cv2.imread(str(row["image_path"]))
                if img is not None:
                    img = cv2.cvtColor(cv2.resize(img, (224, 224)), cv2.COLOR_BGR2RGB)
                    ax.imshow(img)
                if c == 0:
                    ax.set_title(f"{cls_name.upper()} — {CLASS_FULL_NAMES[cls_name]}", fontsize=9, fontweight="bold", loc="left")

    plt.suptitle("Representative Dermoscopic Samples Across All 8 ISIC Classes", fontsize=14, fontweight="bold", y=1.005)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_preprocessing_comparison(image_paths: List[str], save_path: Path) -> None:
    """Side-by-side comparison: Original | Border Crop | DullRazor Hair Removal | Shades of Gray."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(image_paths)
    cols = ["Original", "1. Border Crop", "2. + DullRazor (Hair)", "3. + Shades of Gray"]
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.1 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, path in enumerate(image_paths):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        s1 = crop_black_borders(rgb)
        s2 = remove_hair_dullrazor(s1)
        s3 = color_constancy_shades_of_gray(s2)

        for j, im in enumerate([rgb, s1, s2, s3]):
            ax = axes[i, j]
            ax.imshow(cv2.resize(im, (224, 224)))
            ax.axis("off")
            if i == 0:
                ax.set_title(cols[j], fontsize=11, fontweight="bold")

    plt.suptitle("Dermatology Image Preprocessing Comparison (Before vs After)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_augmentation_samples(image_path: str, save_path: Path, img_size: int = IMG_SIZE) -> None:
    """Visualize 8 augmented variants of a single training image (Train-only pipeline)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    bgr = cv2.imread(str(image_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Build visual-only transform (without Normalize/ToTensorV2) mirroring get_train_transforms
    vis_aug = get_train_transforms(img_size=img_size)
    vis_transforms = vis_aug.transforms[:-2]  # strip Normalize & ToTensorV2

    import albumentations as A
    vis_pipe = A.Compose(vis_transforms)

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for idx, ax in enumerate(axes.flat):
        aug_img = vis_pipe(image=rgb)["image"]
        ax.imshow(aug_img)
        ax.set_title(f"Augmented #{idx + 1}", fontsize=10)
        ax.axis("off")

    plt.suptitle("Training-Only Data Augmentation Samples (Albumentations)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_dimensionality_reduction(
    X_encoded: np.ndarray,
    df: pd.DataFrame,
    save_dir: Path,
    max_samples: int = 4000,
    seed: int = DEFAULT_SEED,
) -> None:
    """Generate PCA Scree Plot + 2D PCA, t-SNE, and UMAP projections by Class and Data Source."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    n_total = len(df)
    if n_total > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_total, size=max_samples, replace=False)
        X_sub = X_encoded[idx]
        df_sub = df.iloc[idx].reset_index(drop=True)
    else:
        X_sub = X_encoded
        df_sub = df.reset_index(drop=True)

    # 1. PCA Explained Variance (Scree Plot) + 2D PCA
    n_comp = min(20, X_sub.shape[1])
    pca_full = PCA(n_components=n_comp, random_state=seed)
    X_pca = pca_full.fit_transform(X_sub)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(range(1, n_comp + 1), cum_var, marker="o", color="#1f77b4")
    axes[0].axhline(90, color="red", linestyle="--", linewidth=1, label="90% Variance")
    axes[0].set_title("PCA Cumulative Explained Variance (Scree Plot)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Variance (%)")
    axes[0].legend()

    sns.scatterplot(
        x=X_pca[:, 0], y=X_pca[:, 1], hue=df_sub["dx"], hue_order=CLASSES,
        palette="tab10", s=14, alpha=0.65, ax=axes[1]
    )
    axes[1].set_title("PCA 2D Projection by Skin Lesion Class", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(f"PC1 ({pca_full.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca_full.explained_variance_ratio_[1]*100:.1f}%)")
    axes[1].legend(title="Class", bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=1.4)
    plt.tight_layout()
    fig.savefig(save_dir / "dimred_pca_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. t-SNE 2D (colored by Class & by Data Source to inspect Domain Shift)
    tsne = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_pca[:, : min(15, X_pca.shape[1])])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(
        x=X_tsne[:, 0], y=X_tsne[:, 1], hue=df_sub["dx"], hue_order=CLASSES,
        palette="tab10", s=14, alpha=0.65, ax=axes[0]
    )
    axes[0].set_title("t-SNE 2D Feature Space — Colored by Lesion Class", fontsize=12, fontweight="bold")
    axes[0].legend(title="Class", loc="best", fontsize=8, markerscale=1.3)

    sns.scatterplot(
        x=X_tsne[:, 0], y=X_tsne[:, 1], hue=df_sub["data_source"],
        palette="Set1", s=14, alpha=0.6, ax=axes[1]
    )
    axes[1].set_title("t-SNE 2D Feature Space — Domain Shift Check by Source", fontsize=12, fontweight="bold")
    axes[1].legend(title="Source", loc="best", fontsize=8, markerscale=1.3)
    plt.tight_layout()
    fig.savefig(save_dir / "dimred_tsne_2d.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. UMAP 2D (optional if umap-learn is installed)
    try:
        import umap

        reducer = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.1, random_state=seed)
        X_umap = reducer.fit_transform(X_sub)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        sns.scatterplot(
            x=X_umap[:, 0], y=X_umap[:, 1], hue=df_sub["dx"], hue_order=CLASSES,
            palette="tab10", s=14, alpha=0.65, ax=axes[0]
        )
        axes[0].set_title("UMAP 2D Feature Space — Colored by Lesion Class", fontsize=12, fontweight="bold")
        axes[0].legend(title="Class", loc="best", fontsize=8, markerscale=1.3)

        sns.scatterplot(
            x=X_umap[:, 0], y=X_umap[:, 1], hue=df_sub["data_source"],
            palette="Set1", s=14, alpha=0.6, ax=axes[1]
        )
        axes[1].set_title("UMAP 2D Feature Space — Domain Shift Check by Source", fontsize=12, fontweight="bold")
        axes[1].legend(title="Source", loc="best", fontsize=8, markerscale=1.3)
        plt.tight_layout()
        fig.savefig(save_dir / "dimred_umap_2d.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        print("[INFO] umap-learn not installed; skipped UMAP 2D plot.")

