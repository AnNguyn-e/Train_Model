"""Leakage-free Group-Aware Stratified Splitter (Train / Val / Test).

Splits data by `lesion_id` (patient/lesion group) BEFORE any data augmentation
or feature scaling, ensuring zero group overlap between Train, Val, and Test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CLASSES, DEFAULT_SEED, SPLIT_RATIOS


def verify_no_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "lesion_id",
    id_col: str = "image_id",
) -> None:
    """Assert zero overlap of both lesion/patient groups and image IDs across splits."""
    for name_a, df_a, name_b, df_b in [
        ("train", train_df, "val", val_df),
        ("train", train_df, "test", test_df),
        ("val", val_df, "test", test_df),
    ]:
        g_overlap = set(df_a[group_col].astype(str)) & set(df_b[group_col].astype(str))
        id_overlap = set(df_a[id_col].astype(str)) & set(df_b[id_col].astype(str))
        assert len(g_overlap) == 0, (
            f"DATA LEAKAGE DETECTED: {len(g_overlap)} shared '{group_col}' between {name_a} and {name_b}!"
        )
        assert len(id_overlap) == 0, (
            f"DATA LEAKAGE DETECTED: {len(id_overlap)} shared '{id_col}' between {name_a} and {name_b}!"
        )


def split_train_val_test(
    df: pd.DataFrame,
    output_dir: Path | None = None,
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    group_col: str = "lesion_id",
    label_col: str = "dx",
    seed: int = DEFAULT_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform stratified group-aware split (default 70% / 15% / 15%) by `lesion_id`.

    Uses 20-fold StratifiedGroupKFold so folds map cleanly to 14 (70%) / 3 (15%) / 3 (15%)
    while preserving class proportions and keeping every lesion strictly in one split.
    """
    train_r, val_r, test_r = ratios
    assert abs((train_r + val_r + test_r) - 1.0) < 1e-6, "Split ratios must sum to 1.0"

    work_df = df.copy().reset_index(drop=True)
    # Fill any missing lesion_id with unique fallback based on image_id
    work_df[group_col] = work_df[group_col].fillna("UNIQUE_" + work_df["image_id"].astype(str))

    n_splits = 20
    n_test_folds = max(1, int(round(test_r * n_splits)))
    n_val_folds = max(1, int(round(val_r * n_splits)))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_ids = np.full(len(work_df), -1, dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(work_df, work_df[label_col], groups=work_df[group_col])
    ):
        fold_ids[val_idx] = fold_idx

    work_df["split"] = "train"
    work_df.loc[fold_ids < n_test_folds, "split"] = "test"
    work_df.loc[
        (fold_ids >= n_test_folds) & (fold_ids < n_test_folds + n_val_folds), "split"
    ] = "val"

    train_df = work_df[work_df["split"] == "train"].reset_index(drop=True)
    val_df = work_df[work_df["split"] == "val"].reset_index(drop=True)
    test_df = work_df[work_df["split"] == "test"].reset_index(drop=True)

    # Strict anti-leakage verification
    verify_no_leakage(train_df, val_df, test_df, group_col=group_col)

    print("=" * 68)
    print(f"LEAKAGE-FREE SPLIT COMPLETED (seed={seed}, grouped by '{group_col}')")
    print(
        f"  Train: {len(train_df):>6} ({len(train_df)/len(work_df)*100:5.2f}%) | "
        f"Val: {len(val_df):>5} ({len(val_df)/len(work_df)*100:5.2f}%) | "
        f"Test: {len(test_df):>5} ({len(test_df)/len(work_df)*100:5.2f}%)"
    )
    print("  Verified: 0 overlapping lesion_ids and 0 overlapping image_ids.")
    print("=" * 68)

    # Print per-class split distribution table
    dist = pd.DataFrame(
        {
            "train": train_df[label_col].value_counts(),
            "val": val_df[label_col].value_counts(),
            "test": test_df[label_col].value_counts(),
        }
    ).reindex(CLASSES, fill_value=0)
    dist["total"] = dist.sum(axis=1)
    print(dist.to_string())

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(output_dir / "train.csv", index=False)
        val_df.to_csv(output_dir / "val.csv", index=False)
        test_df.to_csv(output_dir / "test.csv", index=False)
        dist.to_csv(output_dir / "split_distribution.csv")
        print(f"\n[SAVED] train.csv, val.csv, test.csv -> {output_dir}")

    return train_df, val_df, test_df

