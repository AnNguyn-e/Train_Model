"""Multi-source Dataset Merger & Deduplicator (HAM10000 + ISIC API v2 + ISIC 2019).

Standardizes metadata schemas across all sources, removes duplicate image_ids,
checks image integrity, optionally removes perceptual-hash (pHash) duplicates
to prevent subtle data leakage, and produces a clean `master_metadata.csv`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

import imagehash
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import CLASSES, ISIC2019_TO_DX, LOCALIZATION_NORMALIZE_MAP


STANDARD_COLUMNS: List[str] = [
    "image_id",
    "lesion_id",
    "dx",
    "age",
    "sex",
    "localization",
    "data_source",
    "license",
    "image_path",
]


def _clean_localization(series: pd.Series) -> pd.Series:
    def _map_val(val: object) -> str:
        if pd.isna(val):
            return "unknown"
        s = str(val).strip().lower()
        return LOCALIZATION_NORMALIZE_MAP.get(s, s if s else "unknown")

    return series.apply(_map_val)


def _clean_sex(series: pd.Series) -> pd.Series:
    def _map_val(val: object) -> str:
        if pd.isna(val):
            return "unknown"
        s = str(val).strip().lower()
        return s if s in ("male", "female") else "unknown"

    return series.apply(_map_val)


def load_ham10000(ham_dir: Path) -> pd.DataFrame:
    """Load HAM10000 metadata and resolve image file paths across part_1 / part_2."""
    ham_dir = Path(ham_dir)
    meta_path = ham_dir / "HAM10000_metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(f"HAM10000 metadata not found at: {meta_path}")

    df = pd.read_csv(meta_path)

    # Index all .jpg files recursively under ham_dir
    img_map: Dict[str, str] = {
        p.stem: str(p) for p in ham_dir.rglob("*.jpg")
    }

    df["image_path"] = df["image_id"].map(img_map)
    missing = df["image_path"].isna().sum()
    if missing > 0:
        print(f"[WARN] HAM10000: {missing} rows missing image files (dropped).")
        df = df.dropna(subset=["image_path"]).copy()

    df["data_source"] = "ham10000"
    df["license"] = "CC-BY-NC-4.0 (HAM10000)"
    df["sex"] = _clean_sex(df["sex"])
    df["localization"] = _clean_localization(df["localization"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    return df[STANDARD_COLUMNS].copy()


def load_isic_api(api_meta_csv: Path) -> pd.DataFrame:
    """Load metadata collected by ISICAPICrawler."""
    api_meta_csv = Path(api_meta_csv)
    if not api_meta_csv.exists():
        raise FileNotFoundError(f"ISIC API metadata CSV not found at: {api_meta_csv}")

    df = pd.read_csv(api_meta_csv)
    df = df[df["image_path"].apply(lambda p: Path(str(p)).exists())].copy()
    df["sex"] = _clean_sex(df["sex"])
    df["localization"] = _clean_localization(df["localization"])
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    return df[STANDARD_COLUMNS].copy()


def load_isic2019(
    isic2019_dir: Path,
    exclude_ids: Optional[Set[str]] = None,
    max_per_class: Optional[Dict[str, int]] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Load non-overlapping supplementary samples from ISIC 2019 dataset on Kaggle."""
    isic2019_dir = Path(isic2019_dir)
    gt_candidates = list(isic2019_dir.rglob("*GroundTruth*.csv"))
    meta_candidates = list(isic2019_dir.rglob("*Metadata*.csv"))

    if not gt_candidates:
        raise FileNotFoundError(f"ISIC 2019 GroundTruth CSV not found under: {isic2019_dir}")

    gt_df = pd.read_csv(gt_candidates[0])
    id_col = "image" if "image" in gt_df.columns else gt_df.columns[0]

    # Convert one-hot ground truth columns to single dx label
    valid_cols = [c for c in ISIC2019_TO_DX if c in gt_df.columns]
    gt_df["dx_raw"] = gt_df[valid_cols].idxmax(axis=1)
    gt_df["dx"] = gt_df["dx_raw"].map(ISIC2019_TO_DX)
    gt_df = gt_df.rename(columns={id_col: "image_id"})

    # Exclude any ID already present in HAM10000 or ISIC API
    if exclude_ids:
        gt_df = gt_df[~gt_df["image_id"].isin(exclude_ids)].copy()

    # Merge clinical metadata if available
    if meta_candidates:
        meta_df = pd.read_csv(meta_candidates[0])
        meta_id_col = "image" if "image" in meta_df.columns else meta_df.columns[0]
        meta_df = meta_df.rename(columns={meta_id_col: "image_id"})
        df = gt_df.merge(meta_df, on="image_id", how="left")
    else:
        df = gt_df.copy()

    # Resolve lesion_id, age, sex, localization
    if "lesion_id" not in df.columns:
        df["lesion_id"] = "ISIC2019_" + df["image_id"].astype(str)
    else:
        df["lesion_id"] = df["lesion_id"].fillna("ISIC2019_" + df["image_id"].astype(str))

    df["age"] = pd.to_numeric(df.get("age_approx", pd.Series(dtype=float)), errors="coerce")
    df["sex"] = _clean_sex(df.get("sex", pd.Series(["unknown"] * len(df))))
    loc_col = "anatom_site_general" if "anatom_site_general" in df.columns else None
    df["localization"] = (
        _clean_localization(df[loc_col]) if loc_col else "unknown"
    )

    # Resolve image file paths
    img_map: Dict[str, str] = {
        p.stem: str(p) for p in isic2019_dir.rglob("*.jpg")
    }
    df["image_path"] = df["image_id"].map(img_map)
    df = df.dropna(subset=["image_path"]).copy()

    # Optional per-class sampling cap (useful to balance minority classes cleanly)
    if max_per_class:
        sampled_parts: List[pd.DataFrame] = []
        for dx_code, cap in max_per_class.items():
            if cap <= 0:
                continue
            sub = df[df["dx"] == dx_code]
            if len(sub) > cap:
                sub = sub.sample(n=cap, random_state=seed)
            sampled_parts.append(sub)
        df = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else df.iloc[0:0]

    df["data_source"] = "isic_2019"
    df["license"] = "CC-BY-NC (ISIC 2019)"
    return df[STANDARD_COLUMNS].copy()


def deduplicate_by_phash(df: pd.DataFrame, hash_size: int = 8) -> pd.DataFrame:
    """Remove exact/near-duplicate images using Perceptual Hash (pHash).

    Prioritizes keeping HAM10000 records first (preserving original lesion_ids).
    """
    source_priority = {"ham10000": 0, "isic_api_v2": 1, "isic_2019": 2}
    df_sorted = df.assign(
        _prio=df["data_source"].map(source_priority).fillna(9)
    ).sort_values("_prio")

    seen_hashes: Set[str] = set()
    keep_indices: List[int] = []
    corrupt_count = 0
    dup_count = 0

    for idx, row in tqdm(df_sorted.iterrows(), total=len(df_sorted), desc="pHash Deduplication"):
        try:
            with Image.open(row["image_path"]) as img:
                h = str(imagehash.phash(img, hash_size=hash_size))
        except Exception:
            corrupt_count += 1
            continue

        if h in seen_hashes:
            dup_count += 1
            continue
        seen_hashes.add(h)
        keep_indices.append(idx)

    print(f"[pHash] Removed {dup_count} duplicate images and {corrupt_count} corrupt images.")
    return df_sorted.loc[keep_indices].drop(columns=["_prio"]).reset_index(drop=True)


def merge_datasets(
    ham_dir: Path,
    output_dir: Path,
    isic_api_csv: Optional[Path] = None,
    isic2019_dir: Optional[Path] = None,
    isic2019_caps: Optional[Dict[str, int]] = None,
    run_phash_dedup: bool = True,
    seed: int = 42,
) -> pd.DataFrame:
    """Merge HAM10000 + ISIC API v2 + optional ISIC 2019 into a clean master CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    parts: List[pd.DataFrame] = []

    # 1. HAM10000 (Base)
    ham_df = load_ham10000(ham_dir)
    print(f"[Loaded] HAM10000: {len(ham_df)} images")
    parts.append(ham_df)
    used_ids: Set[str] = set(ham_df["image_id"].astype(str))

    # 2. ISIC Archive API v2 (Crawled)
    if isic_api_csv and Path(isic_api_csv).exists():
        api_df = load_isic_api(isic_api_csv)
        api_df = api_df[~api_df["image_id"].isin(used_ids)].copy()
        print(f"[Loaded] ISIC API v2 (new): {len(api_df)} images")
        parts.append(api_df)
        used_ids.update(api_df["image_id"].astype(str))

    # 3. ISIC 2019 (Optional supplementary)
    if isic2019_dir and Path(isic2019_dir).exists():
        i19_df = load_isic2019(
            isic2019_dir=isic2019_dir,
            exclude_ids=used_ids,
            max_per_class=isic2019_caps,
            seed=seed,
        )
        print(f"[Loaded] ISIC 2019 (new): {len(i19_df)} images")
        parts.append(i19_df)

    merged = pd.concat(parts, ignore_index=True)
    merged = merged[merged["dx"].isin(CLASSES)].copy()
    merged = merged.drop_duplicates(subset=["image_id"], keep="first").reset_index(drop=True)

    if run_phash_dedup:
        merged = deduplicate_by_phash(merged)

    # Save master metadata & before/after summary table
    master_csv = output_dir / "master_metadata.csv"
    merged.to_csv(master_csv, index=False)

    summary = (
        merged.pivot_table(
            index="dx", columns="data_source", values="image_id", aggfunc="count", fill_value=0
        )
        .reindex(CLASSES, fill_value=0)
    )
    summary["total"] = summary.sum(axis=1)
    summary_csv = output_dir / "stage1_data_summary.csv"
    summary.to_csv(summary_csv)

    print("\n" + "=" * 68)
    print(f"[DONE] Master dataset saved to: {master_csv} ({len(merged)} total images)")
    print(f"[DONE] Summary table saved to:  {summary_csv}")
    print("=" * 68)
    print(summary.to_string())

    return merged

