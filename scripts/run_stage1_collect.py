"""CLI entry point for Stage 1: External Data Collection (ISIC API v2) & Multi-source Merging.

Examples
--------
1) Crawl supplementary images from ISIC Archive REST API v2 (excluding HAM10000 IDs):
    python scripts/run_stage1_collect.py --crawl-api ^
        --ham-dir "/kaggle/input/skin-cancer-mnist-ham10000" ^
        --api-out-dir "data/raw/isic_api_external"

2) Merge HAM10000 + ISIC API crawled data (+ optional ISIC 2019 on Kaggle) with pHash dedup:
    python scripts/run_stage1_collect.py --merge ^
        --ham-dir "/kaggle/input/skin-cancer-mnist-ham10000" ^
        --api-out-dir "data/raw/isic_api_external" ^
        --isic2019-dir "/kaggle/input/isic-2019-skin-lesion-images-for-classification" ^
        --processed-dir "data/processed"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Set

import pandas as pd

# Allow running directly via `python scripts/run_stage1_collect.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_API_QUOTAS,
    DEFAULT_SEED,
    KAGGLE_HAM10000_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
)
from src.data.isic_api_crawler import ISICAPICrawler
from src.data.merge_and_dedup import merge_datasets


def _load_ham_ids(ham_dir: Path) -> Set[str]:
    meta_csv = ham_dir / "HAM10000_metadata.csv"
    if meta_csv.exists():
        df = pd.read_csv(meta_csv, usecols=["image_id"])
        return set(df["image_id"].astype(str))
    return set()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: Collect ISIC API v2 data & merge with HAM10000 / ISIC 2019."
    )
    parser.add_argument(
        "--crawl-api",
        action="store_true",
        help="Run ISIC Archive REST API v2 crawler to collect external images.",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge HAM10000 + ISIC API (+ optional ISIC 2019) and deduplicate.",
    )
    parser.add_argument(
        "--ham-dir",
        type=Path,
        default=KAGGLE_HAM10000_DIR,
        help="Directory containing HAM10000_metadata.csv and image folders.",
    )
    parser.add_argument(
        "--api-out-dir",
        type=Path,
        default=RAW_DATA_DIR / "isic_api_external",
        help="Directory to save ISIC API crawled images and metadata CSV.",
    )
    parser.add_argument(
        "--isic2019-dir",
        type=Path,
        default=None,
        help="Optional directory containing ISIC 2019 dataset (e.g., Kaggle input).",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Output directory for master_metadata.csv and summary table.",
    )
    parser.add_argument(
        "--skip-phash",
        action="store_true",
        help="Skip perceptual hash (pHash) deduplication (faster, ID-only dedup).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Number of download threads for ISIC API crawler.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for reproducible sampling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.crawl_api and not args.merge:
        print("Please pass --crawl-api and/or --merge. Use --help for usage.")
        return

    if args.crawl_api:
        exclude_ids = _load_ham_ids(args.ham_dir)
        print(f"Loaded {len(exclude_ids)} HAM10000 image_ids to exclude from API crawl.")
        crawler = ISICAPICrawler(
            output_dir=args.api_out_dir,
            exclude_ids=exclude_ids,
            max_workers=args.max_workers,
        )
        crawler.crawl(class_quotas=DEFAULT_API_QUOTAS)

    if args.merge:
        # Level 1 (~25k-30k total): take all non-overlapping ISIC 2019 samples (caps=None)
        api_csv = args.api_out_dir / "external_isic_api_metadata.csv"
        merge_datasets(
            ham_dir=args.ham_dir,
            output_dir=args.processed_dir,
            isic_api_csv=api_csv if api_csv.exists() else None,
            isic2019_dir=args.isic2019_dir,
            isic2019_caps=None,
            run_phash_dedup=not args.skip_phash,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

