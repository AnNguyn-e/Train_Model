"""Centralized configuration for the 8-Class ISIC Skin Lesion Classification project.

Keeps class definitions, ISIC API queries, metadata mappings, random seeds,
and environment-aware paths (Local vs Kaggle) in one single source of truth.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Reproducibility & Standard Image/Split Settings
# ---------------------------------------------------------------------------
DEFAULT_SEED: int = 42
MULTI_SEEDS: List[int] = [42, 123, 2026]
IMG_SIZE: int = 224
SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)  # Train / Val / Test

# ---------------------------------------------------------------------------
# 8-Class Standard ISIC Taxonomy (HAM10000 7 classes + SCC)
# ---------------------------------------------------------------------------
CLASSES: List[str] = [
    "akiec",  # Actinic keratoses and intraepithelial carcinoma (Bowen's disease)
    "bcc",    # Basal cell carcinoma
    "bkl",    # Benign keratosis-like lesions
    "df",     # Dermatofibroma
    "mel",    # Melanoma
    "nv",     # Melanocytic nevi
    "scc",    # Squamous cell carcinoma (expanded class #8)
    "vasc",   # Vascular lesions
]

CLASS_TO_IDX: Dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: cls_name for idx, cls_name in enumerate(CLASSES)}

CLASS_FULL_NAMES: Dict[str, str] = {
    "akiec": "Actinic Keratoses / Bowen's Disease",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "scc": "Squamous Cell Carcinoma",
    "vasc": "Vascular Lesions",
}

# High-risk malignant / pre-malignant classes where Recall is clinically critical
HIGH_RISK_CLASSES: List[str] = ["mel", "bcc", "scc", "akiec"]

# ---------------------------------------------------------------------------
# Mapping from ISIC 2019 GroundTruth columns -> our 8-class codes
# ---------------------------------------------------------------------------
ISIC2019_TO_DX: Dict[str, str] = {
    "AK": "akiec",
    "BCC": "bcc",
    "BKL": "bkl",
    "DF": "df",
    "MEL": "mel",
    "NV": "nv",
    "SCC": "scc",
    "VASC": "vasc",
}

# ---------------------------------------------------------------------------
# ISIC Archive REST API v2 queries (verified against api.isic-archive.com/api/v2)
# Filters for dermoscopic images to stay in-domain with HAM10000.
# ---------------------------------------------------------------------------
ISIC_API_BASE_URL: str = "https://api.isic-archive.com/api/v2/images/search/"

ISIC_API_CLASS_QUERIES: Dict[str, List[str]] = {
    "scc": [
        'diagnosis_3:"Squamous cell carcinoma, NOS" AND image_type:"dermoscopic"',
        'diagnosis_3:"Squamous cell carcinoma, Invasive" AND image_type:"dermoscopic"',
    ],
    "df": [
        'diagnosis_3:"Dermatofibroma" AND image_type:"dermoscopic"',
    ],
    "vasc": [
        'diagnosis_3:"Hemangioma" AND image_type:"dermoscopic"',
        'diagnosis_3:"Angiokeratoma" AND image_type:"dermoscopic"',
    ],
    "akiec": [
        'diagnosis_3:"Solar or actinic keratosis" AND image_type:"dermoscopic"',
        'diagnosis_3:"Squamous cell carcinoma in situ" AND image_type:"dermoscopic"',
    ],
    "bcc": [
        'diagnosis_3:"Basal cell carcinoma" AND image_type:"dermoscopic"',
    ],
    "mel": [
        'diagnosis_3:"Melanoma, NOS" AND image_type:"dermoscopic"',
        'diagnosis_3:"Melanoma Invasive" AND image_type:"dermoscopic"',
    ],
}

# Default number of images to crawl per class from ISIC Archive API v2 (Level 1: ~25k-30k total)
# Focused on the new class (scc) and minority/high-risk classes (df, vasc, akiec, bcc, mel)
DEFAULT_API_QUOTAS: Dict[str, int] = {
    "scc": 1200,
    "df": 600,
    "vasc": 350,
    "akiec": 1000,
    "bcc": 1000,
    "mel": 850,
}

# ---------------------------------------------------------------------------
# Metadata normalization: anatomical site -> standardized localization & UV risk
# ---------------------------------------------------------------------------
LOCALIZATION_NORMALIZE_MAP: Dict[str, str] = {
    "anterior torso": "trunk",
    "posterior torso": "back",
    "lateral torso": "trunk",
    "torso": "trunk",
    "trunk": "trunk",
    "back": "back",
    "abdomen": "abdomen",
    "chest": "chest",
    "upper extremity": "upper extremity",
    "lower extremity": "lower extremity",
    "head/neck": "face",
    "head & neck": "face",
    "face": "face",
    "scalp": "scalp",
    "neck": "neck",
    "ear": "ear",
    "hand": "hand",
    "foot": "foot",
    "palms/soles": "acral",
    "acral": "acral",
    "oral/genital": "genital",
    "genital": "genital",
    "unknown": "unknown",
}

UV_EXPOSURE_MAP: Dict[str, str] = {
    # High UV exposure
    "face": "high_uv",
    "scalp": "high_uv",
    "neck": "high_uv",
    "ear": "high_uv",
    "hand": "high_uv",
    # Medium UV exposure
    "upper extremity": "medium_uv",
    "lower extremity": "medium_uv",
    "foot": "medium_uv",
    "acral": "medium_uv",
    # Low UV exposure
    "trunk": "low_uv",
    "back": "low_uv",
    "abdomen": "low_uv",
    "chest": "low_uv",
    "genital": "low_uv",
    # Missing / Unknown
    "unknown": "unknown",
}

# ---------------------------------------------------------------------------
# Environment-aware Project Paths (Local Windows vs Kaggle)
# ---------------------------------------------------------------------------
IS_KAGGLE: bool = os.path.exists("/kaggle/working")

PROJECT_ROOT: Path = (
    Path("/kaggle/working/Train_Model")
    if IS_KAGGLE
    else Path(__file__).resolve().parent.parent
)

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

# Standard Kaggle input paths (can be overridden via CLI args)
KAGGLE_HAM10000_DIR: Path = Path("/kaggle/input/skin-cancer-mnist-ham10000")
KAGGLE_ISIC2019_DIR: Path = Path("/kaggle/input/isic-2019-skin-lesion-images-for-classification")

