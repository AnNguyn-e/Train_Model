"""Feature Engineering, Exogenous Clinical Variables, ABCD Extraction & Encoding.

Creates domain-informed exogenous features (UV exposure risk, clinical age risk group),
extracts interpretable ABCD dermatology image features (Asymmetry, Border, Color, Texture),
and fits scikit-learn encoders/scalers STRICTLY on the training split to prevent leakage.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

from src.config import CLASS_TO_IDX, CLASSES, IDX_TO_CLASS, UV_EXPOSURE_MAP


# ---------------------------------------------------------------------------
# 1. Exogenous Clinical Features
# ---------------------------------------------------------------------------
def _map_age_risk_group(age: float) -> str:
    if pd.isna(age):
        return "unknown"
    if age < 30:
        return "under_30"
    if age < 50:
        return "30_to_49"
    if age < 70:
        return "50_to_69"
    return "70_plus"


def add_exogenous_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add medically grounded exogenous features derived from clinical metadata."""
    out = df.copy()
    out["age"] = pd.to_numeric(out["age"], errors="coerce")
    out["sex"] = out["sex"].fillna("unknown").astype(str).str.strip().str.lower()
    out["localization"] = (
        out["localization"].fillna("unknown").astype(str).str.strip().str.lower()
    )

    # Exogenous Feature 1: UV exposure risk zone based on anatomical site
    out["uv_exposure_risk"] = out["localization"].map(UV_EXPOSURE_MAP).fillna("unknown")

    # Exogenous Feature 2: Clinical age risk stratification
    out["age_risk_group"] = out["age"].apply(_map_age_risk_group)

    # Target numeric label (fixed deterministic mapping across all splits)
    if "dx" in out.columns:
        out["label"] = out["dx"].map(CLASS_TO_IDX)

    return out


# ---------------------------------------------------------------------------
# 2. Clinical ABCD + Texture Feature Extraction from Images
# ---------------------------------------------------------------------------
ABCD_FEATURE_COLUMNS: List[str] = [
    "abcd_asymmetry_h",
    "abcd_asymmetry_v",
    "abcd_border_irregularity",
    "abcd_lesion_area_ratio",
    "color_lab_l_mean",
    "color_lab_l_std",
    "color_lab_a_mean",
    "color_lab_a_std",
    "color_lab_b_mean",
    "color_lab_b_std",
    "color_hsv_h_std",
    "color_hsv_s_mean",
    "color_hsv_v_std",
    "texture_laplacian_var",
    "dark_pixel_ratio",
]


def extract_abcd_features_single(image_path: str, resize_to: int = 128) -> Dict[str, float]:
    """Extract lightweight, interpretable ABCD + color/texture statistics from one image."""
    default_vals = {col: np.nan for col in ABCD_FEATURE_COLUMNS}
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        return default_vals

    img_bgr = cv2.resize(img_bgr, (resize_to, resize_to), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Approximate lesion segmentation via inverted Otsu threshold on Gaussian-blurred grayscale
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask_bin = (mask > 0).astype(np.uint8)

    # A — Asymmetry (horizontal & vertical IoU difference of binary mask)
    mask_h = np.fliplr(mask_bin)
    mask_v = np.flipud(mask_bin)
    denom = float(mask_bin.sum()) + 1e-6
    asym_h = float(np.abs(mask_bin.astype(int) - mask_h.astype(int)).sum()) / (2.0 * denom)
    asym_v = float(np.abs(mask_bin.astype(int) - mask_v.astype(int)).sum()) / (2.0 * denom)

    # B — Border irregularity (P^2 / (4 * pi * A), ideal circle = 1.0)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = float(cv2.contourArea(largest))
        perim = float(cv2.arcLength(largest, True))
        border_irreg = (perim ** 2) / (4.0 * np.pi * area + 1e-6) if area > 10 else np.nan
        area_ratio = area / float(resize_to * resize_to)
    else:
        border_irreg = np.nan
        area_ratio = 0.0

    # C — Color moments in CIELAB and HSV color spaces
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    # D / Texture — Laplacian variance (sharpness/skin pattern) & dark pigment ratio
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_ratio = float((gray < 60).mean())

    return {
        "abcd_asymmetry_h": asym_h,
        "abcd_asymmetry_v": asym_v,
        "abcd_border_irregularity": min(border_irreg, 50.0) if not np.isnan(border_irreg) else np.nan,
        "abcd_lesion_area_ratio": area_ratio,
        "color_lab_l_mean": float(lab[:, :, 0].mean()),
        "color_lab_l_std": float(lab[:, :, 0].std()),
        "color_lab_a_mean": float(lab[:, :, 1].mean()),
        "color_lab_a_std": float(lab[:, :, 1].std()),
        "color_lab_b_mean": float(lab[:, :, 2].mean()),
        "color_lab_b_std": float(lab[:, :, 2].std()),
        "color_hsv_h_std": float(hsv[:, :, 0].std()),
        "color_hsv_s_mean": float(hsv[:, :, 1].mean()),
        "color_hsv_v_std": float(hsv[:, :, 2].std()),
        "texture_laplacian_var": lap_var,
        "dark_pixel_ratio": dark_ratio,
    }


def extract_abcd_features_df(
    df: pd.DataFrame,
    max_workers: int = 8,
    resize_to: int = 128,
) -> pd.DataFrame:
    """Extract ABCD + color/texture features across a DataFrame in parallel."""
    paths = df["image_path"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        records = list(
            tqdm(
                ex.map(lambda p: extract_abcd_features_single(p, resize_to=resize_to), paths),
                total=len(paths),
                desc="Extracting ABCD features",
            )
        )
    feat_df = pd.DataFrame(records, index=df.index)
    return pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)


# ---------------------------------------------------------------------------
# 3. Leakage-free Tabular Encoder & Scaler (fit ONLY on Train)
# ---------------------------------------------------------------------------
class TabularFeatureEncoder:
    """Encodes categorical metadata and scales numeric features without leakage."""

    CATEGORICAL_COLS: List[str] = [
        "sex",
        "localization",
        "uv_exposure_risk",
        "age_risk_group",
        "data_source",
    ]

    def __init__(self, include_abcd: bool = True) -> None:
        self.include_abcd = include_abcd
        self.numeric_cols: List[str] = ["age"] + (ABCD_FEATURE_COLUMNS if include_abcd else [])
        self.pipeline: Optional[ColumnTransformer] = None
        self.feature_names_: List[str] = []

    def fit(self, train_df: pd.DataFrame) -> "TabularFeatureEncoder":
        """Fit imputers, scalers, and one-hot encoders STRICTLY on the training split."""
        num_cols = [c for c in self.numeric_cols if c in train_df.columns]
        cat_cols = [c for c in self.CATEGORICAL_COLS if c in train_df.columns]

        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        self.pipeline = ColumnTransformer(
            transformers=[
                ("num", num_pipe, num_cols),
                ("cat", cat_pipe, cat_cols),
            ],
            remainder="drop",
        )
        self.pipeline.fit(train_df)
        self.feature_names_ = list(self.pipeline.get_feature_names_out())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform any split (train/val/test) using parameters learned from train."""
        if self.pipeline is None:
            raise RuntimeError("TabularFeatureEncoder must be fitted before calling transform().")
        return self.pipeline.transform(df)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def save(self, output_dir: Path) -> Tuple[Path, Path]:
        """Persist fitted encoder and deterministic label mapping for reproducibility."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        enc_path = output_dir / "tabular_encoder.joblib"
        joblib.dump(self, enc_path)

        label_map_path = output_dir / "label_mapping.json"
        label_map_path.write_text(
            json.dumps(
                {"classes": CLASSES, "class_to_idx": CLASS_TO_IDX, "idx_to_class": IDX_TO_CLASS},
                indent=2,
            ),
            encoding="utf-8",
        )
        return enc_path, label_map_path

