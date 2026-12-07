"""Dermatology-specific Image Preprocessing & Albumentations Augmentation Pipelines.

Includes:
- Automatic dark-border (dermoscope vignette) cropping
- Optional DullRazor hair removal (Black-Hat morphology + Telea inpainting)
- Shades of Gray color constancy (reduces lighting/device shift across datasets)
- Strictly separated Train (augmented) vs Val/Test (clean) Albumentations transforms
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

from src.config import IMG_SIZE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_black_borders(
    img_rgb: np.ndarray,
    threshold: int = 15,
    min_keep_ratio: float = 0.50,
) -> np.ndarray:
    """Remove dark circular/rectangular dermoscope borders if present."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mask = gray > threshold
    if not mask.any():
        return img_rgb

    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1

    h, w = img_rgb.shape[:2]
    crop_h, crop_w = y1 - y0, x1 - x0
    if (crop_h * crop_w) < (min_keep_ratio * h * w):
        return img_rgb

    return img_rgb[y0:y1, x0:x1]


def remove_hair_dullrazor(
    img_rgb: np.ndarray,
    kernel_size: int = 17,
    inpaint_radius: int = 3,
    threshold_val: int = 10,
) -> np.ndarray:
    """DullRazor algorithm: detect dark hair strands with Black-Hat and inpaint."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    _, hair_mask = cv2.threshold(blackhat, threshold_val, 255, cv2.THRESH_BINARY)
    # Dilate slightly to cover hair edges cleanly
    hair_mask = cv2.dilate(hair_mask, np.ones((3, 3), np.uint8), iterations=1)

    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    inpainted_bgr = cv2.inpaint(img_bgr, hair_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)


def color_constancy_shades_of_gray(
    img_rgb: np.ndarray,
    power: int = 6,
    gamma: float | None = None,
) -> np.ndarray:
    """Shades of Gray color constancy (Minkowski norm) to normalize skin illumination."""
    img = img_rgb.astype(np.float32)
    if gamma is not None:
        img = np.power(np.clip(img, 0, 255) / 255.0, gamma) * 255.0

    img_pow = np.power(np.clip(img, 1e-6, 255.0), power)
    channel_norm = np.power(img_pow.mean(axis=(0, 1)), 1.0 / power)
    gray_val = np.sqrt(np.sum(channel_norm ** 2)) / np.sqrt(3.0)

    scale = gray_val / (channel_norm + 1e-6)
    corrected = np.clip(img * scale[None, None, :], 0, 255).astype(np.uint8)
    return corrected


class DermatologyPreprocessor:
    """Composable dermatology preprocessing pipeline applied before resize/augmentation."""

    def __init__(
        self,
        use_border_crop: bool = True,
        use_hair_removal: bool = False,
        use_color_constancy: bool = True,
    ) -> None:
        self.use_border_crop = use_border_crop
        self.use_hair_removal = use_hair_removal
        self.use_color_constancy = use_color_constancy

    def __call__(self, img_rgb: np.ndarray) -> np.ndarray:
        out = img_rgb
        if self.use_border_crop:
            out = crop_black_borders(out)
        if self.use_hair_removal:
            out = remove_hair_dullrazor(out)
        if self.use_color_constancy:
            out = color_constancy_shades_of_gray(out)
        return out


def get_train_transforms(img_size: int = IMG_SIZE) -> A.Compose:
    """Data augmentation pipeline applied STRICTLY to the training split."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.88, 1.12),
                translate_percent=(-0.06, 0.06),
                rotate=(-45, 45),
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.7,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.35
            ),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(8, int(img_size * 0.12)),
                hole_width_range=(8, int(img_size * 0.12)),
                p=0.25,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def get_val_test_transforms(img_size: int = IMG_SIZE) -> A.Compose:
    """Deterministic preprocessing pipeline for Validation and Test splits (NO augmentation)."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def precache_preprocessed_images(
    df: pd.DataFrame,
    cache_dir: Path,
    target_size: int = 256,
    use_border_crop: bool = True,
    use_hair_removal: bool = False,
    use_color_constancy: bool = True,
    max_workers: int = 8,
    jpeg_quality: int = 92,
) -> pd.DataFrame:
    """Pre-apply dermatology preprocessing & resize ONCE to fast local cache (20x faster training).

    Avoids repeatedly decoding 4K images and running Border Crop + Shades of Gray on CPU
    every single epoch. Returns a copy of `df` with `image_path` pointing to cached files.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    preprocessor = DermatologyPreprocessor(
        use_border_crop=use_border_crop,
        use_hair_removal=use_hair_removal,
        use_color_constancy=use_color_constancy,
    )

    items = list(zip(df["image_id"].astype(str).tolist(), df["image_path"].astype(str).tolist()))

    def _process_one(pair: Tuple[str, str]) -> str:
        img_id, src_path = pair
        dest_path = cache_dir / f"{img_id}.jpg"
        if dest_path.exists() and dest_path.stat().st_size > 512:
            return str(dest_path)

        bgr = cv2.imread(src_path)
        if bgr is None:
            return src_path
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = preprocessor(rgb)
        rgb = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
        out_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(dest_path), out_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        return str(dest_path)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        new_paths = list(
            tqdm(
                ex.map(_process_one, items),
                total=len(items),
                desc=f"Pre-caching {target_size}x{target_size} preprocessed images",
            )
        )

    out_df = df.copy()
    out_df["image_path"] = new_paths
    return out_df


