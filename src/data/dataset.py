"""PyTorch Dataset and DataLoader factory for 8-Class ISIC Skin Lesion Classification."""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import CLASS_TO_IDX, IMG_SIZE
from src.data.image_preprocess import (
    DermatologyPreprocessor,
    get_train_transforms,
    get_val_test_transforms,
)


class SkinLesionDataset(Dataset):
    """Loads dermoscopic images, applies optional dermatology preprocessing & Albumentations."""

    def __init__(
        self,
        df: pd.DataFrame,
        transforms=None,
        preprocessor: Optional[DermatologyPreprocessor] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.paths = self.df["image_path"].astype(str).tolist()
        if "label" in self.df.columns:
            self.labels = self.df["label"].astype(int).tolist()
        else:
            self.labels = self.df["dx"].map(CLASS_TO_IDX).astype(int).tolist()

        self.transforms = transforms
        self.preprocessor = preprocessor

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        bgr = cv2.imread(self.paths[idx])
        if bgr is None:
            # Safe black fallback if an image is unreadable
            rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        if self.preprocessor is not None:
            rgb = self.preprocessor(rgb)

        if self.transforms is not None:
            tensor = self.transforms(image=rgb)["image"]
        else:
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        return tensor, self.labels[idx]


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    img_size: int = IMG_SIZE,
    batch_size: int = 32,
    num_workers: int = 2,
    use_border_crop: bool = True,
    use_hair_removal: bool = False,
    use_color_constancy: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build Train / Val / Test DataLoaders with Train-only augmentation."""
    preprocessor = DermatologyPreprocessor(
        use_border_crop=use_border_crop,
        use_hair_removal=use_hair_removal,
        use_color_constancy=use_color_constancy,
    )

    train_ds = SkinLesionDataset(
        train_df, transforms=get_train_transforms(img_size), preprocessor=preprocessor
    )
    val_ds = SkinLesionDataset(
        val_df, transforms=get_val_test_transforms(img_size), preprocessor=preprocessor
    )
    test_ds = SkinLesionDataset(
        test_df, transforms=get_val_test_transforms(img_size), preprocessor=preprocessor
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader

