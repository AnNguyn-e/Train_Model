"""Local GPU Training & Resume Script (Optimized for NVIDIA GTX 1650 4GB VRAM).

Allows seamlessly continuing training or running Ablation experiments locally if
Kaggle GPU quota runs out:
- Defaults to `batch_size=16` + `AMP FP16` to stay comfortably within 4GB VRAM.
- Supports `--resume path/to/best_model.pt` to continue from a Kaggle checkpoint.
- Automatically remaps Kaggle `/kaggle/input/...` image paths to a local `--image-root`
  directory when loading `train.csv` / `val.csv` / `test.csv` downloaded from Kaggle.

Example
-------
    python scripts/train_local.py ^
        --processed-dir outputs/kaggle_out/processed ^
        --image-root data/raw ^
        --model dermdense_cbam_dual ^
        --loss focal ^
        --exp-name local_dermdense_seed123 ^
        --seed 123 ^
        --batch-size 16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASSES, DEFAULT_SEED, IMG_SIZE, LOGS_DIR, PROCESSED_DATA_DIR
from src.data.dataset import create_dataloaders
from src.engine.trainer import TrainConfig, Trainer, seed_everything
from src.losses.focal_loss import build_loss, compute_class_weights
from src.models.architectures import build_model


def _remap_image_paths(df: pd.DataFrame, image_root: Path | None) -> pd.DataFrame:
    """Remap Kaggle image paths to local files by matching image_id stem under `image_root`."""
    if image_root is None:
        return df

    sample_path = Path(str(df["image_path"].iloc[0]))
    if sample_path.exists():
        return df

    print(f"[INFO] Remapping Kaggle image paths using local root: {image_root}")
    local_map: Dict[str, str] = {p.stem: str(p) for p in Path(image_root).rglob("*.jpg")}
    out = df.copy()
    out["image_path"] = out["image_id"].astype(str).map(local_map)
    missing = out["image_path"].isna().sum()
    if missing > 0:
        print(f"[WARN] {missing} images not found under {image_root} (dropped).")
        out = out.dropna(subset=["image_path"]).reset_index(drop=True)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or resume 8-Class ISIC models locally on GTX 1650 (4GB VRAM)."
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help="Optional local folder containing downloaded images (remaps Kaggle paths).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="dermdense_cbam_dual",
        choices=["mobilenetv3_large_ca", "resnet34_cbam", "dermdense_cbam_dual", "efficientnet_b0_ca"],
    )
    parser.add_argument("--loss", type=str, default="focal", choices=["ce", "weighted_ce", "focal"])
    parser.add_argument("--exp-name", type=str, default="local_exp")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16, help="16 (or 12) fits 4GB VRAM safely.")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--use-hair-removal", action="store_true")
    parser.add_argument("--no-cbam", action="store_true", help="Ablation flag: disable CBAM / CA.")
    parser.add_argument("--no-dual-pool", action="store_true", help="Ablation flag: disable Dual Pooling.")
    parser.add_argument("--resume", type=Path, default=None, help="Optional .pt checkpoint to resume from.")
    parser.add_argument("--output-dir", type=Path, default=LOGS_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    train_df = _remap_image_paths(pd.read_csv(args.processed_dir / "train.csv"), args.image_root)
    val_df = _remap_image_paths(pd.read_csv(args.processed_dir / "val.csv"), args.image_root)
    test_df = _remap_image_paths(pd.read_csv(args.processed_dir / "test.csv"), args.image_root)

    train_loader, val_loader, test_loader = create_dataloaders(
        train_df,
        val_df,
        test_df,
        img_size=IMG_SIZE,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_border_crop=True,
        use_hair_removal=args.use_hair_removal,
        use_color_constancy=True,
    )

    model_kwargs = {}
    if args.model in ("resnet34_cbam", "dermdense_cbam_dual"):
        model_kwargs = {"use_cbam": not args.no_cbam, "use_dual_pool": not args.no_dual_pool}
    elif args.model in ("efficientnet_b0_ca", "mobilenetv3_large_ca"):
        model_kwargs = {"use_coord_attn": not args.no_cbam, "use_dual_pool": not args.no_dual_pool}

    model = build_model(args.model, num_classes=len(CLASSES), pretrained=False, **model_kwargs)

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu")
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        print(f"[RESUME] Loaded weights from: {args.resume}")

    use_weights = args.loss in ("weighted_ce", "focal")
    class_weights = (
        compute_class_weights(train_df["label"].values, num_classes=len(CLASSES), method="effective_num")
        if use_weights
        else None
    )
    criterion = build_loss(args.loss, class_weights=class_weights, gamma=2.0, label_smoothing=0.05)

    cfg = TrainConfig(
        exp_name=args.exp_name,
        model_name=args.model,
        loss_name=args.loss,
        epochs=args.epochs,
        warmup_epochs=0 if args.resume else args.warmup_epochs,
        seed=args.seed,
        use_amp=True,
    )

    trainer = Trainer(model=model, criterion=criterion, config=cfg, output_dir=args.output_dir)
    trainer.fit(train_loader, val_loader)

    # Final evaluation on held-out Test set
    best_ckpt = torch.load(args.output_dir / args.exp_name / "best_model.pt", map_location=trainer.device)
    trainer.model.load_state_dict(best_ckpt["model_state_dict"])
    _, test_metrics, _, _ = trainer.evaluate(test_loader)
    print("\n[LOCAL TEST RESULTS]", {k: round(v, 4) for k, v in test_metrics.items()})


if __name__ == "__main__":
    main()

