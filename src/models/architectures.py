"""Model Architectures for Fair Comparison & Ablation Study (8-Class ISIC).

Models provided:
1. `mobilenetv3_large_ca`: Lightweight MobileNetV3-Large + Coordinate Attention + Dual Pooling
                           + Custom Head (optimized for fast mobile/web inference).
2. `resnet34_cbam`       : ResNet-34 + Multi-stage CBAM + Dual Pooling + Custom Head
                           (noise-robust residual architecture with multi-stage attention).
3. `dermdense_cbam_dual` : Proposed Custom DenseNet-121 + CBAM + Dual Pooling + Custom Head
                           (supports ablation flags: `use_cbam`, `use_dual_pool`).
4. `efficientnet_b0_ca`  : Lightweight EfficientNet-B0 + Coordinate Attention + Dual Pooling
                           + Custom Head (optimized for fast Demo deployment).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import timm
import torch
import torch.nn as nn

from src.config import CLASSES
from src.models.attention import (
    CBAM,
    CoordinateAttention,
    CustomClassifierHead,
    DualPooling2d,
)


class MobileNetV3LargeCoordAttn(nn.Module):
    """Model 1 (Lightweight MobileNetV3-Large): MobileNetV3-Large + Coordinate Attention + Dual Pooling."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        pretrained: bool = True,
        use_coord_attn: bool = True,
        use_dual_pool: bool = True,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.use_coord_attn = use_coord_attn
        self.use_dual_pool = use_dual_pool

        self.backbone = timm.create_model(
            "mobilenetv3_large_100", pretrained=pretrained, num_classes=0, global_pool=""
        )
        in_ch = self.backbone.num_features  # 960

        self.attention = CoordinateAttention(in_ch, reduction=32) if use_coord_attn else nn.Identity()
        self.pool = (
            DualPooling2d()
            if use_dual_pool
            else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        )
        feat_dim = in_ch * 2 if use_dual_pool else in_ch
        self.head = CustomClassifierHead(
            in_features=feat_dim,
            num_classes=num_classes,
            hidden_dim=384,
            dropout_1=dropout,
            dropout_2=max(0.2, dropout - 0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.backbone.forward_features(x)
        feat_map = self.attention(feat_map)
        feat = self.pool(feat_map)
        return self.head(feat)

    def get_param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.attention.parameters()) + list(self.head.parameters())
        return backbone_params, head_params

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.backbone.blocks[-1]


class ResNet34CBAM(nn.Module):
    """Model 2 (Custom ResNet-34): Multi-stage CBAM (layer2/3/4) + Dual Pooling + Custom Head."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        pretrained: bool = True,
        use_cbam: bool = True,
        use_dual_pool: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.use_cbam = use_cbam
        self.use_dual_pool = use_dual_pool

        base = timm.create_model("resnet34", pretrained=pretrained, num_classes=0)
        self.stem = nn.Sequential(base.conv1, base.bn1, base.act1, base.maxpool)
        self.layer1 = base.layer1  # 64 ch
        self.layer2 = base.layer2  # 128 ch
        self.layer3 = base.layer3  # 256 ch
        self.layer4 = base.layer4  # 512 ch

        self.cbam2 = CBAM(128) if use_cbam else nn.Identity()
        self.cbam3 = CBAM(256) if use_cbam else nn.Identity()
        self.cbam4 = CBAM(512) if use_cbam else nn.Identity()

        self.pool = DualPooling2d() if use_dual_pool else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        feat_dim = 512 * 2 if use_dual_pool else 512
        self.head = CustomClassifierHead(
            in_features=feat_dim,
            num_classes=num_classes,
            hidden_dim=256,
            dropout_1=dropout,
            dropout_2=max(0.2, dropout - 0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.cbam2(self.layer2(x))
        x = self.cbam3(self.layer3(x))
        x = self.cbam4(self.layer4(x))
        feat = self.pool(x)
        return self.head(feat)

    def get_param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        backbone_mods = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]
        head_mods = [self.cbam2, self.cbam3, self.cbam4, self.head]
        backbone_params = [p for m in backbone_mods for p in m.parameters()]
        head_params = [p for m in head_mods for p in m.parameters()]
        return backbone_params, head_params

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.layer4[-1]


class DermDenseCBAMDual(nn.Module):
    """Model 3 (Proposed Custom DenseNet-121): DenseNet-121 + CBAM + Dual Pooling + Custom Head."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        pretrained: bool = True,
        use_cbam: bool = True,
        use_dual_pool: bool = True,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.use_cbam = use_cbam
        self.use_dual_pool = use_dual_pool

        self.backbone = timm.create_model(
            "densenet121", pretrained=pretrained, num_classes=0, global_pool=""
        )
        in_ch = self.backbone.num_features  # 1024

        self.attention = CBAM(in_ch, reduction=16) if use_cbam else nn.Identity()
        self.pool = (
            DualPooling2d()
            if use_dual_pool
            else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        )
        feat_dim = in_ch * 2 if use_dual_pool else in_ch
        self.head = CustomClassifierHead(
            in_features=feat_dim,
            num_classes=num_classes,
            hidden_dim=512,
            dropout_1=dropout,
            dropout_2=max(0.2, dropout - 0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.backbone.forward_features(x)
        feat_map = self.attention(feat_map)
        feat = self.pool(feat_map)
        return self.head(feat)

    def get_param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.attention.parameters()) + list(self.head.parameters())
        return backbone_params, head_params

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.backbone.features.denseblock4


class EfficientNetB0CoordAttn(nn.Module):
    """Model 4 (Lightweight Demo Model): EfficientNet-B0 + Coordinate Attention + Dual Pooling."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        pretrained: bool = True,
        use_coord_attn: bool = True,
        use_dual_pool: bool = True,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=pretrained, num_classes=0, global_pool=""
        )
        in_ch = self.backbone.num_features  # 1280

        self.attention = CoordinateAttention(in_ch, reduction=32) if use_coord_attn else nn.Identity()
        self.pool = (
            DualPooling2d()
            if use_dual_pool
            else nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
        )
        feat_dim = in_ch * 2 if use_dual_pool else in_ch
        self.head = CustomClassifierHead(
            in_features=feat_dim,
            num_classes=num_classes,
            hidden_dim=384,
            dropout_1=dropout,
            dropout_2=max(0.2, dropout - 0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_map = self.backbone.forward_features(x)
        feat_map = self.attention(feat_map)
        feat = self.pool(feat_map)
        return self.head(feat)

    def get_param_groups(self) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.attention.parameters()) + list(self.head.parameters())
        return backbone_params, head_params

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.backbone.conv_head


def build_model(
    model_name: str,
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    **kwargs,
) -> nn.Module:
    """Factory function to instantiate any registered model by name."""
    registry = {
        "mobilenetv3_large_ca": MobileNetV3LargeCoordAttn,
        "resnet34_cbam": ResNet34CBAM,
        "dermdense_cbam_dual": DermDenseCBAMDual,
        "efficientnet_b0_ca": EfficientNetB0CoordAttn,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(registry.keys())}")
    return registry[model_name](num_classes=num_classes, pretrained=pretrained, **kwargs)


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for model complexity reporting."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}

