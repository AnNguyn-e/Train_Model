"""Custom Attention Modules, Dual Pooling, and Regularized Classifier Head.

Components designed specifically for dermoscopic skin lesion classification:
- CBAM (Channel + Spatial Attention): suppresses hair, rulers, and dark borders.
- CoordinateAttention: lightweight directional attention preserving 2D lesion coordinates.
- DualPooling2d: concatenates Global Avg Pool (global pigment) + Global Max Pool (focal dots).
- CustomClassifierHead: BN -> Dropout -> Linear -> SiLU -> BN -> Dropout -> Linear.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Channel Attention submodule of CBAM using shared MLP over Avg + Max pooled descriptors."""

    def __init__(self, in_channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid_channels = max(8, in_channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class SpatialAttention(nn.Module):
    """Spatial Attention submodule of CBAM generating a 2D focus mask over the skin lesion."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_desc = torch.cat([avg_out, max_out], dim=1)
        mask = self.sigmoid(self.conv(spatial_desc))
        return x * mask


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel Attention -> Spatial Attention)."""

    def __init__(self, in_channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel_attn = ChannelAttention(in_channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class CoordinateAttention(nn.Module):
    """Lightweight Coordinate Attention preserving exact H/W spatial coordinates."""

    def __init__(self, in_channels: int, reduction: int = 32) -> None:
        super().__init__()
        mid_channels = max(8, in_channels // reduction)
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.size()
        x_h = self.pool_h(x)  # (B, C, H, 1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (B, C, W, 1)

        y = torch.cat([x_h, x_w], dim=2)  # (B, C, H+W, 1)
        y = self.act(self.bn1(self.conv1(y)))

        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)  # (B, mid, 1, W)

        a_h = torch.sigmoid(self.conv_h(y_h))
        a_w = torch.sigmoid(self.conv_w(y_w))
        return x * a_h * a_w


class DualPooling2d(nn.Module):
    """Concatenates Global Average Pooling and Global Max Pooling (C -> 2C)."""

    def __init__(self) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_feat = self.avg_pool(x).flatten(1)
        max_feat = self.max_pool(x).flatten(1)
        return torch.cat([avg_feat, max_feat], dim=1)


class CustomClassifierHead(nn.Module):
    """Regularized two-layer classifier head tailored for medical imaging generalization."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dim: int = 512,
        dropout_1: float = 0.4,
        dropout_2: float = 0.3,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=dropout_1),
            nn.Linear(in_features, hidden_dim, bias=False),
            nn.SiLU(inplace=True),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(p=dropout_2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

