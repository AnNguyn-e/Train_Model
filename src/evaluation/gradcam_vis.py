"""Pure-PyTorch Grad-CAM Explainability for Skin Lesion Models.

Requires zero external Grad-CAM packages (100% compatible across Kaggle, Windows,
and Streamlit Demo). Supports side-by-side Baseline vs Custom Model comparison
to prove that CBAM / Coordinate Attention focuses strictly on the skin lesion
rather than hair, rulers, or dark dermoscope borders.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import CLASSES, IMG_SIZE
from src.data.image_preprocess import DermatologyPreprocessor, get_val_test_transforms


class GradCAMExplainer:
    """Computes Grad-CAM heatmaps via forward & full backward hooks on a target conv layer."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = (
            target_layer if target_layer is not None else model.get_gradcam_target_layer()
        )
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float, np.ndarray]:
        """Compute normalized [0, 1] Grad-CAM heatmap for a single image tensor (1, 3, H, W).

        Returns
        -------
        cam_map : np.ndarray (H, W) in [0, 1]
        pred_idx : int
        pred_conf : float
        probs : np.ndarray (num_classes,)
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_conf = float(probs[pred_idx])

        cls_idx = pred_idx if target_class is None else target_class
        score = logits[0, cls_idx]
        score.backward()

        assert self._activations is not None and self._gradients is not None
        # Global-average-pool gradients over spatial dims (H, W) -> channel weights alpha_k
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = (weights * self._activations).sum(dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=input_tensor.shape[2:], mode="bilinear", align_corners=False
        )[0, 0]

        cam_np = cam.cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, pred_idx, pred_conf, probs


def overlay_gradcam_on_image(
    img_rgb: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend JET colormap Grad-CAM heatmap onto an RGB image."""
    h, w = img_rgb.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h))
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = np.clip((1.0 - alpha) * img_rgb + alpha * heatmap_rgb, 0, 255).astype(np.uint8)
    return blended


def plot_gradcam_comparison(
    image_paths: List[str],
    true_labels: List[str],
    baseline_model: nn.Module,
    custom_model: nn.Module,
    device: torch.device,
    save_path: Path,
    baseline_name: str = "ResNet-34 Baseline",
    custom_name: str = "Custom Model",
    img_size: int = IMG_SIZE,
    preprocessor: Optional[DermatologyPreprocessor] = None,
) -> None:
    """Create 3-column comparison grid: [Original | Baseline Grad-CAM | Custom Grad-CAM]."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    transforms = get_val_test_transforms(img_size=img_size)
    exp_base = GradCAMExplainer(baseline_model.to(device))
    exp_cust = GradCAMExplainer(custom_model.to(device))

    n = len(image_paths)
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 3.5 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for i, (img_path, true_dx) in enumerate(zip(image_paths, true_labels)):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb_raw = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb_proc = preprocessor(rgb_raw) if preprocessor is not None else rgb_raw
            rgb_disp = cv2.resize(rgb_proc, (img_size, img_size))

            tensor = transforms(image=rgb_proc)["image"].unsqueeze(0).to(device)

            cam_b, pred_b, conf_b, _ = exp_base.generate(tensor)
            cam_c, pred_c, conf_c, _ = exp_cust.generate(tensor)

            vis_b = overlay_gradcam_on_image(rgb_disp, cam_b)
            vis_c = overlay_gradcam_on_image(rgb_disp, cam_c)

            axes[i, 0].imshow(rgb_disp)
            axes[i, 0].set_title(f"Original (True: {true_dx.upper()})", fontsize=10, fontweight="bold")

            axes[i, 1].imshow(vis_b)
            axes[i, 1].set_title(
                f"{baseline_name}\nPred: {CLASSES[pred_b].upper()} ({conf_b*100:.1f}%)",
                fontsize=9.5,
                color="darkgreen" if CLASSES[pred_b] == true_dx else "darkred",
            )

            axes[i, 2].imshow(vis_c)
            axes[i, 2].set_title(
                f"{custom_name}\nPred: {CLASSES[pred_c].upper()} ({conf_c*100:.1f}%)",
                fontsize=9.5,
                color="darkgreen" if CLASSES[pred_c] == true_dx else "darkred",
            )

            for j in range(3):
                axes[i, j].axis("off")
    finally:
        exp_base.remove_hooks()
        exp_cust.remove_hooks()

    plt.suptitle(
        f"Grad-CAM Visual Comparison: {baseline_name} vs {custom_name}",
        fontsize=13,
        fontweight="bold",
        y=1.005,
    )
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

