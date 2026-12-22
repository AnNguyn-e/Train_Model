"""Generate publication-quality 300 DPI visual diagram of Custom Modules
(CBAM, Coordinate Attention, Dual Pooling, Custom Classifier Head, and 4-Model Pipeline).

Output: outputs/figures/custom_modules_architecture.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str = "#EBF5FB",
    edgecolor: str = "#2E86C1",
    fontsize: float = 8.5,
    bold: bool = False,
    text_color: str = "#1B2631",
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=text_color,
        linespacing=1.25,
    )


def draw_arrow(ax, x1: float, y1: float, x2: float, y2: float, color: str = "#34495E") -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color,
        linewidth=1.4,
    )
    ax.add_patch(arr)


def build_diagram(save_path: Path) -> None:
    fig = plt.figure(figsize=(16, 10.5), dpi=300, facecolor="white")
    gs = fig.add_gridspec(2, 2, hspace=0.22, wspace=0.14, left=0.03, right=0.97, top=0.91, bottom=0.04)

    fig.suptitle(
        "KIẾN TRÚC CUSTOM MÔ HÌNH NHẬN DIỆN 8 BỆNH VỀ DA (100% TRAIN FROM SCRATCH)",
        fontsize=15,
        fontweight="bold",
        color="#154360",
        y=0.965,
    )

    # ------------------------------------------------------------------
    # PANEL A: Luồng tổng thể 4 mô hình Custom
    # ------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("A. Luồng tổng thể 4 Kiến trúc Custom (Input 224×224 → 8 Lớp)", fontsize=11, fontweight="bold", color="#1A5276", pad=8)

    draw_box(ax1, 0.02, 0.36, 0.14, 0.28, "Ảnh soi da\n(224×224×3)\nBorder Crop +\nShades of Gray", "#FEF9E7", "#D68910", 8.0, True)

    models = [
        ("MobileNetV3-Large\n(960 ch | 5.04M)", "CoordAttn", 0.78, "#E8F8F5", "#138D75"),
        ("ResNet-34\n(512 ch | 21.59M)", "Multi-CBAM\n(L2/L3/L4)", 0.56, "#EBF5FB", "#2471A3"),
        ("DenseNet-121\n(1024 ch | 8.14M)", "CBAM\n(Đề xuất)", 0.34, "#EAFAF1", "#1E8449"),
        ("EfficientNet-B0\n(1280 ch | 5.16M)", "CoordAttn", 0.12, "#F5EEF8", "#7D3C98"),
    ]
    for b_txt, a_txt, y0, fc, ec in models:
        draw_arrow(ax1, 0.16, 0.50, 0.21, y0 + 0.07)
        draw_box(ax1, 0.21, y0, 0.22, 0.15, b_txt, fc, ec, 7.8, True)
        draw_arrow(ax1, 0.43, y0 + 0.075, 0.48, y0 + 0.075)
        draw_box(ax1, 0.48, y0, 0.15, 0.15, a_txt, "#FDEDEC", "#CB4335", 7.8, True)
        draw_arrow(ax1, 0.63, y0 + 0.075, 0.68, 0.50)

    draw_box(ax1, 0.68, 0.34, 0.14, 0.32, "Dual Pooling\n(Avg + Max)\nC → 2C\n+\nCustom Head", "#FEF5E7", "#CA6F1E", 8.0, True)
    draw_arrow(ax1, 0.82, 0.50, 0.86, 0.50)
    draw_box(ax1, 0.86, 0.32, 0.13, 0.36, "8 Lớp Bệnh\n(Focal Loss)\nakiec, bcc\nbkl, df, mel\nnv, scc, vasc", "#E8DAEF", "#6C3483", 7.6, True)

    # ------------------------------------------------------------------
    # PANEL B: CBAM (Channel Attention + Spatial Attention)
    # ------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title("B. Khối CBAM: Chọn Kênh Đặc Trưng + Khoanh Vùng Tổn Thương", fontsize=11, fontweight="bold", color="#922B21", pad=8)

    # Input
    draw_box(ax2, 0.02, 0.40, 0.12, 0.22, "Feature\nMap X\n(C×H×W)", "#F2F4F4", "#566573", 8.0, True)

    # Channel Attention group
    ax2.add_patch(FancyBboxPatch((0.17, 0.16), 0.35, 0.72, boxstyle="round,pad=0.02", facecolor="#FDEDEC", edgecolor="#E74C3C", linestyle="--", linewidth=1.2))
    ax2.text(0.345, 0.84, "1. Channel Attention (Nhìn CÁI GÌ?)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#922B21")
    draw_arrow(ax2, 0.14, 0.51, 0.19, 0.64)
    draw_arrow(ax2, 0.14, 0.51, 0.19, 0.38)
    draw_box(ax2, 0.19, 0.57, 0.12, 0.14, "AvgPool\n(C×1×1)", "#FFFFFF", "#C0392B", 7.8)
    draw_box(ax2, 0.19, 0.31, 0.12, 0.14, "MaxPool\n(C×1×1)", "#FFFFFF", "#C0392B", 7.8)
    draw_arrow(ax2, 0.31, 0.64, 0.35, 0.51)
    draw_arrow(ax2, 0.31, 0.38, 0.35, 0.51)
    draw_box(ax2, 0.35, 0.38, 0.15, 0.26, "Shared MLP\n(Conv1×1→SiLU\n→Conv1×1)\n+ Sigmoid", "#FADBD8", "#922B21", 7.4, True)

    # Multiply 1
    draw_arrow(ax2, 0.50, 0.51, 0.54, 0.51)
    draw_box(ax2, 0.54, 0.43, 0.06, 0.16, "⊗\nX'", "#FCF3CF", "#B7950B", 9.0, True)

    # Spatial Attention group
    ax2.add_patch(FancyBboxPatch((0.63, 0.16), 0.27, 0.72, boxstyle="round,pad=0.02", facecolor="#EBF5FB", edgecolor="#2E86C1", linestyle="--", linewidth=1.2))
    ax2.text(0.765, 0.84, "2. Spatial Attention (Ở ĐÂU?)", ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1A5276")
    draw_arrow(ax2, 0.60, 0.51, 0.65, 0.62)
    draw_arrow(ax2, 0.60, 0.51, 0.65, 0.40)
    draw_box(ax2, 0.65, 0.55, 0.10, 0.14, "Mean\n(1×H×W)", "#FFFFFF", "#2471A3", 7.5)
    draw_box(ax2, 0.65, 0.33, 0.10, 0.14, "Max\n(1×H×W)", "#FFFFFF", "#2471A3", 7.5)
    draw_arrow(ax2, 0.75, 0.62, 0.78, 0.51)
    draw_arrow(ax2, 0.75, 0.40, 0.78, 0.51)
    draw_box(ax2, 0.78, 0.36, 0.11, 0.30, "Concat\nConv 7×7\nSigmoid\nMask 2D", "#D6EAF8", "#1A5276", 7.4, True)

    draw_arrow(ax2, 0.89, 0.51, 0.92, 0.51)
    draw_box(ax2, 0.92, 0.40, 0.07, 0.22, "⊗\nOut", "#D5F5E3", "#1E8449", 8.5, True)

    ax2.text(
        0.50,
        0.06,
        "Tác dụng y khoa: Tự động tăng trọng số kênh sắc tố/mạch máu bệnh lý & khoanh sáng đúng vết thương, loại bỏ lông/thước đo/viền đen.",
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#2C3E50",
    )

    # ------------------------------------------------------------------
    # PANEL C: Coordinate Attention
    # ------------------------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis("off")
    ax3.set_title("C. Coordinate Attention (Siêu nhẹ & Giữ Tọa Độ 2D cho MobileNet/EfficientNet)", fontsize=11, fontweight="bold", color="#117864", pad=8)

    draw_box(ax3, 0.02, 0.39, 0.12, 0.22, "Feature\nMap X\n(C×H×W)", "#F2F4F4", "#566573", 8.0, True)
    draw_arrow(ax3, 0.14, 0.50, 0.19, 0.68)
    draw_arrow(ax3, 0.14, 0.50, 0.19, 0.32)

    draw_box(ax3, 0.19, 0.60, 0.15, 0.16, "X AvgPool (H)\n(C × H × 1)\nGiữ tọa độ Y", "#E8F8F5", "#138D75", 7.8, True)
    draw_box(ax3, 0.19, 0.24, 0.15, 0.16, "Y AvgPool (W)\n(C × 1 × W)\nGiữ tọa độ X", "#E8F8F5", "#138D75", 7.8, True)

    draw_arrow(ax3, 0.34, 0.68, 0.40, 0.50)
    draw_arrow(ax3, 0.34, 0.32, 0.40, 0.50)

    draw_box(ax3, 0.40, 0.36, 0.18, 0.28, "Concat (H+W)\nConv 1×1 (C/32)\nBatchNorm + SiLU\n(Học tương quan)", "#D1F2EB", "#0E6251", 7.8, True)

    draw_arrow(ax3, 0.58, 0.50, 0.64, 0.68)
    draw_arrow(ax3, 0.58, 0.50, 0.64, 0.32)

    draw_box(ax3, 0.64, 0.60, 0.16, 0.16, "Split H → Conv1×1\nSigmoid → a_h", "#FEF9E7", "#B7950B", 7.8, True)
    draw_box(ax3, 0.64, 0.24, 0.16, 0.16, "Split W → Conv1×1\nSigmoid → a_w", "#FEF9E7", "#B7950B", 7.8, True)

    draw_arrow(ax3, 0.80, 0.68, 0.85, 0.50)
    draw_arrow(ax3, 0.80, 0.32, 0.85, 0.50)

    draw_box(ax3, 0.85, 0.36, 0.13, 0.28, "Y = X ⊙\na_h ⊙ a_w\n(Định vị chính\nxác viền da)", "#D5F5E3", "#1E8449", 7.8, True)

    ax3.text(
        0.50,
        0.06,
        "Tác dụng y khoa: Nhẹ hơn CBAM, khắc phục nhược điểm mất vị trí của SE block -> định vị chính xác viền bất đối xứng (quy tắc ABCD).",
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#2C3E50",
    )

    # ------------------------------------------------------------------
    # PANEL D: Dual Pooling + Custom Classifier Head
    # ------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis("off")
    ax4.set_title("D. Dual Pooling (Avg + Max) & Custom Classifier Head Chống Overfitting", fontsize=11, fontweight="bold", color="#7E5109", pad=8)

    draw_box(ax4, 0.02, 0.39, 0.13, 0.22, "Attention\nOutput\n(C×7×7)", "#F2F4F4", "#566573", 8.0, True)

    draw_arrow(ax4, 0.15, 0.50, 0.20, 0.68)
    draw_arrow(ax4, 0.15, 0.50, 0.20, 0.32)

    draw_box(ax4, 0.20, 0.58, 0.20, 0.20, "Global Avg Pool\n(Vector C)\nBắt phân bố màu\n& diện tích nền", "#EBF5FB", "#2471A3", 7.6, True)
    draw_box(ax4, 0.20, 0.22, 0.20, 0.20, "Global Max Pool\n(Vector C)\nBắt đốm sắc tố đậm\n& ổ dị dạng cục bộ", "#FDEDEC", "#C0392B", 7.6, True)

    draw_arrow(ax4, 0.40, 0.68, 0.45, 0.50)
    draw_arrow(ax4, 0.40, 0.32, 0.45, 0.50)

    draw_box(ax4, 0.45, 0.36, 0.13, 0.28, "Concat\n(Vector 2C)\nĐầy đủ\ntoàn cục +\ncục bộ", "#FEF5E7", "#CA6F1E", 7.8, True)

    draw_arrow(ax4, 0.58, 0.50, 0.62, 0.50)

    draw_box(
        ax4,
        0.62,
        0.20,
        0.22,
        0.60,
        "Custom Classifier Head\n\nBatchNorm1d (2C)\n↓\nDropout (0.25)\n↓\nLinear (2C → H) + SiLU\n↓\nBatchNorm1d (H)\n↓\nDropout (0.20)\n↓\nLinear (H → 8)",
        "#F5EEF8",
        "#7D3C98",
        7.4,
        True,
    )

    draw_arrow(ax4, 0.84, 0.50, 0.88, 0.50)
    draw_box(ax4, 0.88, 0.35, 0.10, 0.30, "Softmax\n8 Lớp\nBệnh Da", "#D5F5E3", "#1E8449", 8.0, True)

    ax4.text(
        0.50,
        0.06,
        "Tác dụng y khoa: Không bỏ sót đốm Melanoma nhỏ bị loãng khi chỉ dùng AvgPool; BN + Dropout + SiLU chống học vẹt khi train từ đầu.",
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#2C3E50",
    )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] Custom modules architecture diagram -> {save_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_path = root / "outputs" / "figures" / "custom_modules_architecture.png"
    build_diagram(out_path)

