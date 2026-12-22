"""Generate publication-quality 300 DPI visual diagram showing HOW Deep Learning
training actually works: Matrix/Tensor transformations from RGB image -> Conv2d
-> Attention -> Dual Pooling -> Linear -> Focal Loss -> Backpropagation -> AdamW + EMA.

Output: outputs/figures/training_matrix_flow_diagram.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"


def box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str,
    ec: str,
    fs: float = 8.2,
    bold: bool = False,
    tc: str = "#1B2631",
) -> None:
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.5,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc,
        linespacing=1.28,
    )


def arrow(
    ax,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#2C3E50",
    rad: float = 0.0,
    ls: str = "-",
) -> None:
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.6,
        linestyle=ls,
    )
    ax.add_patch(arr)


def build_training_flow_diagram(save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.5, 10.2), dpi=300, facecolor="white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Main Title
    ax.text(
        0.50,
        0.965,
        "QUÁ TRÌNH HUẤN LUYỆN MÔ HÌNH TỪ ĐẦU (TRAIN FROM SCRATCH): BIẾN ĐỔI MA TRẬN TỪNG BƯỚC",
        ha="center",
        va="center",
        fontsize=14.2,
        fontweight="bold",
        color="#154360",
    )
    ax.text(
        0.50,
        0.933,
        "Minh họa 1 bước cập nhật (1 Batch = 64 ảnh) trên mô hình DermDense-CBAM-Dual — lặp ~318 batch/Epoch × 90 Epochs",
        ha="center",
        va="center",
        fontsize=9.6,
        color="#566573",
    )

    # =========================================================================
    # SECTION 1 (TOP): FORWARD PASS — BIẾN ĐỔI MA TRẬN TENSOR
    # =========================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.015, 0.56),
            0.97,
            0.34,
            boxstyle="round,pad=0.01,rounding_size=0.018",
            facecolor="#F8FBFD",
            edgecolor="#2E86C1",
            linewidth=1.4,
            linestyle="-",
        )
    )
    ax.text(
        0.03,
        0.878,
        "GIAI ĐOẠN 1: LAN TRUYỀN XUÔI (FORWARD PASS) — Biến đổi Ma trận Ảnh → Ma trận Xác suất 8 Bệnh",
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#1A5276",
    )

    # Step 1: Image -> Matrix
    box(
        ax,
        0.028,
        0.60,
        0.135,
        0.24,
        "1. Ảnh RGB → Ma trận\n\nẢnh 224×224×3 pixel\n(giá trị 0..255)\n↓ Chuẩn hóa + MixUp\nTensor X:\n[64, 3, 224, 224]\n(số thực FP16)",
        "#FEF9E7",
        "#D68910",
        8.0,
        True,
    )
    arrow(ax, 0.165, 0.72, 0.193, 0.72, "#1A5276")

    # Step 2: Conv2d Backbone
    box(
        ax,
        0.195,
        0.60,
        0.165,
        0.24,
        "2. Tích chập (Conv2d)\nBackbone DenseNet-121\n\nTrượt bộ lọc W (khởi tạo\nngẫu nhiên) nhân ma trận:\n[64, 3, 224, 224]\n↓ (giảm H,W; tăng kênh C)\n[64, 64, 112, 112] → ...\n→ [64, 1024, 7, 7]",
        "#EBF5FB",
        "#2471A3",
        7.8,
        True,
    )
    arrow(ax, 0.362, 0.72, 0.390, 0.72, "#1A5276")

    # Step 3: Attention
    box(
        ax,
        0.392,
        0.60,
        0.135,
        0.24,
        "3. Khối Attention\n(CBAM / CoordAttn)\n\nNhân từng phần tử ⊙\nvới mặt nạ trọng số\nSigmoid ∈ [0, 1]:\n• Sáng vùng vết thương\n• Mờ lông / viền đen\nShape: [64, 1024, 7, 7]",
        "#FDEDEC",
        "#CB4335",
        7.8,
        True,
    )
    arrow(ax, 0.529, 0.72, 0.557, 0.72, "#1A5276")

    # Step 4: Dual Pooling
    box(
        ax,
        0.559,
        0.60,
        0.130,
        0.24,
        "4. Dual Pooling\n(Ép không gian 7×7)\n\n• AvgPool → [64, 1024]\n• MaxPool → [64, 1024]\n↓ Nối song song\nVector đặc trưng:\n[64, 2048]",
        "#FEF5E7",
        "#CA6F1E",
        7.8,
        True,
    )
    arrow(ax, 0.691, 0.72, 0.719, 0.72, "#1A5276")

    # Step 5: Custom Head Linear
    box(
        ax,
        0.721,
        0.60,
        0.135,
        0.24,
        "5. Nhân Ma trận Linear\n(Custom Head)\n\nBN → Dropout(0.25)\n[64,2048] × W₁[2048,512]\n→ SiLU → Dropout(0.2)\n[64,512] × W₂[512,8]\n↓ Logits:\n[64, 8]",
        "#F5EEF8",
        "#7D3C98",
        7.7,
        True,
    )
    arrow(ax, 0.858, 0.72, 0.882, 0.72, "#1A5276")

    # Step 6: Softmax Output
    box(
        ax,
        0.884,
        0.60,
        0.090,
        0.24,
        "6. Softmax\nXác suất ŷ\n[64, 8]\n\nVD ảnh 1:\nmel: 0.12\nnv : 0.65\nbcc: 0.08\n...",
        "#EAFAF1",
        "#1E8449",
        7.8,
        True,
    )

    # =========================================================================
    # SECTION 2 (MIDDLE RIGHT): LOSS COMPUTATION
    # =========================================================================
    arrow(ax, 0.929, 0.598, 0.929, 0.505, "#C0392B")
    box(
        ax,
        0.665,
        0.33,
        0.315,
        0.17,
        "GIAI ĐOẠN 2: TÍNH SAI SỐ (FOCAL LOSS)\n\nSo sánh dự đoán ŷ với Nhãn thật y\n(VD: thật = mel, ŷ_mel = 0.12)\nL = -α_t · (1 - p_t)^γ · log(p_t)  (γ = 1.5)\n→ Đoán sai lớp ung thư bị phạt CỰC NẶNG\n→ Ra 1 con số sai số duy nhất: Loss (Scalar)",
        "#FADBD8",
        "#922B21",
        7.8,
        True,
        "#641E16",
    )

    # =========================================================================
    # SECTION 3 (MIDDLE LEFT): BACKPROPAGATION + ADAMW + EMA
    # =========================================================================
    arrow(ax, 0.663, 0.415, 0.618, 0.415, "#922B21")

    box(
        ax,
        0.335,
        0.33,
        0.280,
        0.17,
        "GIAI ĐOẠN 3: LAN TRUYỀN NGƯỢC (BACKPROP)\n\nDùng Quy tắc Chuỗi (Chain Rule) tính đạo hàm ngược\ntừ Loss về từng ma trận trọng số W:\n∇W = ∂Loss / ∂W   (cho biết tăng/giảm W sẽ giảm Loss)\n+ Gradient Clipping (max_norm = 1.0) chống bùng nổ",
        "#FCF3CF",
        "#B7950B",
        8.1,
        True,
        "#7D6608",
    )

    arrow(ax, 0.333, 0.415, 0.292, 0.415, "#B7950B")

    box(
        ax,
        0.020,
        0.33,
        0.270,
        0.17,
        "GIAI ĐOẠN 4: CẬP NHẬT MA TRẬN (ADAMW + EMA)\n\n1) Cập nhật trọng số học trực tiếp:\n   W_mới = W_cũ − lr · AdamW(∇W)\n   (lr: Warmup 5 ep → Cosine giảm mượt 90 ep)\n2) Cập nhật bản sao mượt Model EMA:\n   W_EMA = 0.999·W_EMA + 0.001·W_mới",
        "#D5F5E3",
        "#1E8449",
        8.0,
        True,
        "#145A32",
    )

    # Feedback loop arrow from AdamW back up to Conv2d / Linear weights!
    arrow(ax, 0.195, 0.506, 0.265, 0.596, "#1E8449", rad=-0.12, ls="--")
    ax.text(
        0.105,
        0.533,
        "Ghi đè W_mới vào mạng\ncho Batch tiếp theo",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#1E8449",
    )

    # =========================================================================
    # SECTION 4 (BOTTOM): VÒNG LẶP 90 EPOCHS → VALIDATION → BEST_MODEL.PT
    # =========================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.015, 0.04),
            0.97,
            0.23,
            boxstyle="round,pad=0.01,rounding_size=0.018",
            facecolor="#F4F6F7",
            edgecolor="#566573",
            linewidth=1.3,
        )
    )
    ax.text(
        0.03,
        0.246,
        "GIAI ĐOẠN 5: TIẾN HÓA QUA 90 EPOCHS (TỪ TRỌNG SỐ NGẪU NHIÊN → MÔ HÌNH CHẨN ĐOÁN HOÀN CHỈNH)",
        ha="left",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#2C3E50",
    )

    epochs_info = [
        ("Epoch 1 (Mới khởi tạo)", "W hoàn toàn ngẫu nhiên\nĐoán gần như mù (~15–25%)\nLR tăng dần (Warmup)\nMixUp/CutMix = 0.4", "#FDEDEC", "#C0392B"),
        ("Epoch 10 → 40 (Học mạnh)", "Các bộ lọc Conv2d học được\nviền, màu sắc tố, mạng lưới vân\nVal Macro F1 tăng nhanh\n(~0.45 → 0.58)", "#FEF9E7", "#D68910"),
        ("Epoch 41 → 70 (Tinh chỉnh)", "Cosine LR giảm mượt\nAttention khóa chặt vết thương\nW_EMA ổn định hơn W thường\nVal Macro F1 đạt ~0.63–0.65", "#EBF5FB", "#2471A3"),
        ("Epoch 71 → 90 (Chốt ranh giới)", "Mix Taper hạ MixUp → 0\nNhìn ảnh gốc sắc nét\nLưu best_model.pt (EMA)\nDừng sớm nếu 20 ep không tăng", "#EAFAF1", "#1E8449"),
    ]
    xs = [0.03, 0.27, 0.51, 0.75]
    for idx, (title_e, desc_e, fc, ec) in enumerate(epochs_info):
        box(ax, xs[idx], 0.065, 0.215, 0.155, f"{title_e}\n\n{desc_e}", fc, ec, 7.8, False)
        if idx < 3:
            arrow(ax, xs[idx] + 0.217, 0.142, xs[idx + 1] - 0.002, 0.142, "#34495E")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] Training matrix flow diagram -> {save_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    build_training_flow_diagram(root / "outputs" / "figures" / "training_matrix_flow_diagram.png")
