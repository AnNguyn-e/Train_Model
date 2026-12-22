"""Generate 6 separate, large, crystal-clear 300 DPI educational illustrations
(one per mathematical step of Deep Learning training) so each concept can be
studied individually and inserted cleanly into slides or reports.

Outputs: outputs/figures/math_steps/
  - step1_conv2d.png
  - step2_silu_cbam.png
  - step3_dual_pooling.png
  - step4_focal_loss.png
  - step5_backprop_gd.png
  - step6_lr_ema.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.family"] = "DejaVu Sans"


def save_step1_conv2d(out_dir: Path) -> Path:
    fig = plt.figure(figsize=(10.5, 4.4), dpi=300, facecolor="white")
    fig.suptitle("Bước 1: Phép Tích chập (Conv2d 3×3) — Cách bộ lọc phát hiện đường viền vết thương",
                 fontsize=12.5, fontweight="bold", color="#154360", y=0.96)

    in_mat = np.array([
        [100, 100, 100, 20, 20],
        [100, 100, 100, 20, 20],
        [100, 100, 100, 20, 20],
        [100, 100, 100, 20, 20],
        [100, 100, 100, 20, 20],
    ])
    ker = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
    out_mat = np.array([[int(np.sum(in_mat[r:r+3, c:c+3] * ker)) for c in range(3)] for r in range(3)])

    ax_in = fig.add_axes([0.05, 0.18, 0.32, 0.65])
    ax_k = fig.add_axes([0.44, 0.27, 0.19, 0.45])
    ax_o = fig.add_axes([0.70, 0.24, 0.23, 0.52])

    ax_in.imshow(in_mat, cmap="YlOrBr_r", vmin=0, vmax=120)
    for r in range(5):
        for c in range(5):
            ax_in.text(c, r, str(in_mat[r, c]), ha="center", va="center", fontsize=10,
                       color="white" if in_mat[r, c] < 50 else "#1B2631", fontweight="bold")
    ax_in.add_patch(Rectangle((0.5, 0.5), 3, 3, fill=False, edgecolor="#E74C3C", lw=2.8))
    ax_in.set_xticks([]); ax_in.set_yticks([])
    ax_in.set_title("Ma trận Ảnh X (5×5)\nDa sáng = 100 | Vết sắc tố = 20", fontsize=9.8, fontweight="bold")

    ax_k.imshow(ker, cmap="coolwarm", vmin=-1.5, vmax=1.5)
    for r in range(3):
        for c in range(3):
            ax_k.text(c, r, f"{ker[r, c]:+d}" if ker[r, c] != 0 else "0", ha="center", va="center",
                      fontsize=11, fontweight="bold")
    ax_k.set_xticks([]); ax_k.set_yticks([])
    ax_k.set_title("Bộ lọc W (3×3)", fontsize=9.8, fontweight="bold")

    ax_o.imshow(np.abs(out_mat), cmap="Reds", vmin=0, vmax=280)
    for r in range(3):
        for c in range(3):
            ax_o.text(c, r, str(out_mat[r, c]), ha="center", va="center", fontsize=10.5,
                      color="white" if abs(out_mat[r, c]) > 150 else "#1B2631", fontweight="bold")
    ax_o.set_xticks([]); ax_o.set_yticks([])
    ax_o.set_title("Bản đồ đặc trưng Y (3×3)", fontsize=9.8, fontweight="bold", color="#922B21")

    fig.text(0.405, 0.50, "∗", fontsize=22, fontweight="bold", ha="center", va="center", color="#2C3E50")
    fig.text(0.665, 0.50, "=", fontsize=20, fontweight="bold", ha="center", va="center", color="#2C3E50")
    fig.text(0.50, 0.06, "Nhân từng cặp rồi cộng: Vùng đồng màu (100−100) = 0 (tắt) | Đúng ranh giới da-vết = −240 (bật đỏ sáng!)",
             ha="center", va="center", fontsize=9.2, style="italic", color="#2C3E50")

    p = out_dir / "step1_conv2d.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def save_step2_silu_cbam(out_dir: Path) -> Path:
    fig = plt.figure(figsize=(10.5, 4.5), dpi=300, facecolor="white")
    fig.suptitle("Bước 2: Hàm kích hoạt SiLU & Mặt nạ Không gian CBAM (Loại bỏ lông, giữ vùng bệnh)",
                 fontsize=12.2, fontweight="bold", color="#922B21", y=0.96)

    ax1 = fig.add_axes([0.07, 0.18, 0.40, 0.66])
    ax2 = fig.add_axes([0.56, 0.16, 0.36, 0.68])

    xs = np.linspace(-4, 4, 250)
    ax1.plot(xs, np.maximum(0, xs), "--", color="#7F8C8D", lw=2.0, label="ReLU(x) = max(0, x) (gãy khúc)")
    ax1.plot(xs, xs / (1.0 + np.exp(-xs)), "-", color="#C0392B", lw=2.8, label="SiLU(x) = x · σ(x) (mượt)")
    ax1.axhline(0, color="#BDC3C7", lw=0.9)
    ax1.axvline(0, color="#BDC3C7", lw=0.9)
    ax1.set_title("So sánh đường cong SiLU vs ReLU", fontsize=10.2, fontweight="bold")
    ax1.set_xlabel("Đầu vào x", fontsize=9.2)
    ax1.set_ylabel("Đầu ra f(x)", fontsize=9.2)
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(alpha=0.3)

    yy, xx = np.mgrid[0:7, 0:7]
    mask = np.clip(np.exp(-((xx - 3.2) ** 2 + (yy - 3.0) ** 2) / 3.8) * 0.96, 0.03, 0.96)
    im = ax2.imshow(mask, cmap="inferno", vmin=0, vmax=1)
    for r in range(7):
        for c in range(7):
            ax2.text(c, r, f"{mask[r, c]:.2f}", ha="center", va="center", fontsize=8.0,
                     color="black" if mask[r, c] > 0.65 else "white", fontweight="bold")
    ax2.set_xticks([]); ax2.set_yticks([])
    ax2.set_title("Mặt nạ 2D CBAM M_s ∈ [0, 1] (7×7)", fontsize=10.2, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Trọng số tập trung", fontsize=8.5)

    fig.text(0.50, 0.05, "Phép nhân X ⊙ M_s: Ô góc/sợi lông (0.03–0.09) bị dìm tắt, ô vùng tổn thương (0.95) được giữ nguyên!",
             ha="center", va="center", fontsize=9.2, style="italic", color="#2C3E50")

    p = out_dir / "step2_silu_cbam.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def save_step3_dual_pooling(out_dir: Path) -> Path:
    fig = plt.figure(figsize=(10.5, 4.4), dpi=300, facecolor="white")
    fig.suptitle("Bước 3: Dual Pooling (Global Avg + Global Max) — Không bỏ sót đốm Melanoma nhỏ",
                 fontsize=12.2, fontweight="bold", color="#7E5109", y=0.96)

    feat4 = np.full((4, 4), 0.10)
    feat4[1, 2] = 0.95

    ax1 = fig.add_axes([0.07, 0.18, 0.30, 0.65])
    ax2 = fig.add_axes([0.52, 0.22, 0.42, 0.56])

    ax1.imshow(feat4, cmap="YlOrRd", vmin=0, vmax=1.0)
    for r in range(4):
        for c in range(4):
            ax1.text(c, r, f"{feat4[r, c]:.2f}", ha="center", va="center", fontsize=11,
                     color="white" if feat4[r, c] > 0.5 else "#1B2631", fontweight="bold")
    ax1.add_patch(Rectangle((1.5, 0.5), 1, 1, fill=False, edgecolor="#1B2631", lw=2.8))
    ax1.set_xticks([]); ax1.set_yticks([])
    ax1.set_title("Feature Map (4×4)\n15 ô nền = 0.10 | 1 đốm đen = 0.95", fontsize=9.8, fontweight="bold")

    vals = [float(feat4.mean()), float(feat4.max())]
    bars = ax2.barh(["Global AvgPool\n(Nền tổng thể — bị loãng!)", "Global MaxPool\n(Bắt trọn đốm bất thường!)"],
                    vals, color=["#3498DB", "#E74C3C"], height=0.48)
    ax2.set_xlim(0, 1.18)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.03, b.get_y() + b.get_height() / 2, f"{v:.2f}", va="center", fontsize=11, fontweight="bold")
    ax2.set_title("Kết quả Dual Pooling = Concat([0.15, 0.95])", fontsize=10.2, fontweight="bold", color="#7E5109")
    ax2.set_xlabel("Giá trị đặc trưng đầu ra", fontsize=9.2)
    ax2.grid(axis="x", alpha=0.3)

    fig.text(0.50, 0.05, "Chỉ dùng AvgPool làm loãng đốm 0.95 xuống 0.15; Dual Pooling nối cả hai → giữ đủ bức tranh tổng thể + điểm dị dạng!",
             ha="center", va="center", fontsize=9.0, style="italic", color="#2C3E50")

    p = out_dir / "step3_dual_pooling.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def save_step4_focal_loss(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300, facecolor="white")
    pt = np.linspace(0.05, 0.99, 300)
    ce = -np.log(pt)
    fl = -((1.0 - pt) ** 1.5) * np.log(pt)

    ax.plot(pt, ce, "--", color="#7F8C8D", lw=2.2, label="Cross-Entropy thông thường:  −log(p_t)")
    ax.plot(pt, fl, "-", color="#C0392B", lw=3.0, label="Focal Loss (γ = 1.5):  −(1 − p_t)^1.5 · log(p_t)")

    p_hard, l_hard = 0.12, -((1 - 0.12) ** 1.5) * np.log(0.12)
    p_easy, l_easy = 0.90, -((1 - 0.90) ** 1.5) * np.log(0.90)
    ax.scatter([p_hard, p_easy], [l_hard, l_easy], s=95, zorder=5, color=["#C0392B", "#1E8449"])

    ax.annotate(
        "Ca khó (Ung thư mel đoán sai, p_t = 0.12)\nHệ số (1−0.12)^1.5 = 0.825 → Phạt CỰC NẶNG!",
        xy=(p_hard, l_hard), xytext=(0.24, 2.25),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.8),
        fontsize=9.2, fontweight="bold", color="#922B21",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FDEDEC", ec="#C0392B"),
    )
    ax.annotate(
        "Ca dễ (Nốt ruồi nv đoán đúng, p_t = 0.90)\nHệ số (1−0.90)^1.5 = 0.0316 → Nén nhỏ 31 lần!",
        xy=(p_easy, l_easy), xytext=(0.45, 0.95),
        arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.8),
        fontsize=9.2, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.35", fc="#EAFAF1", ec="#1E8449"),
    )

    ax.set_title("Bước 4: Hàm mất mát Focal Loss — Bỏ qua ca dễ, dồn lực sửa ca ung thư khó",
                 fontsize=12.0, fontweight="bold", color="#922B21", pad=10)
    ax.set_xlabel("Xác suất mạng dự đoán cho lớp đúng (p_t)", fontsize=10)
    ax.set_ylabel("Giá trị phạt (Loss)", fontsize=10)
    ax.set_ylim(-0.08, 3.15)
    ax.legend(fontsize=9.2, loc="upper right")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    p = out_dir / "step4_focal_loss.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def save_step5_backprop_gd(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300, facecolor="white")
    w = np.linspace(-2.4, 2.4, 250)
    loss_curve = 0.45 * (w - 0.3) ** 2 + 0.35

    ax.plot(w, loss_curve, color="#2471A3", lw=3.0, label="Đường cong sai số Loss(W)")
    w_old = 1.85
    l_old = 0.45 * (w_old - 0.3) ** 2 + 0.35
    grad = 0.90 * (w_old - 0.3)
    w_new = w_old - 0.55 * grad
    l_new = 0.45 * (w_new - 0.3) ** 2 + 0.35

    wt = np.linspace(w_old - 0.65, w_old + 0.45, 50)
    ax.plot(wt, l_old + grad * (wt - w_old), "--", color="#E67E22", lw=2.2,
            label="Tiếp tuyến tại W_cũ (Đạo hàm ∂L/∂W > 0)")

    ax.scatter([w_old], [l_old], s=110, color="#C0392B", zorder=5)
    ax.scatter([w_new], [l_new], s=110, color="#1E8449", zorder=5)
    ax.scatter([0.3], [0.35], s=140, marker="*", color="#F1C40F", edgecolor="#B7950B", zorder=6,
               label="Đáy cực tiểu (Trọng số W tối ưu)")

    ax.annotate("", xy=(w_new + 0.04, l_new + 0.08), xytext=(w_old - 0.02, l_old + 0.08),
                arrowprops=dict(arrowstyle="->", color="#1E8449", lw=2.8, mutation_scale=18, connectionstyle="arc3,rad=0.25"))
    ax.text(1.15, 2.05, "Cập nhật AdamW:\nW_mới = W_cũ − lr · ∇W\n(Đi ngược chiều dốc để giảm Loss)",
            fontsize=9.2, fontweight="bold", color="#145A32", ha="center",
            bbox=dict(boxstyle="round,pad=0.35", fc="#EAFAF1", ec="#1E8449"))
    ax.text(w_old + 0.20, l_old - 0.25, "W_cũ\n(khởi tạo)", fontsize=9.0, ha="center", fontweight="bold", color="#922B21")
    ax.text(w_new - 0.12, l_new - 0.26, "W_mới\n(Loss giảm!)", fontsize=9.0, ha="center", fontweight="bold", color="#145A32")

    ax.set_title("Bước 5: Lan truyền ngược (Backprop) & Hạ dốc (Gradient Descent)",
                 fontsize=12.0, fontweight="bold", color="#1A5276", pad=10)
    ax.set_xlabel("Giá trị trọng số W trong ma trận", fontsize=10)
    ax.set_ylabel("Sai số Loss", fontsize=10)
    ax.set_ylim(0.0, 3.2)
    ax.legend(fontsize=8.8, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    p = out_dir / "step5_backprop_gd.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


def save_step6_lr_ema(out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9.8, 4.8), dpi=300, facecolor="white")
    epochs = np.arange(1, 91)
    lr = np.where(
        epochs <= 5,
        1e-3 * (epochs / 5.0),
        1e-6 + 0.5 * (1e-3 - 1e-6) * (1.0 + np.cos(np.pi * (epochs - 5) / 85.0)),
    )

    ax.plot(epochs, lr * 1000, color="#8E44AD", lw=2.8, label="Learning Rate (×10⁻³)")
    ax.axvspan(1, 5, color="#F5EEF8", alpha=0.9, label="Linear Warmup (Epoch 1–5)")
    ax.axvspan(68, 90, color="#EAFAF1", alpha=0.85, label="Mix Taper → 0 (Epoch 68–90)")

    rng = np.random.default_rng(42)
    base_curve = 0.65 * (1 - np.exp(-epochs / 18.0))
    raw_f1 = np.clip(base_curve + rng.normal(0, 0.032, size=len(epochs)), 0.1, 0.72)
    ema_f1 = np.zeros_like(raw_f1)
    ema_f1[0] = raw_f1[0]
    for i in range(1, len(epochs)):
        ema_f1[i] = 0.85 * ema_f1[i - 1] + 0.15 * raw_f1[i] + 0.002

    ax_r = ax.twinx()
    ax_r.plot(epochs, raw_f1, color="#ABB2B9", lw=1.5, alpha=0.95, label="Trọng số W thường (rung lắc)")
    ax_r.plot(epochs, ema_f1, color="#1E8449", lw=2.8, label="Trọng số W_EMA (mượt & ổn định)")
    ax_r.set_ylabel("Val Macro F1 (minh họa)", fontsize=9.8, color="#1E8449")
    ax_r.tick_params(axis="y", labelcolor="#1E8449")
    ax_r.set_ylim(0.05, 0.80)

    ax.set_title("Bước 6: Lịch Warmup–Cosine LR & Làm mượt trọng số bằng Model EMA (90 Epochs)",
                 fontsize=11.8, fontweight="bold", color="#6C3483", pad=10)
    ax.set_xlabel("Epoch", fontsize=10)
    ax.set_ylabel("Learning Rate (×10⁻³)", fontsize=9.8, color="#8E44AD")
    ax.tick_params(axis="y", labelcolor="#8E44AD")
    ax.grid(alpha=0.25)

    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=8.2, loc="lower right")
    plt.tight_layout()

    p = out_dir / "step6_lr_ema.png"
    fig.savefig(p, dpi=300, facecolor="white")
    plt.close(fig)
    return p


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "outputs" / "figures" / "math_steps"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in (
        save_step1_conv2d,
        save_step2_silu_cbam,
        save_step3_dual_pooling,
        save_step4_focal_loss,
        save_step5_backprop_gd,
        save_step6_lr_ema,
    ):
        saved = fn(out_dir)
        print(f"[SAVED] {saved}")
