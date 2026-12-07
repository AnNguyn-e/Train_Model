"""Generate publication-quality Before-vs-After Custom Model comparison chart (300 DPI).

Reads `outputs/logs/model_comparison.csv` and plots side-by-side metrics comparing
the unmodified Baseline (`ResNet-34 Baseline`) against the custom architectures
(all trained 100% from scratch on the exact same 70/15/15 split & seed).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

PRETTY_NAMES = {
    "resnet34_baseline": "ResNet-34 Gốc\n(Baseline, 21.3M)",
    "resnet34_cbam": "ResNet-34 Custom\n(+CBAM+DualPool, 21.6M)",
    "dermdense_cbam_dual": "DermDense-CBAM-Dual\n(Đề xuất, 8.1M)",
    "efficientnet_b0_ca": "EfficientNet-B0 + CA\n(Nhẹ Demo, 5.2M)",
}


def plot_comparison(csv_path: Path, save_path: Path) -> None:
    df = pd.read_csv(csv_path)
    df["Display"] = df["Model"].map(lambda m: PRETTY_NAMES.get(m, m))

    metrics = [
        ("Val_MacroF1", "Val Macro F1"),
        ("Test_Acc", "Test Accuracy"),
        ("Test_MacroR", "Test Macro Recall"),
        ("Test_MacroF1", "Test Macro F1"),
        ("Test_AUC", "Test Macro AUC"),
        ("Rec_scc", "Recall SCC (Mở rộng)"),
    ]

    melted_rows = []
    for _, row in df.iterrows():
        for col, label in metrics:
            if col in df.columns:
                melted_rows.append(
                    {"Model": row["Display"], "Metric": label, "Score": float(row[col])}
                )
    plot_df = pd.DataFrame(melted_rows)

    fig, ax = plt.subplots(figsize=(13.5, 6))
    sns.barplot(
        data=plot_df,
        x="Metric",
        y="Score",
        hue="Model",
        palette=["#6c757d", "#1f77b4", "#2ca02c", "#ff7f0e"],
        ax=ax,
    )
    ax.set_ylim(0.0, 1.05)
    ax.set_title(
        "So sánh Hiệu năng: Mô hình Gốc vs Các Mô hình Biến đổi (100% Train From Scratch)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(title="Kiến trúc mô hình", bbox_to_anchor=(1.01, 1), loc="upper left")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=7.5, rotation=90)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] Before-vs-After comparison chart -> {save_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    plot_comparison(
        csv_path=root / "outputs" / "logs" / "model_comparison.csv",
        save_path=root / "outputs" / "figures" / "eval" / "model_before_after_bar_comparison.png",
    )

