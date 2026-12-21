"""Stage 6 — Pro Interactive Streamlit Demo: Simultaneous 4-Model Comparison + Consensus + Grad-CAM.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_FULL_NAMES, CLASSES, HIGH_RISK_CLASSES, IMG_SIZE
from src.data.image_preprocess import DermatologyPreprocessor, get_val_test_transforms
from src.evaluation.gradcam_vis import GradCAMExplainer, overlay_gradcam_on_image
from src.models.architectures import build_model, count_parameters


CLASS_VI_DESC = {
    "akiec": "Dày sừng quang hóa / Tiền ung thư",
    "bcc": "Ung thư biểu mô tế bào đáy (Ác tính)",
    "bkl": "Dày sừng lành tính",
    "df": "U xơ bì lành tính",
    "mel": "Ung thư hắc tố Melanoma (Ác tính nguy hiểm)",
    "nv": "Nốt ruồi sắc tố lành tính",
    "scc": "Ung thư biểu mô tế bào vảy (Ác tính)",
    "vasc": "Tổn thương mạch máu lành tính",
}

MODEL_REGISTRY = [
    {
        "key": "dermdense_cbam_dual",
        "title": "DermDense-CBAM-Dual (Đề xuất)",
        "exp_dir": "exp03_dermdense_cbam_dual_focal",
        "kwargs": {"use_cbam": True, "use_dual_pool": True},
    },
    {
        "key": "efficientnet_b0_ca",
        "title": "EfficientNet-B0 + CA (Nhẹ Demo)",
        "exp_dir": "exp04_efficientnet_b0_ca_focal",
        "kwargs": {"use_coord_attn": True, "use_dual_pool": True},
    },
    {
        "key": "resnet34_cbam",
        "title": "ResNet-34 + CBAM (Custom ResNet)",
        "exp_dir": "exp02_resnet34_cbam_dual_focal",
        "kwargs": {"use_cbam": True, "use_dual_pool": True},
    },
    {
        "key": "mobilenetv3_large_ca",
        "title": "MobileNetV3-Large + CA (Siêu nhẹ)",
        "exp_dir": "exp01_mobilenetv3_large_ca_focal",
        "kwargs": {"use_coord_attn": True, "use_dual_pool": True},
    },
]

st.set_page_config(
    page_title="Hệ thống Nhận diện 8 Bệnh Về Da (4 Mô hình + Grad-CAM)",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Hệ Thống Nhận Diện & So Sánh 4 Mô Hình Bệnh Về Da (8 Lớp ISIC)")
st.warning(
    "**Tuyên bố miễn trừ trách nhiệm y tế:** Ứng dụng này chỉ phục vụ mục đích "
    "**nghiên cứu khoa học và báo cáo học phần** *Học máy và ứng dụng*. "
    "Kết quả dự đoán **không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu**."
)


@st.cache_resource
def load_all_available_models() -> Tuple[Dict[str, torch.nn.Module], Dict[str, int], torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded: Dict[str, torch.nn.Module] = {}
    params_map: Dict[str, int] = {}

    for item in MODEL_REGISTRY:
        ckpt_path = PROJECT_ROOT / "outputs" / "logs" / item["exp_dir"] / "best_model.pt"
        if not ckpt_path.exists():
            continue
        model = build_model(item["key"], num_classes=len(CLASSES), pretrained=False, **item["kwargs"])
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
        model.to(device).eval()
        loaded[item["key"]] = model
        params_map[item["key"]] = count_parameters(model)["total_params"]

    return loaded, params_map, device


def predict_one_model(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    use_tta: bool = False,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)
        if use_tta:
            p_h = torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
            p_v = torch.softmax(model(torch.flip(tensor, dims=[2])), dim=1)
            probs = (probs + p_h + p_v) / 3.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return probs[0].cpu().numpy(), elapsed_ms


loaded_models, params_map, device = load_all_available_models()

# Sidebar controls
st.sidebar.header("⚙️ Cấu hình Suy luận & Tiền xử lý")
st.sidebar.success(f"Đã nạp: **{len(loaded_models)}/4 mô hình** ({device.type.upper()})")
use_tta = st.sidebar.toggle("Bật TTA (Test-Time Augmentation 3-view)", value=True)
use_border_crop = st.sidebar.checkbox("Cắt viền đen kính soi da (Border Crop)", value=True)
use_color_constancy = st.sidebar.checkbox("Chuẩn hóa màu (Shades of Gray)", value=True)
use_hair_removal = st.sidebar.checkbox("Khử nhiễu lông (DullRazor)", value=False)
cam_alpha = st.sidebar.slider("Độ đậm bản đồ nhiệt Grad-CAM", 0.2, 0.7, 0.45, 0.05)

tab_demo, tab_bench = st.tabs(["🔬 Dự đoán & So sánh đồng thời 4 Mô hình", "📊 Tổng quan Benchmark"])

with tab_demo:
    col_in, col_sample = st.columns([2, 1])
    with col_in:
        uploaded = st.file_uploader(
            "Tải lên ảnh tổn thương da (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"]
        )
    with col_sample:
        sample_dir = PROJECT_ROOT / "outputs" / "demo_samples" / "images"
        sample_files = sorted(sample_dir.glob("*.jpg")) if sample_dir.exists() else []
        sample_choice = st.selectbox(
            "Hoặc chọn nhanh ảnh soi da mẫu:",
            options=["(Không chọn)"] + [p.name for p in sample_files],
        )

    pil_img = None
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
    elif sample_choice != "(Không chọn)":
        pil_img = Image.open(sample_dir / sample_choice).convert("RGB")

    if pil_img is not None and loaded_models:
        rgb_raw = np.array(pil_img)
        preprocessor = DermatologyPreprocessor(
            use_border_crop=use_border_crop,
            use_hair_removal=use_hair_removal,
            use_color_constancy=use_color_constancy,
        )
        rgb_proc = preprocessor(rgb_raw)
        rgb_disp = cv2.resize(rgb_proc, (IMG_SIZE, IMG_SIZE))
        tensor = get_val_test_transforms(IMG_SIZE)(image=rgb_proc)["image"].unsqueeze(0).to(device)

        # Run all loaded models simultaneously
        results: List[Dict[str, object]] = []
        all_probs_stack = []
        for item in MODEL_REGISTRY:
            k = item["key"]
            if k not in loaded_models:
                continue
            probs, ms = predict_one_model(loaded_models[k], tensor, use_tta=use_tta)
            all_probs_stack.append(probs)
            top1_idx = int(np.argmax(probs))
            results.append(
                {
                    "key": k,
                    "title": item["title"],
                    "probs": probs,
                    "top1_cls": CLASSES[top1_idx],
                    "top1_conf": float(probs[top1_idx]),
                    "ms": ms,
                    "params_m": params_map[k] / 1e6,
                }
            )

        # Consensus block (Soft-Voting Ensemble + Majority Vote)
        avg_probs = np.mean(all_probs_stack, axis=0)
        ens_idx = int(np.argmax(avg_probs))
        ens_cls = CLASSES[ens_idx]
        ens_conf = float(avg_probs[ens_idx])
        votes = Counter(r["top1_cls"] for r in results)
        agree_cnt = votes[ens_cls]
        any_high_risk = any(r["top1_cls"] in HIGH_RISK_CLASSES for r in results)

        st.subheader("1. Kết quả Đồng thuận (Consensus — 4 Mô hình) & Trực quan hóa Grad-CAM")
        if any_high_risk:
            st.error(
                f"⚠️ **CẢNH BÁO NGUY CƠ CAO:** Đồng thuận Ensemble dự đoán **{ens_cls.upper()} — "
                f"{CLASS_FULL_NAMES[ens_cls]}** ({ens_conf*100:.1f}%, {agree_cnt}/{len(results)} mô hình đồng nhất). "
                "Có mô hình phát hiện dấu hiệu nhóm ác tính/tiền ung thư — khuyến nghị thăm khám bác sĩ da liễu."
            )
        else:
            st.success(
                f"✅ **ĐỒNG THUẬN NHÓM LÀNH TÍNH (THAM KHẢO):** **{ens_cls.upper()} — "
                f"{CLASS_FULL_NAMES[ens_cls]}** ({ens_conf*100:.1f}%, {agree_cnt}/{len(results)} mô hình đồng nhất)."
            )

        # Grad-CAM comparison: Top 2 loaded custom models side-by-side
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.image(rgb_raw, caption="Ảnh gốc đầu vào", use_container_width=True)
        with c2:
            st.image(rgb_disp, caption="Ảnh sau tiền xử lý (224×224)", use_container_width=True)
        with c3:
            cam_k1 = (
                "resnet34_cbam"
                if "resnet34_cbam" in loaded_models
                else results[-1]["key"]
            )
            exp_a = GradCAMExplainer(loaded_models[cam_k1])
            try:
                cam_a, _, _, _ = exp_a.generate(tensor)
            finally:
                exp_a.remove_hooks()
            st.image(
                overlay_gradcam_on_image(rgb_disp, cam_a, alpha=cam_alpha),
                caption=f"Grad-CAM: {cam_k1}",
                use_container_width=True,
            )
        with c4:
            best_k = "dermdense_cbam_dual" if "dermdense_cbam_dual" in loaded_models else results[0]["key"]
            exp_c = GradCAMExplainer(loaded_models[best_k])
            try:
                cam_c, _, _, _ = exp_c.generate(tensor)
            finally:
                exp_c.remove_hooks()
            st.image(
                overlay_gradcam_on_image(rgb_disp, cam_c, alpha=cam_alpha),
                caption=f"Grad-CAM: {best_k} (Đề xuất)",
                use_container_width=True,
            )

        st.divider()
        st.subheader("2. Chi tiết Dự đoán Song song (Top-3 Softmax của từng Mô hình)")
        cols = st.columns(len(results))
        for col, res in zip(cols, results):
            with col:
                risk_tag = "🔴 Nguy cơ cao" if res["top1_cls"] in HIGH_RISK_CLASSES else "🟢 Lành tính"
                st.markdown(f"#### {res['title']}")
                st.caption(f"{res['params_m']:.2f}M params | {res['ms']:.1f} ms | {risk_tag}")
                probs = res["probs"]
                top3 = np.argsort(probs)[::-1][:3]
                for rank, idx in enumerate(top3, start=1):
                    c_code = CLASSES[idx]
                    p_val = float(probs[idx])
                    st.markdown(f"**#{rank} `{c_code.upper()}`** — {p_val*100:.1f}% *({CLASS_VI_DESC[c_code]})*")
                    st.progress(min(max(p_val, 0.0), 1.0))

        st.subheader("3. Bảng So sánh Trực tiếp 4 Mô hình trên Ảnh Hiện tại")
        tbl_rows = [
            {
                "Mô hình": r["title"],
                "Dự đoán Top-1": f"{r['top1_cls'].upper()} ({CLASS_FULL_NAMES[r['top1_cls']]})",
                "Nhóm nguy cơ": "Ác tính / Tiền ung thư" if r["top1_cls"] in HIGH_RISK_CLASSES else "Lành tính",
                "Độ tự tin (%)": round(r["top1_conf"] * 100.0, 2),
                "Thời gian (ms)": round(r["ms"], 1),
                "Tham số (M)": round(r["params_m"], 2),
            }
            for r in results
        ]
        st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)

with tab_bench:
    st.subheader("📊 Bảng So sánh Thực nghiệm Chính thức trên Tập Test (100% Train From Scratch)")
    comp_csv = PROJECT_ROOT / "outputs" / "logs" / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        if "Model" in comp_df.columns:
            comp_df = comp_df[~comp_df["Model"].astype(str).str.contains("baseline", case=False, na=False)]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    tta_csv = PROJECT_ROOT / "outputs" / "logs" / "tta_and_ensemble_comparison.csv"
    if tta_csv.exists():
        st.subheader("Đánh giá Single-view vs 4-view TTA & Soft-Voting Ensemble")
        tta_df = pd.read_csv(tta_csv)
        if "Model" in tta_df.columns:
            tta_df = tta_df[~tta_df["Model"].astype(str).str.contains("baseline", case=False, na=False)]
        st.dataframe(tta_df, use_container_width=True, hide_index=True)
    bar_fig = PROJECT_ROOT / "outputs" / "figures" / "eval" / "model_before_after_bar_comparison.png"
    if bar_fig.exists():
        st.image(str(bar_fig), caption="So sánh hiệu năng các kiến trúc Custom (100% Train From Scratch)", use_container_width=True)
