"""Stage 6 — Interactive Streamlit Demo for 8-Class ISIC Skin Lesion Classification + Grad-CAM.

Run locally after placing trained checkpoint `.pt` in `outputs/logs/<exp>/best_model.pt`:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLASS_FULL_NAMES, CLASSES, HIGH_RISK_CLASSES, IMG_SIZE
from src.data.image_preprocess import DermatologyPreprocessor, get_val_test_transforms
from src.evaluation.gradcam_vis import GradCAMExplainer, overlay_gradcam_on_image
from src.models.architectures import build_model


CLASS_VI_DESC = {
    "akiec": "Dày sừng quang hóa / Tiền ung thư (Cần khám bác sĩ da liễu)",
    "bcc": "Ung thư biểu mô tế bào đáy (Ác tính — Cần khám chuyên khoa)",
    "bkl": "Dày sừng lành tính (Lành tính)",
    "df": "U xơ bì lành tính (Lành tính)",
    "mel": "Ung thư hắc tố Melanoma (Ác tính nguy hiểm — Khám ngay)",
    "nv": "Nốt ruồi sắc tố lành tính (Lành tính)",
    "scc": "Ung thư biểu mô tế bào vảy (Ác tính — Cần khám chuyên khoa)",
    "vasc": "Tổn thương mạch máu lành tính (Lành tính)",
}


st.set_page_config(
    page_title="Skin Lesion AI Assistant (8-Class ISIC + Grad-CAM)",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Hệ Thống Nhận Diện Bệnh Về Da (8 Lớp Chuẩn ISIC + Grad-CAM)")
st.warning(
    "**Tuyên bố miễn trừ trách nhiệm y tế:** Ứng dụng này chỉ phục vụ mục đích "
    "**nghiên cứu và báo cáo học thuật** môn *Học máy và ứng dụng*. Kết quả dự đoán "
    "**không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu**."
)


@st.cache_resource
def load_model_cached(model_name: str, ckpt_path_str: str) -> tuple[torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, num_classes=len(CLASSES), pretrained=False)
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state, strict=False)
    model.to(device).eval()
    return model, device


# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
st.sidebar.header("⚙️ Cấu hình Mô hình & Tiền xử lý")
model_name = st.sidebar.selectbox(
    "Chọn kiến trúc mô hình",
    options=["dermdense_cbam_dual", "resnet34_cbam", "efficientnet_b0_ca", "resnet34_baseline"],
    index=0,
)
ckpt_path_input = st.sidebar.text_input(
    "Đường dẫn file trọng số (.pt)",
    value=str(PROJECT_ROOT / "outputs" / "logs" / "exp03_dermdense_cbam_dual_focal" / "best_model.pt"),
)
use_border_crop = st.sidebar.checkbox("Cắt viền đen kính soi da (Border Crop)", value=True)
use_color_constancy = st.sidebar.checkbox("Chuẩn hóa màu (Shades of Gray)", value=True)
use_hair_removal = st.sidebar.checkbox("Khử nhiễu lông (DullRazor)", value=False)
cam_alpha = st.sidebar.slider("Độ đậm bản đồ nhiệt Grad-CAM", 0.2, 0.7, 0.45, 0.05)

ckpt_exists = Path(ckpt_path_input).exists()
if not ckpt_exists:
    st.sidebar.info(
        "Chưa tìm thấy file `.pt` tại đường dẫn trên. Hãy tải `best_model.pt` "
        "sau khi train trên Kaggle về đặt đúng đường dẫn để chạy dự đoán thực tế."
    )

# ---------------------------------------------------------------------------
# Main Upload & Inference Area
# ---------------------------------------------------------------------------
uploaded = st.file_uploader("Tải lên ảnh vùng tổn thương da (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    pil_img = Image.open(uploaded).convert("RGB")
    rgb_raw = np.array(pil_img)

    preprocessor = DermatologyPreprocessor(
        use_border_crop=use_border_crop,
        use_hair_removal=use_hair_removal,
        use_color_constancy=use_color_constancy,
    )
    rgb_proc = preprocessor(rgb_raw)
    rgb_disp = cv2.resize(rgb_proc, (IMG_SIZE, IMG_SIZE))

    if ckpt_exists:
        model, device = load_model_cached(model_name, ckpt_path_input)
        transforms = get_val_test_transforms(img_size=IMG_SIZE)
        tensor = transforms(image=rgb_proc)["image"].unsqueeze(0).to(device)

        explainer = GradCAMExplainer(model)
        try:
            cam_map, pred_idx, pred_conf, probs = explainer.generate(tensor)
        finally:
            explainer.remove_hooks()

        gradcam_vis = overlay_gradcam_on_image(rgb_disp, cam_map, alpha=cam_alpha)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(rgb_raw, caption="1. Ảnh gốc tải lên", use_container_width=True)
        with col2:
            st.image(rgb_disp, caption="2. Ảnh sau tiền xử lý (224×224)", use_container_width=True)
        with col3:
            st.image(gradcam_vis, caption="3. Bản đồ nhiệt Grad-CAM (Vùng mô hình chú ý)", use_container_width=True)

        st.divider()
        st.subheader("📊 Kết quả Dự đoán (Top-3 lớp có xác suất cao nhất)")

        top3_idx = np.argsort(probs)[::-1][:3]
        top1_cls = CLASSES[top3_idx[0]]
        if top1_cls in HIGH_RISK_CLASSES:
            st.error(
                f"⚠️ **Cảnh báo nhóm nguy cơ cao:** Mô hình dự đoán cao nhất là **{top1_cls.upper()} — "
                f"{CLASS_FULL_NAMES[top1_cls]}** ({probs[top3_idx[0]]*100:.1f}%). "
                "Khuyến nghị thăm khám bác sĩ chuyên khoa da liễu để kiểm tra chính xác."
            )
        else:
            st.success(
                f"✅ **Nhóm lành tính (tham khảo):** Mô hình dự đoán cao nhất là **{top1_cls.upper()} — "
                f"{CLASS_FULL_NAMES[top1_cls]}** ({probs[top3_idx[0]]*100:.1f}%)."
            )

        for rank, idx in enumerate(top3_idx, start=1):
            cls_code = CLASSES[idx]
            prob_val = float(probs[idx])
            st.markdown(
                f"**#{rank}. `{cls_code.upper()}` — {CLASS_FULL_NAMES[cls_code]}** "
                f"({prob_val*100:.2f}%) — *{CLASS_VI_DESC[cls_code]}*"
            )
            st.progress(min(max(prob_val, 0.0), 1.0))
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.image(rgb_raw, caption="Ảnh gốc tải lên", use_container_width=True)
        with col2:
            st.image(rgb_disp, caption="Ảnh sau tiền xử lý (224×224)", use_container_width=True)
        st.info("Cần file trọng số `.pt` đã huấn luyện trên Kaggle để hiển thị xác suất dự đoán và bản đồ nhiệt Grad-CAM.")

