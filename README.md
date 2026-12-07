# Skin Lesion Classification (8-Class ISIC) — Đồ án Học máy và Ứng dụng

> **Tuyên bố miễn trừ trách nhiệm y tế:** Hệ thống và các mô hình trong dự án này chỉ phục vụ mục đích nghiên cứu, học tập và minh họa học thuật; **không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu**.

## Cấu trúc thư mục

```text
Train_Model/
├── plan.md                 # Kế hoạch thực hiện chi tiết (7 giai đoạn, có Checkpoint)
├── memory.md               # Bộ nhớ tiến trình, quyết định đã chốt & nhật ký làm việc
├── requirements.txt        # Danh sách thư viện Python
├── data/
│   ├── raw/                # Dữ liệu/metadata gốc & dữ liệu thu thập ngoài
│   └── processed/          # File chia train/val/test chuẩn hóa & bảng đặc trưng đã encode
├── scripts/                # Script thu thập dữ liệu (ISIC API), lọc trùng, tiền xử lý
├── src/                    # Mã nguồn lõi (dataset, preprocess, models, losses, train, eval, gradcam)
├── notebooks/              # Notebook chạy trên Kaggle GPU (EDA, Train, Eval)
├── outputs/
│   ├── figures/            # Biểu đồ 300 DPI, bản đồ PCA/t-SNE/UMAP, Grad-CAM cho báo cáo
│   └── logs/               # Log huấn luyện & bảng kết quả thực nghiệm
└── app/                    # Ứng dụng Demo (Streamlit/Gradio)
```

## 8 lớp bệnh da liễu mục tiêu (Chuẩn ISIC)

| Mã lớp | Tên tiếng Anh | Tên tiếng Việt / Mô tả ngắn | Mức độ nguy hiểm |
| :--- | :--- | :--- | :--- |
| `nv` | Melanocytic nevi | Nốt ruồi sắc tố lành tính | Lành tính |
| `mel` | Melanoma | Ung thư hắc tố | **Ác tính (Rất nguy hiểm)** |
| `bkl` | Benign keratosis-like lesions | Dày sừng lành tính | Lành tính |
| `bcc` | Basal cell carcinoma | Ung thư biểu mô tế bào đáy | **Ác tính** |
| `akiec` | Actinic keratoses / Intraepithelial carcinoma | Dày sừng quang hóa / tiền ung thư | **Tiền ung thư / Ác tính** |
| `scc` | Squamous cell carcinoma *(mở rộng)* | Ung thư biểu mô tế bào vảy | **Ác tính** |
| `vasc` | Vascular lesions | Tổn thương mạch máu | Lành tính |
| `df` | Dermatofibroma | U xơ bì lành tính | Lành tính |

