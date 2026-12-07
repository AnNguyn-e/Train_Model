# 🩺 Nhận Diện 8 Loại Bệnh Về Da Chuẩn ISIC (Custom CNN + Attention + Grad-CAM)

> **Đồ án môn học:** Học máy và Ứng dụng  
> **Chế độ huấn luyện:** **100% Train From Scratch** (`pretrained=False`, không fine-tune) trên Kaggle GPU P100  
> **Quy mô dữ liệu:** **29,016 ảnh soi da sạch** (mở rộng từ 7 lớp HAM10000 lên 8 lớp chuẩn ISIC)  
> **Tuyên bố miễn trừ trách nhiệm y tế:** Hệ thống, mô hình học sâu và ứng dụng Demo trong dự án này **chỉ phục vụ mục đích nghiên cứu khoa học và học tập**, **không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu**.

---

## 1. Giới thiệu Đề tài & Thách thức Bài toán

Ung thư da — đặc biệt là **Ung thư hắc tố (`mel`)**, **Ung thư biểu mô tế bào đáy (`bcc`)** và **Ung thư biểu mô tế bào vảy (`scc`)** — có tỷ lệ chữa khỏi rất cao nếu được phát hiện sớm. Tuy nhiên, bài toán phân loại tổn thương da bằng thị giác máy tính đối mặt với **4 thách thức lớn**:

1. **Đặc trưng vi mô rất giống nhau:** Đường viền, sắc tố và vân da giữa tổn thương lành tính (`nv`, `bkl`) và ác tính (`mel`, `scc`) có mức độ chồng lấn cao.
2. **Nhiễu nền phức tạp:** Ảnh kính soi da (dermoscopic) thường dính lông, bọt khí, thước đo, mực đánh dấu và viền đen tròn.
3. **Mất cân bằng lớp nghiêm trọng:** Trong HAM10000 gốc, lớp lành tính `nv` chiếm tới **~67%**, trong khi các lớp hiếm như `df` (~1.1%) và `vasc` (~1.4%) rất ít, khiến mô hình chuẩn dễ bỏ sót ung thư (Recall thấp).
4. **Nguy cơ rò rỉ dữ liệu (Data Leakage):** Nhiều ảnh chụp cùng một tổn thương (`lesion_id`). Nếu chia ngẫu nhiên hoặc tăng cường dữ liệu trước khi chia, ảnh cùng tổn thương sẽ rơi vào cả Train và Test, tạo ra độ chính xác cao giả tạo.

---

## 2. Danh sách 8 Lớp Bệnh Mục tiêu (Chuẩn ISIC)

| Mã lớp | Tên tiếng Anh | Tên tiếng Việt / Mô tả | Nhóm nguy cơ | HAM10000 gốc | **Tổng sau mở rộng** |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `akiec` | Actinic keratoses / Bowen's disease | Dày sừng quang hóa / Tiền ung thư | **Tiền ung thư / Ác tính** | 327 | **1,661** *(×5.1)* |
| `bcc` | Basal cell carcinoma | Ung thư biểu mô tế bào đáy | **Ác tính** | 514 | **4,298** *(×8.4)* |
| `bkl` | Benign keratosis-like lesions | Dày sừng lành tính | Lành tính | 1,098 | **2,607** |
| `df` | Dermatofibroma | U xơ bì lành tính | Lành tính | 115 | **672** *(×5.8)* |
| `mel` | Melanoma | Ung thư hắc tố | **Ác tính (Rất nguy hiểm)** | 1,111 | **5,166** *(×4.6)* |
| `nv` | Melanocytic nevi | Nốt ruồi sắc tố lành tính | Lành tính | 6,689 | **12,833** |
| `scc` | Squamous cell carcinoma *(mở rộng)* | Ung thư biểu mô tế bào vảy | **Ác tính** | 0 | **1,196** *(lớp mới)* |
| `vasc` | Vascular lesions | Tổn thương mạch máu | Lành tính | 142 | **583** *(×4.1)* |
| **Tổng** | — | — | — | **10,015** | **29,016** |

---

## 3. Hướng Làm & Quy trình Thực hiện (End-to-End Pipeline)

```mermaid
flowchart LR
    S1["1. Thu thập đa nguồn\nHAM10000 + ISIC 2019\n+ ISIC API v2 (pHash dedup)"] --> S2["2. Chống Leakage & Feature Eng.\nSplit 70/15/15 theo lesion_id\nUV/Age + ABCD + Encode + PCA/t-SNE/UMAP"]
    S2 --> S3["3. Tiền xử lý ảnh da liễu\nBorder Crop + Shades of Gray\nPre-cache 256x256 + Train-only Aug."]
    S3 --> S4["4. Train From Scratch (65 ep)\nSo sánh công bằng 4 mô hình\nCBAM / CA + DualPool + Focal Loss"]
    S4 --> S5["5. Đánh giá & Giải thích\nMacro F1, Recall, ROC-AUC\nError Analysis + Grad-CAM + UMAP"]
    S5 --> S6["6. Demo Ứng dụng\nStreamlit Web App\nTop-3 + Grad-CAM"]
```

### Chi tiết từng bước trong hướng làm

1. **Thu thập & Mở rộng dữ liệu hợp pháp (`src/data/isic_api_crawler.py`, `src/data/merge_and_dedup.py`):**
   - Hợp nhất 3 nguồn học thuật đã ẩn danh (`CC-0` / `CC-BY-NC`): **HAM10000** (`10,015`), **ISIC 2019** (`14,313` không trùng), và **tự viết script gọi ISIC Archive REST API v2** (`4,943` ảnh `image_type="dermoscopic"`).
   - Kiểm tra tính toàn vẹn ảnh (`PIL.Image.verify()`) và lọc trùng nội dung ảnh bằng **Perceptual Hash (`pHash`)** (loại bỏ `255` ảnh trùng lặp).
2. **Chia tập chống Data Leakage (`src/data/splitter.py`):**
   - Sử dụng **`StratifiedGroupKFold` (20 folds)** nhóm theo **`lesion_id`** để chia **70.2% Train (`20,366`) / 14.9% Val (`4,316`) / 14.9% Test (`4,334`)** **TRƯỚC** mọi bước encode, scale hay tăng cường dữ liệu.
   - Kiểm chứng tự động `verify_no_leakage()`: **`0` trùng lặp `lesion_id` và `image_id`** giữa 3 tập.
3. **Custom dữ liệu, Biến ngoại sinh, Encode & Giảm chiều (`src/data/feature_engineering.py`, `src/visualization/eda_plots.py`):**
   - Thêm biến ngoại sinh y khoa: **`uv_exposure_risk`** (phơi nhiễm tia UV theo vùng giải phẫu) và **`age_risk_group`**.
   - Rút trích **15 đặc trưng lâm sàng ABCD** (Asymmetry, Border irregularity, màu sắc CIELAB/HSV, vân da Laplacian, tỷ lệ sắc tố tối).
   - **Encode & Scale không rò rỉ** (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`, chỉ `fit` trên Train).
   - Trực quan hóa 300 DPI: EDA phân bố lớp, tuổi, Heatmap vị trí cơ thể × bệnh, UV, và **giảm chiều PCA (Scree + 2D), t-SNE 2D, UMAP 2D** kiểm tra Domain Shift.
4. **Tiền xử lý ảnh da liễu & Tối ưu tốc độ (`src/data/image_preprocess.py`):**
   - **Border Crop** (cắt viền đen kính soi da) + **Shades of Gray Color Constancy** (chuẩn hóa ánh sáng giữa 3 nguồn) + **DullRazor** khử lông (tùy chọn bật/tắt kèm ảnh so sánh Trước/Sau).
   - **Pre-cache `256×256` 1 lần duy nhất** trước khi train giúp tăng tốc gấp ~20–30× trên Kaggle GPU.
   - **Data Augmentation (Albumentations) chỉ áp dụng cho tập Train** (`HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Affine`, `RandomBrightnessContrast`, `HueSaturationValue`, `CoarseDropout`).
5. **Thiết kế 4 Mô hình & Huấn luyện 100% From Scratch (`src/models/`, `src/losses/`, `src/engine/`):**
   - Cả 4 mô hình chạy trên **cùng tập dữ liệu, cùng split `70/15/15`, cùng `IMG_SIZE=224`, cùng `seed=42`, cùng `65 epochs`, `pretrained=False`, `warmup_epochs=0`**, lưu checkpoint tốt nhất theo **Validation Macro F1-score**:
     - **`resnet34_baseline` (Mô hình gốc):** `ResNet-34` nguyên bản + Cross-Entropy.
     - **`resnet34_cbam` (Biến đổi 1-đối-1 trên ResNet-34):** Chèn **Multi-stage CBAM** (`layer2/3/4`) + **Dual Pooling** (`Avg ‖ Max`) + **Custom Classifier Head** (`BN → Dropout(0.25) → Linear → SiLU → BN → Dropout → Linear`) + **Class-Weighted Focal Loss** (`gamma=1.5`, *Effective Number* `beta=0.99`).
     - **`dermdense_cbam_dual` (Mô hình đề xuất chủ lực):** `DenseNet-121` + **CBAM** + **Dual Pooling** + **Custom Head** + **Focal Loss**.
     - **`efficientnet_b0_ca` (Mô hình nhẹ cho Demo):** `EfficientNet-B0` + **Coordinate Attention** + **Dual Pooling** + **Custom Head** + **Focal Loss**.
6. **Đánh giá chuyên sâu, Grad-CAM & Demo (`src/evaluation/`, `app/streamlit_app.py`):**
   - Xuất Learning Curves, Confusion Matrix, ROC-AUC 8 lớp, Classification Report y khoa, Error Analysis, **so sánh Grad-CAM (`Baseline` vs `Custom`)**, **UMAP 2D sau huấn luyện**, và đóng gói **Streamlit Demo Web**.

---

## 4. Kết quả Thực nghiệm Chính (Version 10 — 100% Train From Scratch, 65 Epochs, P100)

| Mô hình | Params | Best Epoch | Val Macro F1 | Test Acc | Test Macro Recall | Test Macro F1 | Test Macro AUC | Recall `mel` | Recall `bcc` | Recall `scc` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet34_baseline` *(Gốc, CE)* | 21.29M | 50 | 0.6156 | 0.6687 | 0.5575 | 0.5759 | 0.9024 | 0.4730 | 0.6557 | 0.3194 |
| `resnet34_cbam` *(Custom ResNet)* | 21.59M | 46 | 0.6070 | 0.6701 | 0.5504 | 0.5702 | 0.9144 | **0.4987** | 0.6495 | 0.3194 |
| **`dermdense_cbam_dual`** *(Đề xuất)* | **8.14M** | 52 | 0.6255 | **0.6914** | **0.5872** | **0.6027** | **0.9206** | 0.4838 | 0.6964 | **0.3927** |
| **`efficientnet_b0_ca`** *(Nhẹ 20MB)* | **5.16M** | 54 | **0.6273** | 0.6798 | 0.5762 | 0.5907 | 0.9108 | 0.4596 | **0.7277** | 0.3194 |

- **`DermDense-CBAM-Dual`** (nhẹ hơn Baseline **2.6 lần**) thắng toàn diện trên mọi chỉ số chính: **Test Acc `+2.27%`**, **Macro F1 `+2.68%`**, **Macro Recall `+2.97%`**, **Macro AUC `+1.82%`**, và **Recall `scc` `+7.33%`**.
- **`EfficientNet-B0 + Coordinate Attention`** (chỉ 5.16M, nhẹ hơn Baseline **4.1 lần**) vẫn vượt Baseline trên toàn bộ chỉ số tổng thể (**Val Macro F1 `0.6273`**, Recall `bcc` **`72.77%`**).
- **`ResNet-34 + CBAM`** nâng **Test AUC `+1.20%`** và đạt **Recall Melanoma (`mel`) cao nhất (`49.87%`)**.

---

## 5. Cấu trúc Thư mục Dự án

```text
Train_Model/
├── README.md                                  # Mô tả tổng quan đề tài, hướng làm & hướng dẫn chạy
├── plan.md                                    # Kế hoạch thực hiện chi tiết 7 giai đoạn (có Checkpoint)
├── memory.md                                  # Bộ nhớ tiến trình, quyết định đã chốt & Experiment Tracker
├── requirements.txt                           # Danh sách thư viện Python
├── docs/
│   ├── report_draft.md                        # Bản nháp Báo cáo cuối kỳ (5 chương, đã điền số liệu thật)
│   └── slide_outline.md                       # Dàn ý 15 Slide thuyết trình + Kịch bản Demo + 5 câu phản biện
├── src/
│   ├── config.py                              # Cấu hình tập trung (8 lớp, ISIC API queries, UV map, seed)
│   ├── data/
│   │   ├── isic_api_crawler.py                # Thu thập ảnh & metadata từ ISIC Archive REST API v2
│   │   ├── merge_and_dedup.py                 # Gộp HAM10000 + ISIC API + ISIC 2019 & lọc trùng pHash
│   │   ├── splitter.py                        # Chia 70/15/15 theo lesion_id chống Data Leakage
│   │   ├── feature_engineering.py             # Biến ngoại sinh (UV/Age), 15 đặc trưng ABCD & TabularEncoder
│   │   ├── image_preprocess.py                # Border Crop, DullRazor, Shades of Gray, Pre-cache & Albumentations
│   │   └── dataset.py                         # PyTorch Dataset & DataLoader factory
│   ├── models/
│   │   ├── attention.py                       # CBAM, CoordinateAttention, DualPooling2d, CustomClassifierHead
│   │   └── architectures.py                   # 4 kiến trúc mô hình + factory & đếm tham số
│   ├── losses/
│   │   └── focal_loss.py                      # Effective Number Class Weights + Multi-Class Focal Loss
│   ├── engine/
│   │   └── trainer.py                         # Khung huấn luyện chung (AMP FP16, CosineLR, lưu theo Macro F1)
│   ├── evaluation/
│   │   ├── metrics_plots.py                   # Learning Curves, CM, ROC-AUC, Error Analysis, UMAP sau train
│   │   └── gradcam_vis.py                     # Grad-CAM thuần PyTorch + so sánh Baseline vs Custom
│   └── visualization/
│       └── eda_plots.py                       # Bộ biểu đồ EDA 300 DPI + PCA / t-SNE / UMAP
├── scripts/
│   ├── run_stage1_collect.py                  # CLI chạy thu thập & gộp dữ liệu Giai đoạn 1
│   ├── deploy_to_kaggle.ps1                   # Script tự động đẩy Dataset & GPU Kernel lên Kaggle CLI
│   ├── train_local.py                         # Script train/resume cục bộ tối ưu cho GTX 1650 (4GB VRAM)
│   └── plot_before_after_comparison.py        # Vẽ biểu đồ cột so sánh Trước vs Sau Custom (300 DPI)
├── notebooks/
│   ├── ALL_IN_ONE_KAGGLE_PIPELINE.ipynb       # Notebook tổng hợp chạy trọn bộ Giai đoạn 1 -> 5 trên Kaggle GPU
│   ├── 01_stage1_data_collection_kaggle.ipynb # Notebook rời Giai đoạn 1
│   ├── 02_stage2_eda_preprocess_kaggle.ipynb  # Notebook rời Giai đoạn 2
│   ├── 03_stage3_4_train_compare_kaggle.ipynb # Notebook rời Giai đoạn 3 & 4
│   └── 04_stage5_eval_gradcam_kaggle.ipynb    # Notebook rời Giai đoạn 5
├── data/processed/                            # train.csv, val.csv, test.csv, master_metadata_enriched.csv, mapping
├── outputs/
│   ├── figures/                               # 18 biểu đồ 300 DPI (EDA, DimRed, Eval, Grad-CAM, Before/After)
│   ├── logs/                                  # model_comparison.csv, report_*.csv, history.csv, 4× best_model.pt
│   └── demo_samples/                          # 3 ảnh da liễu mẫu (mel, scc, vasc) để test nhanh Demo
└── app/
    └── streamlit_app.py                       # Ứng dụng Web Demo (Upload ảnh + Top-3 + Bản đồ nhiệt Grad-CAM)
```

---

## 6. Hướng dẫn Cài đặt & Chạy nhanh

### 6.1. Cài đặt môi trường cục bộ (Windows / Python 3.10+)
```powershell
pip install -r requirements.txt
```

### 6.2. Chạy ứng dụng Demo Web (Streamlit + Grad-CAM)
```powershell
streamlit run app/streamlit_app.py
```
Mở trình duyệt tại `http://localhost:8501`, tải lên ảnh từ `outputs/demo_samples/images/` (hoặc ảnh soi da bất kỳ) để xem kết quả Top-3 chẩn đoán và bản đồ nhiệt **Grad-CAM**.

### 6.3. Đẩy và chạy lại toàn bộ Pipeline trên Kaggle GPU
```powershell
powershell -ExecutionPolicy Bypass -File scripts/deploy_to_kaggle.ps1
```

### 6.4. Chạy train dự phòng trên GPU cục bộ (GTX 1650 — 4GB VRAM)
```powershell
python scripts/train_local.py --processed-dir data/processed --image-root data/raw --model dermdense_cbam_dual --loss focal --batch-size 16 --epochs 65
```
