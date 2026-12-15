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

## 3. Quy trình Thu thập & Mở rộng Dữ liệu (Data Collection Pipeline)

Toàn bộ dữ liệu được xây dựng theo hướng **hợp nhất đa nguồn học thuật hợp pháp, đã ẩn danh bệnh nhân hoàn toàn** và kiểm soát trùng lặp chặt chẽ trước khi đưa vào huấn luyện:

### 3.1. Các nguồn dữ liệu & Bản quyền
| Nguồn dữ liệu | Phương pháp thu thập | Giấy phép / Đạo đức | Số ảnh ban đầu | Vai trò |
| :--- | :--- | :--- | :---: | :--- |
| **HAM10000** (`kmader/skin-cancer-mnist-ham10000`) | Gắn trực tiếp trên Kaggle | CC-BY-NC-4.0 (ẩn danh) | 10,015 | Tập dữ liệu gốc (7 lớp) có sẵn `lesion_id`, `age`, `sex`, `localization` |
| **ISIC Archive REST API v2** (`api.isic-archive.com/api/v2`) | Tự viết crawler Python ([src/data/isic_api_crawler.py](src/data/isic_api_crawler.py)) lọc `image_type="dermoscopic"` | CC-0 / CC-BY (ẩn danh) | 4,943 | Mở rộng lớp ác tính mới **`scc` (1,200)** & bù các lớp hiếm (`df`, `vasc`, `akiec`, `bcc`, `mel`) |
| **ISIC 2019** (`andrewmvd/isic-2019`) | Lọc lấy phần không trùng HAM10000 & ISIC API ([src/data/merge_and_dedup.py](src/data/merge_and_dedup.py)) | CC-BY-NC (ẩn danh) | 14,313 | Mở rộng quy mô tổng lên ~29k ảnh cùng miền soi da |

### 3.2. Kiểm soát chất lượng & Khử trùng lặp đa tầng
1. **Loại trừ trùng ID & nguồn gốc:** Khi gọi ISIC Archive API v2 và nạp ISIC 2019, hệ thống tự động loại trừ toàn bộ `image_id` đã có trong HAM10000 cũng như các bản ghi có `attribution` thuộc HAM10000/ViDIR.
2. **Kiểm tra tính toàn vẹn tệp ảnh:** Mọi ảnh tải về đều được kiểm tra bằng `PIL.Image.verify()` và lọc kích thước tối thiểu `>= 64×64` (`0` ảnh lỗi lọt qua).
3. **Khử trùng lặp nội dung ảnh bằng Perceptual Hash (`pHash`):** Tính hàm băm tri giác cho toàn bộ ảnh sau khi gộp (ưu tiên giữ bản gốc HAM10000 để bảo toàn `lesion_id`), tự động loại bỏ **`255` ảnh trùng/gần trùng nội dung** → thu được **`29,016` ảnh sạch** lưu tại `data/processed/master_metadata.csv`.

![So sánh phân bố 8 lớp trước và sau khi mở rộng dữ liệu](outputs/figures/eda_class_before_after.png)

---

## 4. Quy trình Tiền xử lý, Custom Dữ liệu & Chống Rò rỉ Dữ liệu (Data Processing Pipeline)

```mermaid
flowchart TD
    M["master_metadata.csv\n(29,016 ảnh sạch — 8 lớp)"] --> F1["Bước 1: Thêm Biến ngoại sinh & Đặc trưng ABCD\n(uv_exposure_risk, age_risk_group + 15 đặc trưng ABCD)"]
    F1 --> S["Bước 2: Chia tập TRƯỚC khi xử lý/augment\nStratifiedGroupKFold (70.2% / 14.9% / 14.9%) theo lesion_id\nKiểm chứng 0 trùng lặp lesion_id & image_id"]
    S --> T1["Nhánh Dữ liệu Bảng (EDA & Giảm chiều)\nSimpleImputer + StandardScaler + OneHotEncoder\n(CHỈ fit trên tập Train) -> PCA, t-SNE, UMAP 2D"]
    S --> T2["Nhánh Dữ liệu Ảnh (Đầu vào 4 Mô hình CNN)\nBorder Crop + Shades of Gray (+ DullRazor tùy chọn)\nPre-cache 256x256 (tăng tốc ~25x)"]
    T2 --> A1["Tập Train (20,366 ảnh)\nÁp dụng Data Augmentation (Albumentations)"]
    T2 --> A2["Tập Val (4,316) & Test (4,334)\nKHÔNG augment (chỉ Resize 224x224 + Normalize)"]
```

### 4.1. Chia tập chống Data Leakage (`src/data/splitter.py`)
- Thực hiện chia tập **TRƯỚC** mọi bước chuẩn hóa (scaling), mã hóa (encoding), tính trọng số lớp hay tăng cường dữ liệu.
- Dùng **`StratifiedGroupKFold` (20 folds)** nhóm theo **`lesion_id`** đảm bảo toàn bộ ảnh chụp cùng một tổn thương/bệnh nhân chỉ nằm trong duy nhất 1 tập:
  - **Train:** `20,366` ảnh (`70.19%`) | **Validation:** `4,316` ảnh (`14.87%`) | **Test:** `4,334` ảnh (`14.94%`).
  - Hàm `verify_no_leakage()` xác nhận **`0` trùng lặp `lesion_id` và `0` trùng lặp `image_id`** giữa cả 3 tập.

### 4.2. Custom dữ liệu bảng, Biến ngoại sinh, Encode & Giảm chiều (`src/data/feature_engineering.py`)
- **Biến ngoại sinh y khoa:**
  - `uv_exposure_risk`: Ánh xạ vùng giải phẫu (`localization`) sang 3 mức phơi nhiễm tia UV (`high_uv`: mặt/tai/da đầu/cổ/tay; `medium_uv`: tay/chân; `low_uv`: thân mình/lưng/bụng).
  - `age_risk_group`: Rời rạc hóa nhóm tuổi nguy cơ (`under_30`, `30_to_49`, `50_to_69`, `70_plus`).
- **Rút trích 15 đặc trưng lâm sàng ABCD từ ảnh:** Độ bất đối xứng ngang/dọc (**A**), độ phức tạp đường viền & tỷ lệ diện tích (**B**), thống kê màu trong không gian `CIELAB` & `HSV` (**C**), độ sắc nét vân da Laplacian & tỷ lệ điểm ảnh sắc tố tối (**D/Texture**).
- **Encode & Scale không rò rỉ (`TabularFeatureEncoder`):** `LabelEncoder` cố định cho 8 lớp (`label_mapping.json`), `SimpleImputer(median)` + `StandardScaler` cho biến số, `OneHotEncoder` cho biến phân loại — **chỉ `fit` trên tập Train**, sau đó `transform` Val và Test.
- **Giảm chiều & Trực quan hóa dữ liệu (300 DPI — `src/visualization/eda_plots.py`):** **PCA** (Scree Plot tỷ lệ phương sai + chiếu 2D), **t-SNE 2D**, và **UMAP 2D** tô màu theo 8 lớp bệnh và theo nguồn ảnh để kiểm tra mức độ chồng lấn lớp & Domain Shift.

### 4.3. Tiền xử lý ảnh chuyên biệt cho da liễu & Augmentation (`src/data/image_preprocess.py`)
1. **Border Crop (`crop_black_borders`):** Tự động cắt bỏ viền đen tròn của kính soi da.
2. **Color Constancy (`color_constancy_shades_of_gray`, chuẩn Minkowski $p=6$):** Chuẩn hóa ánh sáng và cân bằng tông màu da giữa 3 nguồn ảnh khác nhau (`HAM10000`, `ISIC 2019`, `ISIC API`).
3. **DullRazor Hair Removal (`remove_hair_dullrazor` — tùy chọn):** Morphological Black-Hat + Telea Inpainting (kèm hình so sánh Trước/Sau để đánh giá).
4. **Pre-cache `256×256` 1 lần duy nhất (`precache_preprocessed_images`):** Chạy đa luồng trước khi train để GPU không phải chờ CPU giải mã ảnh 4K lặp lại mỗi epoch (giảm thời gian từ ~28 phút/epoch xuống còn ~55 giây/epoch).
5. **Data Augmentation (CHỈ áp dụng cho tập Train):** `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Affine` (±45°, scale, translate), `RandomBrightnessContrast`, `HueSaturationValue` nhẹ, và `CoarseDropout` (Cutout chống học thuộc nền).

![So sánh tiền xử lý ảnh da liễu trước và sau](outputs/figures/preprocess_before_after_comparison.png)

---

## 5. Thiết kế 4 Mô hình, Huấn luyện 100% From Scratch & Kết quả Thực nghiệm

Cả 4 mô hình được huấn luyện **hoàn toàn từ đầu (`pretrained=False`, `warmup_epochs=0`)** trong cùng một khung huấn luyện công bằng (`src/engine/trainer.py`: cùng split `70/15/15`, cùng `IMG_SIZE=224`, cùng `seed=42`, cùng `65 epochs`, `AdamW lr=1e-3`, `CosineAnnealingLR`, `AMP FP16`), lưu trọng số tốt nhất theo **Validation Macro F1-score**:

- **`resnet34_baseline` (Mô hình gốc):** `ResNet-34` nguyên bản + Cross-Entropy chuẩn.
- **`resnet34_cbam` (Biến đổi 1-đối-1 trên ResNet-34):** Chèn **Multi-stage CBAM** (`layer2/3/4`) + **Dual Pooling** (`Avg ‖ Max`) + **Custom Classifier Head** (`BN → Dropout(0.25) → Linear → SiLU → BN → Dropout → Linear`) + **Class-Weighted Focal Loss** (`gamma=1.5`, *Effective Number* `beta=0.99`).
- **`dermdense_cbam_dual` (Mô hình đề xuất chủ lực):** `DenseNet-121` + **CBAM** + **Dual Pooling** + **Custom Head** + **Focal Loss**.
- **`efficientnet_b0_ca` (Mô hình nhẹ cho Demo):** `EfficientNet-B0` + **Coordinate Attention** + **Dual Pooling** + **Custom Head** + **Focal Loss**.

### Kết quả Thực nghiệm Chính (Version 11 — 100% Train From Scratch, 90 Epochs, EMA + MixUp/CutMix + 4-view TTA)

| Mô hình | Params | Chế độ | Top-1 Acc | Top-3 Acc | Macro F1 | Macro AUC | Rec `mel` | Lỗi `Conf≥0.8` |
| :--- | :---: | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `resnet34_baseline` *(Gốc, CE)* | 21.29M | Single / TTA | 69.82% / 71.32% | 93.73% | 60.57% / 62.57% | 0.9186 | 55.08% | 13.54% |
| `resnet34_cbam` *(Custom ResNet)* | 21.59M | Single / TTA | 69.68% / 69.99% | 93.26% | 58.84% / 58.98% | 0.9201 | 52.81% | **5.96%** |
| **`dermdense_cbam_dual`** *(Đề xuất)* | **8.14M** | Single / TTA | **71.74% / 72.46%** | 93.80% | **62.34% / 63.06%** | 0.9292 | 52.94% | **4.71%** |
| **`efficientnet_b0_ca`** *(Nhẹ 20MB)* | **5.16M** | Single / TTA | 69.59% / 70.27% | 94.01% | 57.68% / 59.00% | **0.9304** | 50.80% | **2.89%** |
| **`Ensemble 4 Mô hình`** | — | **4-view TTA** | **72.69%** | **94.52%** | **63.85%** | **0.9360** | **55.75%** | — |

- **`DermDense-CBAM-Dual`** (nhẹ hơn Baseline **2.6 lần**) dẫn đầu **5/8 lớp**, đạt **72.46% Top-1 Acc**, **63.06% Macro F1**, **0.9292 AUC** với TTA và thắng ròng **+82 ảnh** so với `ResNet-34 Baseline`.
- **Soft-Voting Ensemble 4 mô hình + 4-view TTA** đạt **72.69% Top-1 Acc**, **94.52% Top-3 Acc**, **63.85% Macro F1**, **0.9360 Macro AUC** và **55.75% Recall `mel`**.
- **An toàn hiệu chuẩn y khoa (`Conf ≥ 0.80`):** Các mô hình tùy biến giảm lỗi dự đoán sai tự tin cao xuống thấp hơn **2.3–4.7 lần** so với Baseline (`13.54%` → `4.71%` ở `DermDense` và `2.89%` ở `EfficientNet-B0 + CA`).

---

## 6. Cấu trúc Thư mục Dự án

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

## 7. Hướng dẫn Cài đặt & Chạy nhanh

### 7.1. Cài đặt môi trường cục bộ (Windows / Python 3.10+)
```powershell
pip install -r requirements.txt
```

### 7.2. Chạy ứng dụng Demo Web (Streamlit + Grad-CAM)
```powershell
streamlit run app/streamlit_app.py
```
Mở trình duyệt tại `http://localhost:8501`, tải lên ảnh từ `outputs/demo_samples/images/` (hoặc ảnh soi da bất kỳ) để xem kết quả Top-3 chẩn đoán và bản đồ nhiệt **Grad-CAM**.

### 7.3. Đẩy và chạy lại toàn bộ Pipeline trên Kaggle GPU
```powershell
powershell -ExecutionPolicy Bypass -File scripts/deploy_to_kaggle.ps1
```

### 7.4. Chạy train dự phòng trên GPU cục bộ (GTX 1650 — 4GB VRAM)
```powershell
python scripts/train_local.py --processed-dir data/processed --image-root data/raw --model dermdense_cbam_dual --loss focal --batch-size 16 --epochs 65
```
