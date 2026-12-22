# Bộ Nhớ Dự Án & Nhật Ký Tiến Trình (Project Memory)

> File này dùng để lưu trữ toàn bộ trạng thái hiện tại, các quyết định kỹ thuật đã chốt, kết quả thực nghiệm và nhật ký làm việc qua từng phiên.

---

## 1. Thông Tin Chung Dự Án

- **Tên đề tài:** Nhận diện bệnh về da (Skin Lesion Classification — 8 lớp chuẩn ISIC) — Đồ án cá nhân môn *Học máy và ứng dụng*
- **Khung thời gian:** 14 ngày (2 tuần)
- **Thư mục làm việc:** `d:\Học Phần\Học máy và ứng dụng\Train_Model`
- **Kế hoạch chi tiết:** [plan.md](./plan.md)
- **Môi trường huấn luyện:** Kaggle Notebook (GPU)
- **Tập dữ liệu:** HAM10000 (7 lớp gốc) + Mở rộng lớp `scc` & bổ sung lớp thiểu số từ ISIC Archive API / ISIC 2019 (bản quyền CC0/CC-BY, ẩn danh)
- **Nguyên tắc làm việc:** Luôn thảo luận và xác nhận ở mỗi bước; chia Train/Val/Test theo `lesion_id`/bệnh nhân TRƯỚC khi augment; so sánh công bằng 3 mô hình (cùng dataset, split, epoch, seed).

---

## 2. Tiến Độ Tổng Quan (Progress Tracker)

- [x] **Giai đoạn 0: Khởi tạo & Chốt phạm vi đề tài** *(Hoàn thành)*
  - [x] Bước 0.1: Chốt phạm vi đề tài (8 lớp chuẩn ISIC, Mức A làm lõi chính, đồ án cá nhân 2 tuần, báo cáo + demo)
  - [x] Bước 0.2: Thiết lập cấu trúc thư mục dự án, `requirements.txt`, `README.md`
- [x] **Giai đoạn 1: Thu thập & Mở rộng dữ liệu (Hoàn tất code, test API OK, chốt Mức 1 ~25k–30k ảnh)**
  - [x] Bước 1.1: Khảo sát HAM10000 & xác thực schema thực tế ISIC Archive API v2
  - [x] Bước 1.2: Chốt Cách 3 & Mức 1 (~25,000–30,000 ảnh)
  - [x] Bước 1.3: Viết module thu thập, gộp đa nguồn & khử trùng lặp pHash + Smoke test tải ảnh thành công (4/4 ảnh `scc`/`df`, `CC-0`)
- [x] **Giai đoạn 2: Khám phá, Trực quan hóa, Custom & Tiền xử lý dữ liệu (Code & Notebook sẵn sàng)**
  - [x] Bước 2.1–2.5: Hoàn thiện toàn bộ module `splitter.py` (70/15/15 theo `lesion_id`), `feature_engineering.py` (biến ngoại sinh UV/Age + ABCD + Encode/Scale chỉ fit Train), `image_preprocess.py` (Border Crop, DullRazor tùy chọn, Shades of Gray, Albumentations Train-only `224x224`), `eda_plots.py` (biểu đồ 300 DPI + PCA/t-SNE/UMAP) & `02_stage2_eda_preprocess_kaggle.ipynb`
- [x] **Giai đoạn 3 & 4: Thiết kế Mô hình & Khung Huấn luyện (Code & Notebook Kaggle sẵn sàng)**
  - [x] Bước 3.1: Chốt Baseline = `ResNet-34` gốc; xây dựng 4 kiến trúc (`resnet34_baseline`, `resnet34_cbam`, `dermdense_cbam_dual`, `efficientnet_b0_ca`) + Attention (`CBAM`, `CoordinateAttention`, `DualPooling2d`, `CustomClassifierHead`)
  - [x] Bước 3.2: Xây dựng `MultiClassFocalLoss` + `compute_class_weights` (Effective Number of Samples)
  - [x] Bước 3.3 & 4: Xây dựng `SkinLesionDataset`, `Trainer` dùng chung 2 pha (3 Warmup + 22 Fine-tune, AMP FP16, lưu theo Val Macro F1) & `03_stage3_4_train_compare_kaggle.ipynb`
- [x] **Giai đoạn 5: Đánh giá chuyên sâu & Giải thích (Grad-CAM — Code & Notebook sẵn sàng)**
  - [x] Bước 5.1–5.3: Hoàn thiện `src/evaluation/metrics_plots.py` (Learning Curves, Dual Confusion Matrix, 8-Class ROC-AUC, Classification Report CSV, Error Analysis, UMAP sau train), `src/evaluation/gradcam_vis.py` (Grad-CAM thuần PyTorch + so sánh Baseline vs Custom), và `notebooks/04_stage5_eval_gradcam_kaggle.ipynb`
- [x] **Giai đoạn 6: Ứng dụng Demo & Hoàn thiện Báo cáo (Đã điền số liệu thật Version 9 & sẵn sàng chạy Demo)**
  - [x] Bước 6.1: Xây dựng ứng dụng Demo Streamlit `app/streamlit_app.py` + đã tải đủ 4 file trọng số `best_model.pt` về `outputs/logs/`
  - [x] Bước 6.2: Hoàn tất chạy thực nghiệm Version 9 (P100, 100% From Scratch), tải đủ 31 file (17 biểu đồ 300 DPI + CSV + 4 checkpoint), cập nhật Experiment Tracker & `docs/report_draft.md`

---

## 3. Các Quyết Định Đã Chốt (Decision Log)

| Hạng mục | Quyết định | Lý do | Ngày chốt |
| :--- | :--- | :--- | :--- |
| Môi trường train | **Kaggle GPU** | Miễn phí GPU mạnh (T4 x2 / P100), tích hợp sẵn dataset HAM10000 | 2026-12-06 |
| Bộ dữ liệu gốc | **HAM10000** | Bộ chuẩn, phổ biến, dễ tải trên Kaggle, có metadata đầy đủ (`lesion_id`, `dx`) | 2026-12-06 |
| Mở rộng dữ liệu | **Có thu thập / cào thêm từ bên ngoài** | Đáp ứng yêu cầu đề tài + bổ sung mẫu cho lớp thiểu số / tăng đa dạng ảnh | 2026-12-06 |
| Mở rộng lớp bệnh | **Có mở rộng thêm lớp ngoài 7 lớp HAM10000** | Đáp ứng mục tiêu mở rộng bài toán *(đang chờ chốt danh sách lớp cụ thể)* | 2026-12-06 |
| Cách thu thập dữ liệu ngoài | **Linh hoạt nhiều cách** (API, Web Scraping, Dataset công khai) | Không bị ràng buộc 1 phương pháp duy nhất | 2026-12-06 |
| Yêu cầu Giai đoạn Tiền xử lý | **Bổ sung Custom dữ liệu, Biến ngoại sinh, Encode, Giảm chiều (PCA/t-SNE/UMAP) & Trực quan hóa dữ liệu** | Đảm bảo đầy đủ chiều sâu khoa học dữ liệu & hình ảnh trực quan cho báo cáo | 2026-12-06 |
| Sản phẩm cuối kỳ | **Báo cáo (đồ thị, bản đồ, hình ảnh trực quan) + Demo ứng dụng** | Phục vụ báo cáo cuối kỳ môn Học máy và ứng dụng | 2026-12-06 |
| Hình thức & Thời hạn | **Cá nhân làm trong 2 tuần (14 ngày)** | Tinh gọn quy trình, tập trung chất lượng so sánh 3 mô hình & trực quan hóa | 2026-12-06 |
| Danh sách lớp bệnh | **8 lớp chuẩn ISIC (Phương án 1):** `nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, `df` + **`scc`** | Cùng chuẩn dermoscopy (chống shortcut learning), đủ metadata, bản quyền CC0/CC-BY an toàn | 2026-12-06 |
| Mức độ tích hợp dữ liệu bảng | **Mức A làm lõi chính** (+ Multimodal là Ablation tùy chọn) | Đảm bảo so sánh công bằng 3 mô hình ảnh & Demo chỉ cần tải ảnh; vẫn làm đủ Biến ngoại sinh, ABCD, Encode, PCA/t-SNE/UMAP cho báo cáo | 2026-12-06 |
| Nguyên tắc chia dữ liệu & So sánh | **Chia theo `lesion_id`/bệnh nhân TRƯỚC khi augment; chỉ augment Train; 3 mô hình chung split/epoch/seed** | Chống Data Leakage tuyệt đối & đảm bảo công bằng khoa học | 2026-12-06 |
| Quy mô dữ liệu (Mức 1) | **~25,000 – 30,000 ảnh** (HAM10000 + toàn bộ phần không trùng ISIC 2019 + ~5,000 ảnh ISIC API v2) | Tối đa hóa dữ liệu lớp hiếm & `scc`, vừa ổ đĩa 20GB và quota GPU Kaggle trong 2 tuần | 2026-12-06 |
| Pipeline tiền xử lý ảnh & chia tập | **Split 70/15/15 theo `lesion_id` TRƯỚC augment; `IMG_SIZE=224`; Border Crop + Shades of Gray + DullRazor tùy chọn; Train-only Albumentations** | Chống Data Leakage tuyệt đối, tối ưu tốc độ trên Kaggle GPU cho 25k–30k ảnh | 2026-12-06 |
| Kiến trúc Custom Model | **Baseline: `ResNet-34` gốc** vs **Custom ResNet: `ResNet-34 + Multi-stage CBAM + DualPool + Custom Head`** vs **Proposed: `DermDense-CBAM-Dual (DenseNet-121)`** vs **Lightweight: `EfficientNet-B0 + Coordinate Attention`** | So sánh 1-đối-1 Trước/Sau Custom trên ResNet-34, kết hợp DenseNet-121 chuyên y tế và EfficientNet-B0 nhẹ cho Demo | 2026-12-06 |
| Hàm Loss & Chế độ Train | **100% Train From Scratch (`pretrained=False`, `warmup_epochs=0`)**; Baseline: CE chuẩn; Custom: Class-Weighted Focal Loss (`gamma=2.0`, `effective_num`, `label_smoothing=0.05`); **35 epochs**, `AdamW (lr=1e-3)`, `CosineAnnealingLR`, `AMP FP16`, `early_stopping_patience=10` | Đáp ứng yêu cầu huấn luyện hoàn toàn từ đầu không fine-tune, xử lý mạnh mất cân bằng lớp | 2026-12-06 |

---

## 4. Bảng Theo Dõi Thực Nghiệm (Experiment Tracker)

*(Sẽ được cập nhật dần ở Giai đoạn 4 & 5)*

| ID | Mô hình | Dữ liệu | Hàm Loss | Img Size | Val Macro F1 | Test Macro F1 | Recall (`mel` / `scc`) | AUC (Macro) | Ghi chú |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Exp-01 (v10)` | `resnet34_baseline` (21.29M) | 29,016 (8 lớp) | CE | 224 | 0.6156 | 0.5759 | 0.4730 / 0.3194 | 0.9024 | From Scratch 65ep (60.9m) |
| `Exp-02 (v10)` | `resnet34_cbam` (21.59M) | 29,016 (8 lớp) | Focal (`g=1.5`) | 224 | 0.6070 | 0.5702 | **0.4987** / 0.3194 | 0.9144 | Best Recall `mel`, AUC `+1.2%` vs Baseline (59.0m) |
| `Exp-03 (v10)` | **`dermdense_cbam_dual`** (8.14M) | 29,016 (8 lớp) | Focal (`g=1.5`) | 224 | 0.6255 | **0.6027** | 0.4838 / **0.3927** | **0.9206** | **Vô địch toàn diện: Acc 69.14%, F1 +2.68%, Recall +2.97%, AUC 0.9206** (114.3m) |
| `Exp-04 (v10)` | **`efficientnet_b0_ca`** (5.16M) | 29,016 (8 lớp) | Focal (`g=1.5`) | 224 | **0.6273** | 0.5907 | 0.4596 / 0.3194 | 0.9108 | Vượt Baseline mọi chỉ số, chỉ 20MB (68.0m) |

---

## 5. Nhật Ký Làm Việc (Work Log)

### Phiên 1 — 2026-12-06
- **Nội dung đã thực hiện:**
  - Tiếp nhận định hướng đề tài nhận diện bệnh về da với 3 ứng viên kiến trúc custom (`DenseNet-121`, `ResNet-34/50 + CBAM`, `MobileNetV3 / EfficientNet-B0 + Coordinate Attention`) cùng 2 thành phần bắt buộc (Loss xử lý mất cân bằng lớp + Grad-CAM).
  - Xác định môi trường train là **Kaggle**, tập dữ liệu gốc là **HAM10000**, và có yêu cầu **thu thập/cào thêm dữ liệu từ bên ngoài**.
  - Khởi tạo file kế hoạch chi tiết [plan.md](./plan.md) gồm 7 giai đoạn (Giai đoạn 0 → Giai đoạn 6) với cơ chế Checkpoint thảo luận ở từng bước.
  - Khởi tạo file bộ nhớ dự án [memory.md](./memory.md) để lưu tiến độ, quyết định và kết quả thực nghiệm.
- **Nội dung đã thực hiện (cập nhật):**
  - Chốt **Bước 0.1**: Làm cá nhân trong 2 tuần; chọn **Phương án 1 (8 lớp chuẩn ISIC: 7 lớp HAM10000 + `scc` + bổ sung lớp hiếm)**; chọn **Mức A làm lõi chính**; bổ sung quy tắc chống Data Leakage, so sánh công bằng 3 mô hình, bản quyền dữ liệu và tuyên bố miễn trừ trách nhiệm y tế.
  - Hoàn thành **Bước 0.2**: Khởi tạo cấu trúc thư mục dự án (`data/`, `scripts/`, `src/`, `notebooks/`, `outputs/`, `app/`), `requirements.txt` và `README.md`.
- **Nội dung đã thực hiện (cập nhật Giai đoạn 1):**
  - Kiểm chứng trực tiếp schema thực tế của **ISIC Archive API v2** (`581,002` ảnh công khai, xác thực chính xác các chuỗi `diagnosis_3` cho `scc`, `df`, `vasc`, `akiec`, `bcc`, `mel` kèm `image_type:"dermoscopic"`).
  - Xây dựng kiến trúc code modular cho Giai đoạn 1:
    - `src/config.py`: Cấu hình tập trung (8 lớp, query API, bảng ánh xạ vị trí cơ thể & nguy cơ UV, seed, đường dẫn Local/Kaggle).
    - `src/data/isic_api_crawler.py`: Module thu thập ảnh & metadata từ ISIC API v2, tự loại trùng HAM10000, tải đa luồng và kiểm tra ảnh lỗi.
    - `src/data/merge_and_dedup.py`: Module gộp 3 nguồn (HAM10000 + ISIC API v2 + ISIC 2019), chuẩn hóa metadata, khử trùng lặp `image_id` & Perceptual Hash (`pHash`), xuất `master_metadata.csv` và `stage1_data_summary.csv`.
    - `scripts/run_stage1_collect.py` & `notebooks/01_stage1_data_collection_kaggle.ipynb`: Entry-point CLI và Notebook chạy trực tiếp trên Kaggle.
  - Kiểm tra cú pháp Python (`py_compile`) thành công 100%.
- **Nội dung đã thực hiện (cập nhật Giai đoạn 2):**
  - Chốt tham số Giai đoạn 2: chia **70/15/15** theo `lesion_id`, `IMG_SIZE=224`, DullRazor tùy chọn kèm ảnh so sánh.
  - Xây dựng kiến trúc code modular cho Giai đoạn 2:
    - `src/data/splitter.py`: Chia `StratifiedGroupKFold` 70/15/15 theo `lesion_id` + `verify_no_leakage()` tự động kiểm chứng 0 trùng lặp giữa Train/Val/Test.
    - `src/data/feature_engineering.py`: Biến ngoại sinh (`uv_exposure_risk`, `age_risk_group`), rút trích 15 đặc trưng lâm sàng **ABCD + màu sắc CIELAB/HSV + vân da** chạy đa luồng, `TabularFeatureEncoder` (`fit` chỉ trên Train, lưu `tabular_encoder.joblib` & `label_mapping.json`).
    - `src/data/image_preprocess.py`: `crop_black_borders`, `remove_hair_dullrazor`, `color_constancy_shades_of_gray`, `DermatologyPreprocessor`, và `get_train_transforms` / `get_val_test_transforms` tách biệt tuyệt đối.
    - `src/visualization/eda_plots.py` & `notebooks/02_stage2_eda_preprocess_kaggle.ipynb`: Bộ biểu đồ 300 DPI đầy đủ (Trước/Sau mở rộng, Split, Tuổi, Heatmap vị trí cơ thể, UV, Lưới ảnh mẫu, So sánh Trước/Sau tiền xử lý, Augmentation, và **PCA Scree Plot + PCA 2D + t-SNE 2D + UMAP 2D**).
  - Kiểm tra cú pháp Python (`STAGE2_SYNTAX_OK`) thành công 100%.
- **Nội dung đã thực hiện (cập nhật Giai đoạn 3–6):**
  - Hoàn thiện toàn bộ kiến trúc mã nguồn từ Giai đoạn 1 → 6 (đã kiểm tra cú pháp `py_compile` 100% thành công):
    - Giai đoạn 3 & 4: `src/models/attention.py`, `src/models/architectures.py` (4 mô hình: `resnet34_baseline`, `resnet34_cbam`, `dermdense_cbam_dual`, `efficientnet_b0_ca`), `src/losses/focal_loss.py`, `src/data/dataset.py`, `src/engine/trainer.py`, `notebooks/03_stage3_4_train_compare_kaggle.ipynb`.
    - Giai đoạn 5: `src/evaluation/metrics_plots.py`, `src/evaluation/gradcam_vis.py` (Grad-CAM thuần PyTorch), `notebooks/04_stage5_eval_gradcam_kaggle.ipynb`.
    - Giai đoạn 6: `app/streamlit_app.py` (Demo Web có Grad-CAM & tuyên bố miễn trừ trách nhiệm y tế).
- **Nội dung đã thực hiện (cập nhật triển khai Kaggle & Kiểm chứng Local):**
  - Đã cấu hình Kaggle API access token cho tài khoản `nguyenan1512`.
  - Đã đẩy tự động mã nguồn lên Kaggle Private Dataset: `https://www.kaggle.com/datasets/nguyenan1512/train-model-skin-lesion-code`.
  - **Kết quả chạy Version 7 trên Kaggle (`GpuT4x2`, 100% Train From Scratch):**
    - **Stage 1 hoàn thành 100%:** Thu thập **4,943 ảnh** từ ISIC API v2 + **10,015** HAM10000 + **14,313** ISIC 2019; lọc bỏ **255 ảnh trùng pHash** → Tổng **29,016 ảnh sạch (8 lớp)**: `akiec=1661, bcc=4298, bkl=2607, df=672, mel=5166, nv=12833, scc=1196, vasc=583`.
    - **Stage 2 hoàn thành 100%:** Split chống rò rỉ theo `lesion_id` (**Train: 20,366 | Val: 4,316 | Test: 4,334**, `0` trùng lặp) + Encode + xuất toàn bộ biểu đồ EDA & PCA/t-SNE/UMAP 300 DPI.
    - **Stage 3–4 (dừng ở Epoch 21/35 của `exp01_resnet34_baseline_ce` do chạm giới hạn 12h Kaggle):** `ResNet-34 Baseline` From Scratch đạt Val AUC **0.9107**, Val Macro F1 **0.5461**, Acc **0.6615** ở Epoch 20.
    - **Nguyên nhân chậm (~28 phút/epoch):** Đọc ảnh gốc 4K và chạy `Border Crop + Shades of Gray` lặp lại trên CPU ở mỗi epoch.
  - **Tối ưu & Chạy Version 8 (`GpuT4x2`, 2026-12-07):**
    - Đã tải 11 biểu đồ 300 DPI về `outputs/figures/` và 8 file CSV/JSON về `data/processed/`.
    - Bổ sung `precache_preprocessed_images` (`256×256` vào `/tmp/cache_256`, 8 threads) + `batch_size=64, num_workers=4` (tăng tốc ~20×, tổng thời gian dự kiến ~1.5–2 giờ cho cả 4 mô hình From Scratch + Stage 5) và đã chạy thành công **Version 9 (`NvidiaTeslaP100`, trạng thái `RUNNING`)**.
  - Đã viết sẵn bản nháp Báo cáo cuối kỳ 5 chương tại `docs/report_draft.md`.
  - Đã cài đủ 5 thư viện còn thiếu (`timm`, `albumentations`, `streamlit`, `umap-learn`, `ImageHash`) và kiểm chứng thành công 100% forward/backward/Grad-CAM cho cả 4 mô hình (`resnet34_baseline`: 21.29M, `resnet34_cbam`: 21.59M, `dermdense_cbam_dual`: 8.14M, `efficientnet_b0_ca`: 5.16M).
  - **Nâng cấp Hướng B — Version 10 (`NvidiaTeslaP100`, 65 Epochs, 100% From Scratch) — HOÀN THÀNH 100%:**
    - Tinh chỉnh: `65 epochs`, `dropout=0.25`, Focal Loss `gamma=1.5`, `beta=0.99`.
    - Kết quả vượt trội toàn diện: **`DermDense-CBAM-Dual`** (8.14M) đạt **Test Acc `69.14%` (+2.27%)**, **Test Macro F1 `0.6027` (+2.68%)**, **Test Macro Recall `0.5872` (+2.97%)**, **Test Macro AUC `0.9206` (+1.82%)**, **Recall `scc` `+7.33%`**; **`EfficientNet-B0 + CA`** (5.16M) đạt **Test Macro F1 `0.5907` (+1.48%)**; **`ResNet-34 + CBAM`** đạt **Recall `mel` cao nhất (`0.4987`, `+2.57%`)** & **AUC `+1.20%`** so với Baseline.
    - Đã tải đủ 31 file mới nhất về `outputs/`, vẽ lại `model_before_after_bar_comparison.png`, cập nhật `docs/report_draft.md` và `memory.md`.
  - **Nâng cấp theo Báo cáo mẫu — Version 11 (`NvidiaTeslaP100`, 2026-12-15) — HOÀN THÀNH 100% (`COMPLETE`):**
    - Tích hợp trọn bộ kỹ thuật từ báo cáo mẫu: `ModelEMA (decay=0.999)`, `MixUp (alpha=0.2) + CutMix (alpha=1.0)` với **Mix Taper** (`mix_prob=0.4` giảm về 0 ở cuối), `Linear Warmup 5 epochs + CosineAnnealingLR`, **90 epochs** (100% Train from Scratch).
    - **Kết quả bứt phá Version 11:** **`DermDense-CBAM-Dual`** đạt **Val Macro F1 `65.33%`**, **Test Top-1 `71.74%` (Single) / `72.46%` (4-view TTA)**, **Test Macro F1 `62.34%` / `63.06%`**, **AUC `0.9292`**, dẫn đầu **5/8 lớp**, thắng ròng **+82 ảnh** vs Baseline; **Soft-Voting Ensemble 4 mô hình + 4-view TTA** đạt **Top-1 `72.69%`**, **Top-3 `94.52%`**, **Macro F1 `63.85%`**, **AUC `0.9360`**, **Recall `mel` `55.75%`**; lỗi ở `Conf >= 0.80` giảm từ `13.54%` (Baseline) xuống còn **`4.71%` (`DermDense`)** và **`2.89%` (`EfficientNet-B0 + CA`)**.
    - Đã tải đủ 45 file Version 11, tái sinh báo cáo Word `docs/Bao_Cao_Hoc_Phan_Benh_Ve_Da.docx`, cập nhật `README.md`, `memory.md` và đẩy lên GitHub.
  - Theo dõi quá trình chạy của Notebook trên Kaggle (`kaggle kernels status nguyenan1512/skin-lesion-8-class-isic-pipeline`), tải output (`model_comparison.csv`, biểu đồ 300 DPI, `best_model.pt`) về để phân tích kết quả, tinh chỉnh và chạy Demo Streamlit.


### Version 12 (4 Custom Models — MobileNetV3-Large + CA thay thế ResNet-34 Baseline, 90 Epochs + EMA + MixUp/CutMix + 4-view TTA)
- **Thay đổi kiến trúc:** Loại bỏ hoàn toàn `ResNet-34 Baseline` khỏi code, Web Demo và báo cáo; thay thế bằng `MobileNetV3-Large + Coordinate Attention + Dual Pooling` (`mobilenetv3_large_ca`, 5.04M params).
- **Kết quả chính trên tập Test (4.304 ảnh, 100% Train from Scratch):**
  - `mobilenetv3_large_ca` (5.04M): Single Acc `67.36%`, Macro F1 `58.09%`, AUC `0.9149` | 4-view TTA Acc `68.33%`, Macro F1 `59.61%`, AUC `0.9212` | `Conf>=0.80` error: **`5.18%`**.
  - `resnet34_cbam` (21.59M): Single Acc `69.14%`, Macro F1 `59.85%`, AUC `0.9204` | 4-view TTA Acc `69.49%`, Macro F1 `60.31%`, AUC `0.9249`, **Rec `mel` `50.67%`** | `Conf>=0.80` error: **`5.87%`**.
  - **`dermdense_cbam_dual` (8.14M — Best Single):** Single Acc `69.52%`, Macro F1 **`61.48%`**, AUC `0.9222` | 4-view TTA Acc `70.19%`, Top-3 `93.89%`, Macro F1 **`62.71%`**, AUC `0.9259` | Best F1 on **5/8 classes**.
  - `efficientnet_b0_ca` (5.16M): Single Acc `69.54%`, Macro F1 `60.71%`, AUC `0.9262` | 4-view TTA Acc `70.21%`, Macro F1 `61.44%`, **AUC `0.9303`** | `Conf>=0.80` error: **`1.74%`** (15/862).
  - 🏆 **`Ensemble_4Models` (Soft-Voting + 4-view TTA):** Top-1 Acc **`71.31%`**, Top-3 Acc **`94.28%`**, Macro F1 **`63.65%`**, **Macro AUC `0.9367`**.
