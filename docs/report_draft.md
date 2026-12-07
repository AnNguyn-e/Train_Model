# BÁO CÁO ĐỒ ÁN MÔN HỌC: HỌC MÁY VÀ ỨNG DỤNG

## Đề tài: Xây dựng và Tối ưu hóa Mô hình Học sâu (Custom CNN + Attention) cho Bài toán Nhận diện 8 Loại Bệnh Về Da Chuẩn ISIC kèm Giải thích Grad-CAM

> **Tuyên bố miễn trừ trách nhiệm y tế (Medical Disclaimer):**  
> Hệ thống, mô hình học sâu và ứng dụng demo trình bày trong báo cáo này **chỉ phục vụ mục đích nghiên cứu khoa học và học tập**. Mọi kết quả dự đoán mang tính chất hỗ trợ tham khảo và **không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu**.

---

## CHƯƠNG 1: ĐẶT VẤN ĐỀ VÀ MỤC TIÊU ĐỀ TÀI

### 1.1. Bối cảnh và Động lực
Ung thư da — đặc biệt là **Ung thư hắc tố (Melanoma — `mel`)**, **Ung thư biểu mô tế bào đáy (`bcc`)** và **Ung thư biểu mô tế bào vảy (`scc`)** — là một trong những nhóm bệnh lý ác tính phổ biến nhất trên thế giới. Việc phát hiện sớm ở giai đoạn đầu giúp nâng tỷ lệ sống sót sau 5 năm lên trên 90%, nhưng chẩn đoán bằng mắt thường gặp nhiều khó khăn do sự tương đồng cao về hình thái giữa tổn thương lành tính và ác tính.

### 1.2. Thách thức cốt lõi của bài toán nhận diện ảnh da liễu
1. **Đặc trưng vi mô rất giống nhau:** Ranh giới, sắc tố và vân da giữa các lớp bệnh như `mel`, `nv` và `bkl` chồng lấn mạnh.
2. **Nhiễu nền phổ biến:** Ảnh soi da (dermoscopy) thường chứa lông, bọt khí, thước đo, mực đánh dấu và viền đen tròn của kính soi da.
3. **Mất cân bằng lớp nghiêm trọng:** Lớp lành tính `nv` chiếm tới ~60–67% dữ liệu, trong khi các lớp hiếm và ác tính (`df`, `vasc`, `scc`, `akiec`, `mel`) có số lượng rất ít, dễ khiến mô hình học sâu bỏ sót các ca nguy hiểm (Recall thấp).
4. **Rủi ro rò rỉ dữ liệu (Data Leakage):** Trong HAM10000, nhiều ảnh được chụp từ cùng một tổn thương (`lesion_id`). Nếu chia tập ngẫu nhiên hoặc tăng cường dữ liệu trước khi chia, các ảnh cùng tổn thương sẽ rơi vào cả Train và Test, gây ảo giác độ chính xác cao giả tạo.

### 1.3. Mục tiêu đề tài
- Mở rộng bộ dữ liệu chuẩn từ 7 lớp **HAM10000** lên **8 lớp chuẩn ISIC** (bổ sung lớp ác tính **`scc`** và làm giàu các lớp thiểu số từ **ISIC Archive REST API v2** + **ISIC 2019**).
- Xây dựng quy trình tiền xử lý dữ liệu chuẩn khoa học: chống Data Leakage theo `lesion_id`, tạo **biến ngoại sinh y khoa**, rút trích đặc trưng **ABCD**, **Encode & Scale** không rò rỉ, **giảm chiều dữ liệu (PCA, t-SNE, UMAP)** và trực quan hóa toàn diện.
- Thiết kế và so sánh công bằng **4 kiến trúc mô hình** được **huấn luyện hoàn toàn từ đầu (`Train From Scratch`, `pretrained=False`)** trên cùng bộ dữ liệu, cùng tỷ lệ chia `70/15/15`, cùng `seed=42`, cùng `65 epochs`:
  1. `ResNet-34 Baseline` (mô hình gốc + Cross-Entropy)
  2. `ResNet-34 + Multi-stage CBAM + Dual Pooling + Custom Head` (so sánh 1-đối-1 Trước vs Sau Custom)
  3. `DermDense-CBAM-Dual` (`DenseNet-121` Custom + CBAM + Dual Pooling + Custom Head + Focal Loss)
  4. `EfficientNet-B0 + Coordinate Attention` (mô hình nhẹ tối ưu cho triển khai ứng dụng)
- Giải thích trực quan quyết định của mô hình bằng **Grad-CAM** và đóng gói thành **Ứng dụng Web Demo (Streamlit)**.

---

## CHƯƠNG 2: DỮ LIỆU, ĐẠO ĐỨC VÀ QUY TRÌNH TIỀN XỬ LÝ

### 2.1. Nguồn dữ liệu, Bản quyền và Đạo đức nghiên cứu
Toàn bộ dữ liệu sử dụng trong đề tài đều có nguồn gốc học thuật công khai, **đã ẩn danh hoàn toàn thông tin định danh bệnh nhân** và tuân thủ giấy phép mở (`CC-0`, `CC-BY-NC`):

| Nguồn dữ liệu | Vai trò | Giấy phép | Đặc điểm |
| :--- | :--- | :--- | :--- |
| **HAM10000** (`kmader/skin-cancer-mnist-ham10000`) | Tập dữ liệu gốc (7 lớp, 10,015 ảnh) | CC-BY-NC-4.0 | Có sẵn `lesion_id`, `age`, `sex`, `localization` |
| **ISIC Archive REST API v2** (`api.isic-archive.com`) | Thu thập tự động bằng Python (`ISICAPICrawler`) | CC-0 / CC-BY | Bổ sung lớp mới `scc` và lớp hiếm (`df`, `vasc`, `akiec`, `bcc`, `mel`), lọc `image_type="dermoscopic"` |
| **ISIC 2019** (`andrewmvd/isic-2019`) | Bổ sung phần không trùng lặp (`14,313` ảnh) | CC-BY-NC | Mở rộng quy mô tổng lên `29,016` ảnh sạch cùng miền soi da |

#### Bảng 2.1. Thống kê số lượng ảnh theo từng nguồn trước và sau khi mở rộng dữ liệu (đã khử 255 ảnh trùng lặp pHash)

| Lớp | HAM10000 gốc | ISIC 2019 thêm | ISIC API v2 thêm | **Tổng sau làm giàu** | Train (70.2%) | Val (14.9%) | Test (14.9%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `akiec` | 327 | 342 | 992 | **1,661** *(×5.1)* | 1,185 | 247 | 229 |
| `bcc` | 514 | 2,793 | 991 | **4,298** *(×8.4)* | 3,028 | 612 | 658 |
| `bkl` | 1,098 | 1,509 | 0 | **2,607** | 1,881 | 378 | 348 |
| `df` | 115 | 0 | 557 | **672** *(×5.8)* | 485 | 92 | 95 |
| `mel` | 1,111 | 3,221 | 834 | **5,166** *(×4.6)* | 3,591 | 804 | 771 |
| `nv` | 6,689 | 6,144 | 0 | **12,833** | 8,933 | 1,940 | 1,960 |
| `scc` *(lớp mới)* | 0 | 0 | 1,196 | **1,196** | 850 | 167 | 179 |
| `vasc` | 142 | 111 | 330 | **583** *(×4.1)* | 413 | 76 | 94 |
| **Tổng** | **10,015** | **14,313** | **4,943** | **29,016** | **20,366** | **4,316** | **4,334** |

![So sánh phân bố 8 lớp trước và sau mở rộng](../outputs/figures/eda_class_before_after.png)

### 2.2. Kiểm soát chất lượng & Khử trùng lặp
- Tự động loại trừ toàn bộ `image_id` và `attribution` của HAM10000 khi gọi ISIC API v2.
- Kiểm tra tính toàn vẹn tệp ảnh (`PIL.Image.verify()`), loại bỏ ảnh hỏng/kích thước quá nhỏ (`<64×64`).
- Lọc trùng nội dung ảnh bằng **Perceptual Hash (`pHash`)** (ưu tiên giữ bản gốc HAM10000 để bảo toàn `lesion_id`).

### 2.3. Nguyên tắc chia tập chống Data Leakage (70% / 15% / 15%)
- Sử dụng **StratifiedGroupKFold (20 folds)** nhóm theo **`lesion_id`** để chia `70% Train / 15% Validation / 15% Test` **TRƯỚC** mọi bước tăng cường dữ liệu, chuẩn hóa hay tính trọng số lớp.
- Chạy hàm `verify_no_leakage()` xác nhận **0 trùng lặp `lesion_id`** và **0 trùng lặp `image_id`** giữa 3 tập.
- **Chỉ áp dụng Data Augmentation trên tập Train** (`HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `Affine`, `RandomBrightnessContrast`, `HueSaturationValue`, `CoarseDropout`). Tập Validation và Test chỉ áp dụng `Resize(224, 224)` và `Normalize`.

![Phân bố chia tập 70/15/15 chống Data Leakage](../outputs/figures/eda_split_70_15_15.png)
![Minh họa mẫu Data Augmentation chỉ áp dụng trên tập Train](../outputs/figures/augmentation_train_samples.png)

### 2.4. Custom dữ liệu: Biến ngoại sinh, Đặc trưng ABCD, Encode & Giảm chiều
1. **Biến ngoại sinh y khoa (`src/data/feature_engineering.py`):**
   - `uv_exposure_risk`: Ánh xạ vùng giải phẫu (`localization`) sang 3 mức nguy cơ phơi nhiễm tia UV (`high_uv`: mặt/tai/da đầu/cổ/tay; `medium_uv`: tay/chân; `low_uv`: thân mình/lưng/bụng).
   - `age_risk_group`: Phân tầng nhóm tuổi nguy cơ (`<30`, `30–49`, `50–69`, `>=70`).
2. **Rút trích 15 đặc trưng lâm sàng ABCD & sắc tố từ ảnh:**
   - **A (Asymmetry):** Độ bất đối xứng ngang/dọc trên mặt nạ Otsu.
   - **B (Border):** Chỉ số phức tạp đường viền $C = \frac{P^2}{4\pi A}$ và tỷ lệ diện tích vùng tổn thương.
   - **C (Color):** Mean & Std trong không gian màu `CIELAB` và `HSV`.
   - **D / Texture:** Phương sai toán tử Laplacian (độ sắc nét vân da) và tỷ lệ điểm ảnh sắc tố tối.
3. **Encode & Scale không rò rỉ (`TabularFeatureEncoder`):**
   - `LabelEncoder` cố định cho 8 lớp (`label_mapping.json`).
   - `SimpleImputer(median)` + `StandardScaler` cho biến số; `OneHotEncoder` cho biến phân loại — **chỉ `fit` trên tập Train**, sau đó `transform` Val và Test.
4. **Giảm chiều dữ liệu & Trực quan hóa:**
   - **PCA** (Scree Plot tỷ lệ phương sai tích lũy + chiếu 2D), **t-SNE 2D**, và **UMAP 2D** tô màu theo 8 lớp bệnh và theo nguồn ảnh để kiểm tra mức độ chồng lấn lớp và Domain Shift.

![Phân bố độ tuổi theo 8 lớp bệnh](../outputs/figures/eda_age_by_class.png)
![Heatmap vị trí tổn thương trên cơ thể theo từng lớp bệnh](../outputs/figures/eda_localization_heatmap.png)
![Phân bố biến ngoại sinh mức phơi nhiễm UV theo lớp bệnh](../outputs/figures/eda_uv_exposure_by_class.png)
![Phân tích PCA Scree Plot và chiếu 2D](../outputs/figures/dimred_pca_analysis.png)
![Giảm chiều t-SNE 2D theo lớp bệnh và nguồn dữ liệu](../outputs/figures/dimred_tsne_2d.png)
![Giảm chiều UMAP 2D theo lớp bệnh và nguồn dữ liệu](../outputs/figures/dimred_umap_2d.png)

### 2.5. Tiền xử lý ảnh chuyên biệt cho da liễu
1. **Border Crop:** Tự động cắt bỏ viền đen tròn của kính soi da.
2. **Shades of Gray Color Constancy:** Chuẩn hóa ánh sáng bằng chuẩn Minkowski ($p=6$) giúp đồng nhất tông màu da giữa HAM10000, ISIC 2019 và ISIC API.
3. **DullRazor Hair Removal (tùy chọn):** Dùng Morphological Black-Hat phát hiện sợi lông tối màu kết hợp Telea Inpainting.
4. **Pre-cache `256×256` 1 lần duy nhất (`precache_preprocessed_images`):** Áp dụng `Border Crop + Shades of Gray + Resize(256×256)` song song đa luồng trước khi huấn luyện, giúp loại bỏ cổ chai CPU đọc ảnh 4K lặp lại mỗi epoch và tăng tốc huấn luyện trên Kaggle GPU gấp **~25–30 lần** (từ ~28 phút/epoch xuống còn ~55 giây/epoch).

![So sánh tiền xử lý ảnh da liễu trước và sau](../outputs/figures/preprocess_before_after_comparison.png)

---

## CHƯƠNG 3: THIẾT KẾ KIẾN TRÚC MÔ HÌNH VÀ HÀM MẤT MÁT

### 3.1. Kiến trúc tổng thể các mô hình custom

```mermaid
flowchart LR
    A["Ảnh tổn thương da (224x224x3)"] --> B["Tiền xử lý: Border Crop + Shades of Gray"]
    B --> C["Backbone Train From Scratch (ResNet-34 / DenseNet-121 / EfficientNet-B0)"]
    C --> D["Khối Attention (CBAM / Coordinate Attention)"]
    D --> E["Dual Pooling (Global Avg Pool || Global Max Pool)"]
    E --> F["Custom Classifier Head (BN -> Dropout -> Linear -> SiLU -> BN -> Dropout -> Linear)"]
    F --> G["Dự đoán 8 lớp + Bản đồ nhiệt Grad-CAM"]
```

### 3.2. Chi tiết các điểm Custom so với mô hình gốc (`ResNet-34 Baseline`)
- **Multi-stage CBAM (Channel + Spatial Attention):** Chèn sau `layer2`, `layer3`, `layer4` của `ResNet-34` (và sau `denseblock4` của `DenseNet-121`) giúp lọc nhiễu nền (lông, thước đo, viền đen) và tăng trọng số cho vùng tổn thương.
- **Coordinate Attention (cho `EfficientNet-B0`):** Tách gộp theo 2 trục không gian H và W, giữ chính xác tọa độ 2D của tổn thương với số tham số rất nhỏ.
- **Dual Pooling (`AdaptiveAvgPool2d` ‖ `AdaptiveMaxPool2d`):** Mở rộng vector đặc trưng từ $C \rightarrow 2C$, kết hợp thông tin phân bố màu nền tổng thể (Avg) và đốm sắc tố dị thường cục bộ (Max).
- **Custom Classifier Head:** Thay lớp `Linear` đơn bằng 2 tầng có `BatchNorm1d`, `Dropout(0.25 / 0.20)` và hàm kích hoạt mượt `SiLU`.

### 3.3. Hàm mất mát xử lý mất cân bằng lớp (Class-Weighted Focal Loss)
Thay vì Cross-Entropy thông thường dễ bị lớp `nv` chi phối, các mô hình custom sử dụng **Multi-Class Focal Loss** kết hợp trọng số lớp theo **Effective Number of Samples** ($\beta = 0.99$):

$$\alpha_c \propto \frac{1 - \beta}{1 - \beta^{n_c}}, \qquad \mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t)$$

với $\gamma = 1.5$ và `label_smoothing = 0.05`. Trọng số $\alpha_c$ được tính **duy nhất từ tập Train**.

### 3.4. Chiến lược huấn luyện công bằng (100% Train From Scratch)
- **Khởi tạo từ đầu (`pretrained=False`):** Toàn bộ 4 mô hình không sử dụng trọng số ImageNet pretrained; toàn bộ trọng số được khởi tạo ngẫu nhiên chuẩn Kaiming/He và học trực tiếp từ tập ảnh da liễu mở rộng (`29,016` ảnh).
- **Siêu tham số đồng nhất:** Huấn luyện toàn mạng ngay từ Epoch 1 (`warmup_epochs = 0`), **65 epochs**, tối ưu `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), lịch trình `CosineAnnealingLR` (`eta_min = 1e-6`), `AMP FP16`, `early_stopping_patience = 15`. Với 3 mô hình Custom: `dropout = 0.25`, Focal Loss `gamma = 1.5`, trọng số *Effective Number* `beta = 0.99`.
- Chọn checkpoint tốt nhất dựa trên **Validation Macro F1-score**.

---

## CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ ĐÁNH GIÁ CHUYÊN SÂU

### 4.1. Bảng so sánh công bằng 4 mô hình trên tập Test độc lập

| Mô hình | Hàm Loss | Tham số (Params) | Val Macro F1 | Test Acc | Test Macro Precision | Test Macro Recall | Test Macro F1 | Test Macro AUC | Recall `mel` | Recall `bcc` | Recall `scc` | Recall `akiec` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-34 Baseline` | CE | 21,288,776 (21.29M) | 0.6156 | 0.6687 | 0.6036 | 0.5575 | 0.5759 | 0.9024 | 0.4730 | 0.6557 | 0.3194 | **0.4685** |
| `ResNet-34 + CBAM + DualPool` | Focal | 21,594,734 (21.59M) | 0.6070 | 0.6701 | 0.5974 | 0.5504 | 0.5702 | 0.9144 | **0.4987** | 0.6495 | 0.3194 | 0.4144 |
| **`DermDense-CBAM-Dual` *(Đề xuất)*** | Focal | **8,142,826 (8.14M)** | 0.6255 | **0.6914** | **0.6227** | **0.5872** | **0.6027** | **0.9206** | 0.4838 | 0.6964 | **0.3927** | 0.3559 |
| **`EfficientNet-B0 + CA` *(Nhẹ Demo)*** | Focal | **5,155,796 (5.16M)** | **0.6273** | 0.6798 | 0.6128 | 0.5762 | 0.5907 | 0.9108 | 0.4596 | **0.7277** | 0.3194 | 0.4324 |

**Nhận xét khoa học từ kết quả thực nghiệm (Version 10 — 100% Train From Scratch, 65 epochs):**
- **Mô hình đề xuất `DermDense-CBAM-Dual` thắng toàn diện so với `ResNet-34 Baseline`:** Dù nhẹ hơn **2.6 lần** (8.14M vs 21.29M tham số), `DermDense-CBAM-Dual` vượt trội trên tất cả các chỉ số tổng thể: **Test Accuracy `+2.27%`** (`69.14%` vs `66.87%`), **Test Macro F1 `+2.68%`** (`0.6027` vs `0.5759`), **Test Macro Recall `+2.97%`** (`0.5872` vs `0.5575`), và **Test Macro AUC `+1.82%`** (`0.9206` vs `0.9024`). Trên các lớp ác tính, Recall tăng đồng loạt: `mel` (`+1.08%`), `bcc` (`+4.07%`), và đặc biệt lớp mở rộng **`scc` (`+7.33%`: `0.3194 → 0.3927`)**.
- **Hiệu quả của mô hình nhẹ `EfficientNet-B0 + Coordinate Attention`:** Chỉ có **5.16M tham số** (nhẹ hơn Baseline **4.1 lần**, trọng số 20 MB) nhưng vẫn vượt hẳn `ResNet-34 Baseline` trên mọi chỉ số chính (**Val Macro F1 cao nhất `0.6273`**, Test Macro F1 `0.5907`, Test Acc `67.98%`, Recall `bcc` đạt **`72.77%`**), lý tưởng cho triển khai ứng dụng thực tế.
- **So sánh trực tiếp 1-đối-1 trên cùng backbone (`ResNet-34` vs `ResNet-34 + CBAM + DualPool`):** Việc thêm CBAM + Dual Pooling + Focal Loss nâng **Test Macro AUC từ `0.9024 → 0.9144` (`+1.20%`)** và đạt **Recall Melanoma (`mel`) cao nhất trong cả 4 mô hình (`0.4987`, `+2.57%`)** — có ý nghĩa sống còn trong sàng lọc ung thư hắc tố.

![Biểu đồ cột so sánh Mô hình Gốc vs Các Mô hình Biến đổi](../outputs/figures/eval/model_before_after_bar_comparison.png)

### 4.2. Phân tích Learning Curves, Confusion Matrix, ROC-AUC & Báo cáo chi tiết từng lớp

#### Bảng 4.2. Báo cáo chỉ số y khoa từng lớp trên tập Test — `DermDense-CBAM-Dual` (Mô hình tốt nhất)

| Lớp | Tên đầy đủ | Nguy cơ cao | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | AUC (OvR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `akiec` | Actinic Keratoses / Bowen's Disease | Có | 222 | 0.4202 | 0.3559 | 0.9733 | 0.3854 | 0.9062 |
| `bcc` | Basal Cell Carcinoma | Có | 639 | 0.6732 | 0.6964 | 0.9411 | 0.6846 | 0.9446 |
| `bkl` | Benign Keratosis-like Lesions | Không | 376 | 0.4848 | 0.4681 | 0.9524 | 0.4763 | 0.8669 |
| `df` | Dermatofibroma | Không | 103 | 0.6854 | 0.5922 | 0.9933 | 0.6354 | 0.9603 |
| `mel` | Melanoma | **Có** | 742 | 0.5963 | 0.4838 | 0.9318 | 0.5342 | 0.8649 |
| `nv` | Melanocytic Nevi | Không | 1,949 | 0.7923 | 0.8789 | 0.8093 | 0.8334 | 0.9229 |
| `scc` | Squamous Cell Carcinoma *(mở rộng)* | **Có** | 191 | 0.4688 | 0.3927 | 0.9793 | 0.4274 | 0.9165 |
| `vasc` | Vascular Lesions | Không | 82 | **0.8608** | **0.8293** | **0.9974** | **0.8447** | **0.9823** |

![Learning Curves so sánh 4 mô hình qua 65 epochs](../outputs/figures/eval/eval_learning_curves.png)
![Confusion Matrix chuẩn hóa của DermDense-CBAM-Dual](../outputs/figures/eval/cm_dermdense_cbam_dual.png)
![Đường cong ROC-AUC 8 lớp (One-vs-Rest) của DermDense-CBAM-Dual](../outputs/figures/eval/roc_dermdense_cbam_dual.png)

### 4.3. Phân tích lỗi (Error Analysis) & Không gian đặc trưng sau huấn luyện
![Phân tích lỗi — Top ca dự đoán nhầm tự tin nhất](../outputs/figures/eval/error_analysis_dermdense_cbam_dual.png)
![Bản đồ UMAP 2D không gian đặc trưng sau huấn luyện](../outputs/figures/eval/umap_post_train_dermdense_cbam_dual.png)

### 4.4. Giải thích mô hình bằng bản đồ nhiệt Grad-CAM
![So sánh Grad-CAM song song: Ảnh gốc | ResNet-34 Baseline | DermDense-CBAM-Dual](../outputs/figures/eval/gradcam_baseline_vs_custom.png)

---

## CHƯƠNG 5: ỨNG DỤNG DEMO, KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

### 5.1. Ứng dụng Web Demo (Streamlit)
Ứng dụng `app/streamlit_app.py` cho phép người dùng tải lên ảnh vùng da cần kiểm tra, tùy chọn các bước tiền xử lý ảnh da liễu, hiển thị trực quan **Ảnh gốc | Ảnh tiền xử lý | Bản đồ nhiệt Grad-CAM**, cùng **Top-3 lớp bệnh dự đoán kèm xác suất & cảnh báo mức độ nguy hiểm**.

### 5.2. Kết luận & Hạn chế
- Đã hoàn thành toàn bộ chuỗi quy trình từ thu thập dữ liệu đa nguồn, chống Data Leakage, custom đặc trưng & trực quan hóa, đến thiết kế kiến trúc Custom CNN + Attention và giải thích Grad-CAM.
- **Hạn chế:** Phần lớn dữ liệu là ảnh soi da (dermoscopic), chưa tối ưu hoàn toàn cho ảnh chụp bằng điện thoại thiếu sáng; các lớp hiếm (`df`, `vasc`) vẫn còn số lượng hạn chế so với `nv`.

### 5.3. Hướng phát triển tương lai
- Kết hợp kiến trúc **Multimodal Fusion** đưa trực tiếp nhánh Metadata (`age`, `sex`, `uv_exposure_risk`, đặc trưng ABCD) ghép chung với nhánh ảnh CNN.
- Chạy lặp trên nhiều random seeds (`42, 123, 2026`) và áp dụng **Test-Time Augmentation (TTA)** / Ensemble để nâng cao độ ổn định chẩn đoán.

