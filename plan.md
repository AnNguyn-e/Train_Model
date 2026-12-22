# Kế Hoạch Thực Hiện Đồ Án: Nhận Diện Bệnh Về Da (Skin Lesion Classification)

> **Môn học:** Học máy và ứng dụng (Cá nhân thực hiện — Khung thời gian: 14 ngày)  
> **Môi trường huấn luyện:** Kaggle Notebook (GPU miễn phí: Tesla T4 x2 / P100)  
> **Bộ dữ liệu:** 8 lớp chuẩn ISIC — HAM10000 (7 lớp gốc) + mở rộng lớp `scc` & bổ sung lớp thiểu số từ ISIC Archive API / ISIC 2019  
> **Đầu vào mô hình (Lõi chính):** Mức A — Mô hình CNN nhận đầu vào ảnh (so sánh công bằng 3 mô hình); Metadata + Biến ngoại sinh + ABCD dùng cho EDA, Encode, Giảm chiều (PCA/t-SNE/UMAP) & Trực quan hóa *(Multimodal là Ablation tùy chọn)*  
> **Sản phẩm cuối kỳ:** Báo cáo (đầy đủ đồ thị, biểu đồ trực quan, bản đồ Grad-CAM/UMAP/vị trí tổn thương) + Ứng dụng Demo (Streamlit/Gradio)  
> **File theo dõi tiến độ & nhật ký:** [memory.md](./memory.md)

---

## 0. Nguyên Tắc Bắt Buộc (Khoa Học, Đạo Đức & Cộng Tác)

- **Checkpoint ở mọi bước:** Trước khi thực hiện bất kỳ giai đoạn/bước nào hoặc chuyển bước tiếp theo, hệ thống luôn dừng lại hỏi ý kiến và cùng thảo luận với bạn.
- **Chống Data Leakage tuyệt đối:** **Chia Train / Validation / Test TRƯỚC**, rồi mới áp dụng tăng cường dữ liệu (**chỉ augment tập Train**). Chia theo mã bệnh nhân / `lesion_id` để cùng một người/tổn thương không bao giờ xuất hiện ở cả Train và Test.
- **So sánh công bằng giữa 4 mô hình Custom:** Cả 4 kiến trúc (`MobileNetV3-Large + CA`, `ResNet-34 + CBAM`, `DermDense-CBAM-Dual`, `EfficientNet-B0 + CA`) dùng chung bộ dữ liệu `29.016` ảnh sạch, cùng file chia `70/15/15` theo `lesion_id`, cùng `90 epochs` (EMA + MixUp/CutMix + Mix Taper), cùng `pretrained=False` (100% Train from Scratch) và cùng `seed = 42`.
- **Chỉ số đánh giá chuẩn y khoa:** Báo cáo đầy đủ **Accuracy, Precision, Recall, Macro F1-score, AUC-ROC, Confusion Matrix, Grad-CAM**; đặc biệt chú trọng **Recall của các lớp ung thư nguy hiểm (`mel`, `bcc`, `scc`, `akiec`)**.
- **Đạo đức, bản quyền & miễn trừ trách nhiệm:** Dữ liệu thu thập phải có nguồn rõ ràng, giấy phép mở hợp pháp (ISIC Archive CC0/CC-BY), đã ẩn danh bệnh nhân. Ghi rõ trong báo cáo và giao diện Demo: *Hệ thống chỉ phục vụ mục đích nghiên cứu/học tập, không thay thế chẩn đoán của bác sĩ chuyên khoa.*
- **Cập nhật bộ nhớ liên tục:** Mọi quyết định và kết quả được lưu ngay vào [memory.md](./memory.md).

---

## Tổng Quan Lộ Trình Thực Hiện (Gợi Ý Khung 14 Ngày)

| Giai đoạn | Tên giai đoạn | Thời gian dự kiến | Mục tiêu chính | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| **Giai đoạn 0** | Khởi tạo & Chốt phạm vi đề tài | Ngày 1 | Chốt phạm vi 8 lớp, mức A, khởi tạo cấu trúc thư mục & môi trường | ✅ Hoàn thành |
| **Giai đoạn 1** | Thu thập & Mở rộng dữ liệu | Ngày 1–2 | Lấy HAM10000 + thu thập `scc` & lớp hiếm từ ISIC Archive API / ISIC 2019, lọc trùng `pHash` (29.016 ảnh) | ✅ Hoàn thành |
| **Giai đoạn 2** | EDA, Trực quan hóa, Custom & Tiền xử lý | Ngày 3–4 | EDA, biến ngoại sinh, encode, giảm chiều (PCA/t-SNE/UMAP), chia split theo `lesion_id` trước khi augment | ✅ Hoàn thành |
| **Giai đoạn 3** | Thiết kế 4 Kiến trúc Custom | Ngày 5 | Chốt 4 mô hình (`MobileNetV3-Large+CA`, `ResNet-34+CBAM`, `DermDense-CBAM-Dual`, `EfficientNet-B0+CA`) + Focal Loss + khung train chung | ✅ Hoàn thành |
| **Giai đoạn 4** | Huấn luyện 100% From Scratch trên Kaggle P100 | Ngày 6–9 | Train đồng nhất 4 mô hình Custom (Version 12 — 90 epochs, EMA + MixUp/CutMix + Mix Taper) | ✅ Hoàn thành |
| **Giai đoạn 5** | Đánh giá chuyên sâu, Deep Benchmark & Grad-CAM | Ngày 10–11 | 4-view TTA, Soft-Voting Ensemble, 4 CM, ROC-AUC, Pairwise, Conf ≥ 0.80, Grad-CAM, UMAP sau train | ✅ Hoàn thành |
| **Giai đoạn 6** | Ứng dụng Demo Pro & Báo cáo cuối kỳ | Ngày 12–14 | Web Demo Streamlit so sánh song song 4 mô hình + Báo cáo Word (`.docx`) + Slide + GitHub | ✅ Hoàn thành |

---

## Chi Tiết Từng Giai Đoạn & Từng Bước

### Giai đoạn 0: Khởi tạo & Chốt phạm vi đề tài

#### Bước 0.1: Xác định yêu cầu và phạm vi đồ án
- **Mục tiêu:** Thống nhất rõ đầu ra bắt buộc của môn học để phân bổ công sức hợp lý.
- **Nội dung cần thảo luận & chốt:**
  1. **Bài toán phân loại:** Giữ nguyên **7 lớp của HAM10000** (`nv`, `mel`, `bkl`, `bcc`, `akiec`, `vasc`, `df`) và dùng dữ liệu ngoài để làm giàu/cân bằng 7 lớp này, hay mở rộng thêm lớp bệnh mới ngoài HAM10000?
  2. **Sản phẩm cuối cùng:** Có cần xây dựng **Web/App Demo** (ví dụ Streamlit / Gradio / web app) để tích hợp model hay chỉ dừng ở nghiên cứu + Kaggle Notebook + báo cáo?
  3. **Ràng buộc phần cứng & thời gian:** Dùng Kaggle GPU (giới hạn ~30 giờ GPU/tuần, tối đa 12 giờ/phiên) — cần dự trù số lượng thí nghiệm hợp lý.
  4. **Yêu cầu cụ thể của giảng viên về dữ liệu cào thêm:** Cần tự viết script crawl/gọi API minh chứng trong báo cáo hay chỉ cần bổ sung nguồn dữ liệu bên ngoài?
- **Đầu ra:** Bản chốt phạm vi đề tài lưu trong `memory.md`.
- **Checkpoint:** Hỏi ý kiến bạn và chốt toàn bộ 4 câu hỏi trên trước khi sang Bước 0.2.

#### Bước 0.2: Thiết lập cấu trúc thư mục dự án & quy chuẩn Kaggle
- **Mục tiêu:** Chuẩn hóa cấu trúc workspace cục bộ (`Train_Model/`) và cách đồng bộ dữ liệu/notebook lên Kaggle.
- **Đầu việc:**
  - Thống nhất cấu trúc thư mục đề xuất:
    - `data/` (lưu metadata mẫu, script cào dữ liệu, dữ liệu cào về trước khi upload lên Kaggle Dataset)
    - `src/` (code tiền xử lý, dataset, custom model, loss, gradcam dạng module sạch)
    - `notebooks/` (notebook chạy trên Kaggle)
    - `outputs/` (lưu log, biểu đồ, bảng kết quả, ảnh Grad-CAM cho báo cáo)
    - `app/` (nếu có làm demo ứng dụng)
  - Thống nhất Framework sử dụng: **PyTorch + `timm` + `albumentations`** (chuẩn nhất cho custom architecture, custom loss và Grad-CAM).
- **Checkpoint:** Xác nhận cấu trúc thư mục & framework trước khi khởi tạo.

---

### Giai đoạn 1: Thu thập & Mở rộng dữ liệu (HAM10000 + Dữ liệu ngoài)

#### Bước 1.1: Khảo sát tập dữ liệu gốc HAM10000 trên Kaggle
- **Mục tiêu:** Hiểu rõ cấu trúc HAM10000 (10,015 ảnh, 7 lớp) để biết chính xác lớp nào đang thiếu dữ liệu nặng nhất.
- **Thông tin nền về phân bố 7 lớp HAM10000:**
  - `nv` (Melanocytic nevi — Nốt ruồi lành tính): ~6,705 ảnh (~67%) → **Chiếm đa số tuyệt đối**
  - `mel` (Melanoma — Ung thư hắc tố): ~1,113 ảnh (~11.1%) → **Nguy hiểm nhất, cần Recall cao**
  - `bkl` (Benign keratosis-like lesions): ~1,099 ảnh (~11.0%)
  - `bcc` (Basal cell carcinoma): ~514 ảnh (~5.1%)
  - `akiec` (Actinic keratoses / Bowen's): ~327 ảnh (~3.3%)
  - `vasc` (Vascular lesions): ~142 ảnh (~1.4%) → **Rất ít**
  - `df` (Dermatofibroma): ~115 ảnh (~1.1%) → **Ít nhất**
- **Đầu việc:** Chọn nguồn Kaggle Dataset chuẩn cho HAM10000 (`kmader/skin-cancer-mnist-ham10000` hoặc tương đương), kiểm tra cấu trúc file `HAM10000_metadata.csv`.

#### Bước 1.2: Thảo luận & Chọn nguồn thu thập / cào dữ liệu bên ngoài
- **Mục tiêu:** Bổ sung dữ liệu chất lượng cao, có nhãn y khoa đáng tin cậy (ưu tiên bù cho các lớp thiểu số `df`, `vasc`, `akiec`, `bcc`, `mel` hoặc tăng độ đa dạng ảnh lâm sàng).
- **Các phương án thu thập dữ liệu để bạn lựa chọn (có thể kết hợp):**
  1. **Phương án A — Thu thập tự động qua ISIC Archive API (Khuyên dùng hàng đầu):**
     - ISIC (International Skin Imaging Collaboration) cung cấp REST API công khai (`api.isic-archive.com/api/v2/images/`).
     - **Ưu điểm:** Ảnh da liễu chuẩn, có nhãn chẩn đoán xác thực bởi bác sĩ/sinh thiết (`diagnosis`), có thể viết script Python gọi API lọc đúng các lớp thiểu số (`dermatofibroma`, `vascular lesion`, `actinic keratosis`, `basal cell carcinoma`, `melanoma`) và **loại trừ các ảnh thuộc bộ HAM10000** để không bị trùng lặp!
  2. **Phương án B — Cào dữ liệu web từ DermNet NZ (`dermnetnz.org`):**
     - **Ưu điểm:** Minh họa rõ kỹ thuật web scraping (BeautifulSoup / requests), ảnh lâm sàng chụp thực tế (khác ảnh soi da dermoscopy của HAM10000), rất hữu ích nếu muốn model tổng quát tốt hơn khi demo với ảnh thường.
     - **Lưu ý:** Cần ánh xạ nhãn cẩn thận về 7 lớp của HAM10000, lọc bỏ ảnh dính chữ/watermark, tuân thủ rate-limit (`time.sleep`) và chỉ phục vụ nghiên cứu học thuật.
  3. **Phương án C — Kết hợp bộ dữ liệu công khai bổ sung trên Kaggle / GitHub:**
     - **PAD-UFES-20:** Ảnh tổn thương da chụp bằng smartphone (rất hợp nếu làm demo app thực tế).
     - **ISIC 2019 / BCN20000:** Tập lớn cùng chuẩn ISIC (lưu ý phải lọc bỏ phần giao với HAM10000).
- **Checkpoint:** Thảo luận chọn phương án thu thập (A, B, C hay kết hợp A+B) và số lượng ảnh mục tiêu cho từng lớp trước khi viết script.

#### Bước 1.3: Viết script thu thập/cào dữ liệu & Kiểm soát chất lượng ban đầu
- **Mục tiêu:** Tự động hóa quá trình tải ảnh + lưu metadata nguồn gốc rõ ràng (`external_metadata.csv`).
- **Đầu việc:**
  - Viết script Python tải ảnh + metadata theo đúng phương án đã chọn.
  - Kiểm tra tự động: ảnh bị hỏng (corrupt), kích thước quá nhỏ, trùng lặp MD5/Perceptual Hash (pHash) với chính nó và với HAM10000.
  - Đóng gói dữ liệu cào thêm thành **Kaggle Dataset riêng** (hoặc tải trực tiếp trong notebook) để gắn vào Kaggle cùng HAM10000.
- **Checkpoint:** Kiểm tra thống kê số lượng ảnh thu thập được theo từng lớp và xác nhận trước khi chuyển sang Giai đoạn 2.

---

### Giai đoạn 2: Khám phá, Trực quan hóa, Custom & Tiền xử lý dữ liệu (EDA, Feature Engineering & Preprocessing)

#### Bước 2.1: Phân tích dữ liệu khám phá (EDA) & Trực quan hóa dữ liệu chuyên sâu (Bắt buộc cho báo cáo)
- **Mục tiêu:** Hiểu tường tận đặc điểm dữ liệu sau khi gộp HAM10000 + dữ liệu mở rộng, đồng thời tạo bộ biểu đồ trực quan chất lượng cao (300 DPI) phục vụ báo cáo cuối kỳ.
- **Các biểu đồ & trực quan hóa cần thực hiện:**
  1. **Phân bố lớp (Class Distribution):** Biểu đồ cột / donut so sánh số lượng & tỷ lệ từng lớp **trước và sau khi mở rộng dữ liệu**.
  2. **Kiểm tra trùng lặp `lesion_id`:** Thống kê số lượng tổn thương duy nhất vs số ảnh trong HAM10000 để chứng minh sự cần thiết của Group-aware Split (chống Data Leakage).
  3. **Trực quan hóa ảnh mẫu & nhiễu:** Lưới ảnh đại diện cho từng lớp bệnh (nhận diện lông, thước đo, viền đen kính soi da, sự khác biệt giữa ảnh dermoscopy và ảnh lâm sàng).
  4. **Phân bố metadata lâm sàng theo từng bệnh:**
     - Boxplot / Violin plot phân bố **độ tuổi (`age`)** theo từng nhóm bệnh.
     - Stacked bar / Heatmap phân bố **giới tính (`sex`)** và **vị trí tổn thương trên cơ thể (`localization`)** theo từng bệnh (Bản đồ phân bố tổn thương theo vùng cơ thể).
  5. **Phân bố đặc trưng ảnh & Domain Shift:** Histogram không gian màu (RGB / HSV / CIELAB), độ sáng, độ tương phản và độ phân giải giữa HAM10000 và dữ liệu cào ngoài.
- **Checkpoint:** Xem bộ biểu đồ EDA và cùng phân tích các vấn đề phát hiện được.

#### Bước 2.2: Custom dữ liệu, Tạo biến ngoại sinh & Encode dữ liệu (Feature Engineering & Encoding)
- **Mục tiêu:** Làm giàu thông tin đầu vào bằng các đặc trưng có ý nghĩa y khoa và chuẩn hóa dữ liệu dạng bảng (tabular/metadata) song song với dữ liệu ảnh.
- **Các hướng Custom dữ liệu & Biến ngoại sinh đề xuất (cùng thảo luận chọn áp dụng):**
  1. **Xử lý giá trị thiếu (Imputation):** Điền giá trị thiếu ở `age` (theo median từng lớp hoặc KNN Imputer), `sex` và `localization` (nhãn `unknown`).
  2. **Thêm biến ngoại sinh & biến dẫn xuất y khoa (Exogenous / Derived Features):**
     - `uv_exposure_risk` *(Nguy cơ phơi nhiễm tia UV theo vùng cơ thể)*: Ánh xạ từ `localization` thành 3 mức (`High UV`: face, ear, scalp, neck, hand; `Medium UV`: upper/lower extremity; `Low UV`: trunk, back, abdomen, chest, genital) — rất có giá trị chẩn đoán ung thư da do nắng (`akiec`, `bcc`, `scc`, `mel`).
     - `age_risk_group` *(Nhóm tuổi nguy cơ)*: Rời rạc hóa tuổi thành các nhóm lâm sàng (`<30`, `30-49`, `50-69`, `>=70`).
     - `clinical_abcd_features` *(Đặc trưng hình thái & sắc tố rút trích từ ảnh)*: Độ bất đối xứng (Asymmetry), độ bất thường màu sắc (Color moments trong không gian HSV/Lab: mean, std, skewness), độ sắc nét/vân da (Texture — GLCM / Laplacian variance), tỷ lệ diện tích vùng tối.
     - `image_modality` / `data_source` *(Nguồn & loại ảnh)*: Phân biệt ảnh soi da (`dermoscopy`) vs ảnh chụp thường (`clinical`) để kiểm soát Domain Shift.
  3. **Encode dữ liệu (Data Encoding & Scaling):**
     - **Nhãn đầu ra (`dx`):** `LabelEncoder` (ánh xạ sang số nguyên `0..K-1`, lưu file `label_mapping.json` để dùng lại cho inference & demo).
     - **Biến phân loại (`sex`, `localization`, `uv_exposure_risk`, `age_risk_group`):** `OneHotEncoder` (cho mô hình tuyến tính/MLP/PCA) hoặc `Ordinal/Embedding` (cho nhánh Tabular trong mạng Multimodal).
     - **Biến số liên tục (`age`, các chỉ số ABCD/màu sắc):** Chuẩn hóa bằng `StandardScaler` / `RobustScaler` *(lưu ý: chỉ `fit` trên tập Train, sau đó `transform` trên Val/Test để chống rò rỉ dữ liệu)*.
- **Checkpoint:** Chốt danh sách biến ngoại sinh, phương pháp Encode và quyết định xem có đưa nhánh Tabular/Metadata vào mô hình (Multimodal Fusion) hay chỉ dùng cho EDA + phân tích bổ trợ.

#### Bước 2.3: Giảm chiều dữ liệu & Trực quan hóa không gian đặc trưng (Dimensionality Reduction)
- **Mục tiêu:** Phân tích cấu trúc phân cụm của các lớp bệnh, phát hiện mẫu ngoại lai (outliers) hoặc nhãn nhiễu, và tạo bản đồ phân bố không gian đặc trưng cực đẹp cho báo cáo.
- **Kỹ thuật thực hiện:**
  - **PCA (Principal Component Analysis):** Giảm chiều dữ liệu đặc trưng bảng (metadata + ABCD features) và đặc trưng ảnh (trích xuất từ pretrained backbone), vẽ biểu đồ **Explained Variance Ratio** (Scree Plot) để xem bao nhiêu thành phần chính giữ được 90–95% phương sai.
  - **t-SNE và UMAP (2D / 3D):** Chiếu không gian đặc trưng nhiều chiều xuống bản đồ 2D theo từng lớp bệnh để:
    - Kiểm tra mức độ chồng lấn giữa các lớp khó (ví dụ `mel` vs `nv` vs `bkl`).
    - Kiểm tra **Domain Shift** (tô màu theo nguồn dữ liệu: HAM10000 vs Dữ liệu cào ngoài xem chúng có nằm tách biệt thành 2 cụm hay hòa trộn tốt).
    - Sau khi train xong (ở Giai đoạn 5), vẽ lại bản đồ **t-SNE / UMAP sau huấn luyện** để so sánh trực quan Trước vs Sau khi học!
- **Checkpoint:** Xem bản đồ PCA / t-SNE / UMAP và thảo luận phát hiện về chồng lấn lớp / outlier.

#### Bước 2.4: Chiến lược chia tập Train / Validation / Test (Chống Data Leakage)
- **Mục tiêu:** Đảm bảo đánh giá công bằng, trung thực và chuẩn khoa học.
- **Nguyên tắc quan trọng cần thảo luận:**
  - Chia dữ liệu theo **StratifiedGroupKFold** (hoặc Group-aware Stratified Split) dựa trên `lesion_id` để tất cả ảnh của cùng 1 tổn thương chỉ nằm ở 1 tập duy nhất.
  - **Tập Test (Hold-out Test Set):** Giữ cố định 15%–20% (đủ tất cả các lớp đã chốt, chưa qua oversampling) làm thước đo chuẩn; không để bất kỳ mẫu trùng lặp nào lọt giữa Train và Test.
- **Checkpoint:** Chốt tỷ lệ chia tập (ví dụ 70/15/15 hoặc 5-Fold CV) và cách phân bổ dữ liệu mở rộng.

#### Bước 2.5: Tiền xử lý ảnh chuyên biệt cho da liễu & Data Augmentation
- **Mục tiêu:** Giảm nhiễu nền mà không làm mất đặc trưng vi mô (viền, sắc tố, vân da) và tăng khả năng tổng quát hóa.
- **Các kỹ thuật tiền xử lý ảnh cần thử nghiệm & trực quan hóa Trước/Sau:**
  1. **Resize & Crop chuẩn:** Crop viền đen kính soi da (nếu có) → Resize về kích thước đồng nhất (`224x224` hoặc `256x256` / `300x300` tùy model).
  2. **Khử nhiễu lông (Hair Removal — DullRazor):** Dùng Morphological Black-Hat phát hiện sợi lông tối màu + Telea Inpainting. *(Test trực quan trên 10–20 ảnh mẫu trước khi áp dụng đại trà)*.
  3. **Chuẩn hóa màu sắc (Color Constancy — Shades of Gray):** Giảm lệch ánh sáng giữa ảnh HAM10000 và ảnh cào ngoài.
  4. **Chuẩn hóa pixel:** Normalize theo mean/std của ImageNet.
- **Data Augmentation (Albumentations):**
  - Hình học: `HorizontalFlip`, `VerticalFlip`, `RandomRotate90`, `ShiftScaleRotate`.
  - Ánh sáng/Màu sắc nhẹ: `RandomBrightnessContrast`, `HueSaturationValue` (nhẹ để không làm sai sắc tố bệnh).
  - Chống overfitting nền: `CoarseDropout` (Cutout nhẹ).
  - Cân bằng batch (tùy chọn): `WeightedRandomSampler` hoặc xử lý qua hàm Loss.
- **Checkpoint:** Xem ảnh so sánh Trước / Sau tiền xử lý + ảnh Augmentation mẫu và chốt pipeline cuối cùng trước khi sang Giai đoạn 3.

---

### Giai đoạn 3: Thiết kế Kiến trúc Baseline & Custom Model

#### Bước 3.1: So sánh & Chốt kiến trúc Custom Model
- **Mục tiêu:** Tìm hiểu sâu, cân nhắc ưu/nhược điểm theo mục tiêu đồ án và chọn kiến trúc chính + kiến trúc so sánh.
- **3 ứng viên chính để cùng thảo luận chi tiết:**
  1. **DenseNet-121 Custom:**
     - *Điểm mạnh:* Tái sử dụng đặc trưng tầng nông (màu sắc, viền) đến tầng sâu (hình thái), ít tham số, rất mạnh trên ảnh y tế.
     - *Hướng custom:* **Dual Pooling** (`GlobalAvgPool2d` nối song song `GlobalMaxPool2d`) + **Custom Classifier Head** (`BatchNorm1d -> Dropout(0.4) -> Linear -> SiLU -> BatchNorm1d -> Dropout(0.3) -> Linear`) + tùy chọn chèn **CBAM / SE** trước đầu ra.
  2. **ResNet-34 / ResNet-50 + CBAM:**
     - *Điểm mạnh:* Hội tụ ổn định, dễ giải thích cơ chế chống nhiễu nền.
     - *Hướng custom:* Chèn **CBAM (Channel Attention + Spatial Attention)** vào cuối các Residual Block để tập trung vào vùng tổn thương và bỏ qua lông/thước đo/viền.
  3. **MobileNetV3-Large / EfficientNet-B0 + Coordinate Attention:**
     - *Điểm mạnh:* Rất nhẹ, tốc độ suy luận nhanh, cực kỳ phù hợp nếu đồ án nhấn mạnh vào **ứng dụng web/mobile thực tế**.
     - *Hướng custom:* Thay/thêm **Coordinate Attention** (giữ thông tin tọa độ không gian 2 chiều với chi phí tính toán thấp) + tối ưu Classifier Head.
- **Chiến lược thực nghiệm ăn điểm cao:**
  - Chọn **1 mô hình Baseline chuẩn** (chưa custom, dùng Cross-Entropy thường).
  - Chọn **1 mô hình Custom chủ lực** (áp dụng đầy đủ cải tiến kiến trúc + hàm Loss chuyên biệt).
  - (Tùy chọn) Chọn thêm **1 mô hình thứ 2** (ví dụ DenseNet-121 Custom vs ResNet-34+CBAM hoặc EfficientNet-B0+CA) để so sánh đánh đổi giữa **Độ chính xác (Accuracy/Macro F1)** và **Tốc độ/Kích thước (FPS, Params, FLOPs)**.
- **Checkpoint:** Thảo luận chi tiết và chốt phương án kiến trúc cuối cùng.

#### Bước 3.2: Thiết kế hàm Loss cho bài toán mất cân bằng lớp
- **Mục tiêu:** Giải quyết tình trạng lớp `nv` chiếm ~67% làm mô hình bỏ qua các lớp hiếm và nguy hiểm (`mel`, `df`, `vasc`, `akiec`).
- **Phương án thảo luận:**
  - **Class-Weighted Cross-Entropy:** Gán trọng số nghịch đảo tần suất lớp (hoặc Effective Number of Samples — Class-Balanced Weight).
  - **Focal Loss (`alpha`, `gamma=2.0`):** Giảm trọng số các mẫu dễ đoán (phần lớn `nv`), tập trung gradient vào các mẫu khó và lớp thiểu số.
  - **Focal Loss + Class Weights (alpha theo tần suất lớp)** hoặc **Cross-Entropy + Label Smoothing (0.05–0.1)**.
- **Checkpoint:** Chốt hàm Loss cho Baseline và Custom Model.

#### Bước 3.3: Thiết kế chiến lược huấn luyện (Training Strategy) trên Kaggle
- **Mục tiêu:** Tối ưu thời gian GPU Kaggle và đạt hội tụ tốt nhất.
- **Đầu việc cần chốt:**
  - **Transfer Learning 2 pha:**
    - *Pha 1 (Warmup, 3–5 epochs):* Freeze backbone, chỉ train Custom Head / Attention mới thêm để tránh phá vỡ trọng số pretrained.
    - *Pha 2 (Fine-tuning, 20–35 epochs):* Unfreeze toàn bộ mạng, dùng Differential Learning Rate (backbone LR nhỏ hơn head 5–10 lần).
  - **Optimizer & Scheduler:** `AdamW` + `CosineAnnealingLR` (hoặc `ReduceLROnPlateau`).
  - **Tối ưu tốc độ Kaggle:** Automatic Mixed Precision (`torch.cuda.amp`), `DataLoader(num_workers=2..4, pin_memory=True)`.
  - **Tiêu chí lưu Best Checkpoint & Early Stopping:** Dựa trên **Validation Macro F1-score** (không dùng Validation Accuracy vì Accuracy bị lệch do lớp `nv`).
- **Checkpoint:** Chốt cấu hình Training trước khi viết code và chạy thử.

---

### Giai đoạn 4: Huấn luyện, Tinh chỉnh & Thực nghiệm Ablation trên Kaggle

#### Bước 4.1: Kiểm tra Sanity Check (Dry Run)
- **Mục tiêu:** Đảm bảo pipeline không lỗi bug trước khi đốt quota GPU Kaggle.
- **Đầu việc:** Chạy thử 1–2 epochs trên tập con nhỏ (hoặc kiểm tra forward pass, shape tensor, gradient flow của khối Attention/Dual Pooling, giá trị Loss ban đầu).
- **Checkpoint:** Xác nhận pipeline chạy trơn tru, không NaN/OOM.

#### Bước 4.2: Huấn luyện Baseline & Ghi nhận mốc chuẩn
- **Mục tiêu:** Có con số chuẩn để chứng minh giá trị của mọi cải tiến sau này.
- **Đầu việc:** Train Baseline trên HAM10000 gốc, lưu log learning curve (train/val loss, Macro F1, Accuracy) và trọng số tốt nhất vào `memory.md`.
- **Checkpoint:** Phân tích kết quả Baseline (có bị overfit không? lớp nào Recall thấp nhất?) trước khi train Custom Model.

#### Bước 4.3: Huấn luyện Custom Model & Thực nghiệm Ablation Study
- **Mục tiêu:** Chứng minh từng thành phần thêm vào đều mang lại hiệu quả thực sự (rất ăn điểm trong báo cáo khoa học).
- **Bảng thực nghiệm Ablation dự kiến (có thể rút gọn tùy quota Kaggle):**
  1. `Exp 1 (Baseline)`: Model gốc + HAM10000 + Cross-Entropy.
  2. `Exp 2 (+ Loss)`: Model gốc + HAM10000 + Focal Loss / Class-Weighted Loss.
  3. `Exp 3 (+ Custom Arch)`: Custom Model (Dual Pooling / CBAM / CA) + HAM10000 + Focal Loss.
  4. `Exp 4 (+ External Data)`: Custom Model + HAM10000 + Dữ liệu cào thêm + Focal Loss.
  5. *(Tùy chọn)* `Exp 5`: So sánh với kiến trúc nhẹ (MobileNetV3 / EfficientNet-B0) cho phần ứng dụng.
- **Checkpoint:** Sau mỗi thực nghiệm, cùng đọc log, đánh giá và quyết định tinh chỉnh (LR, Dropout, `gamma` của Focal Loss, augmentation) trước khi chạy thí nghiệm kế tiếp.

---

### Giai đoạn 5: Đánh giá Chuyên sâu & Giải thích Mô hình (Grad-CAM)

#### Bước 5.1: Đánh giá toàn diện trên tập Test độc lập
- **Mục tiêu:** Đánh giá khách quan bằng bộ chỉ số chuẩn y khoa.
- **Các chỉ số & biểu đồ cần xuất:**
  - **Macro F1-score** & **Weighted F1-score**
  - **Balanced Accuracy** & Overall Accuracy
  - **Classification Report từng lớp** (đặc biệt chú trọng **Sensitivity / Recall** của lớp nguy hiểm: `mel`, `bcc`, `akiec`)
  - **Confusion Matrix** (chuẩn hóa theo hàng để thấy rõ tỷ lệ nhầm lẫn giữa các bệnh)
  - **ROC Curve & AUC** cho từng lớp (One-vs-Rest)
  - *(Tùy chọn)* Thử nghiệm **Test-Time Augmentation (TTA)** xem có tăng Macro F1 không.
- **Checkpoint:** Cùng phân tích kết quả trên tập Test và thảo luận các lỗi điển hình.

#### Bước 5.2: Phân tích lỗi (Error Analysis)
- **Mục tiêu:** Hiểu nguyên nhân mô hình đoán sai để bàn luận sâu sắc trong báo cáo.
- **Đầu việc:** Liệt kê Top các mẫu đoán sai tự tin nhất (đặc biệt `mel` bị đoán thành `nv` hoặc `bkl`), trực quan hóa ảnh gốc kèm xác suất dự đoán.

#### Bước 5.3: Tích hợp Grad-CAM / Grad-CAM++
- **Mục tiêu:** Chứng minh mô hình custom thực sự nhìn vào vùng tổn thương da thay vì "học vẹt" lông, thước đo hay viền đen.
- **Đầu việc:**
  - Cài đặt Grad-CAM / Grad-CAM++ cho lớp conv cuối cùng của Baseline và Custom Model.
  - Xuất bộ ảnh so sánh song song: `[Ảnh gốc] | [Grad-CAM Baseline] | [Grad-CAM Custom Model]` cho cả trường hợp đoán đúng (trên các ảnh có nhiều nhiễu lông/thước đo) và trường hợp đoán sai.
- **Checkpoint:** Duyệt bộ ảnh Grad-CAM và kết quả phân tích lỗi.

---

### Giai đoạn 6: Đóng gói Ứng dụng Demo & Hoàn thiện Báo cáo

#### Bước 6.1: Đóng gói mô hình & Xây dựng Demo ứng dụng (Nếu chốt ở Giai đoạn 0)
- **Mục tiêu:** Thể hiện rõ tính **"ứng dụng"** của môn *Học máy và ứng dụng*.
- **Đầu việc:**
  - Xuất model sang định dạng gọn nhẹ (PyTorch `.pt` / ONNX) chạy được trên CPU.
  - Xây dựng giao diện demo (Streamlit hoặc Gradio):
    - Tải ảnh vùng da cần kiểm tra.
    - Hiển thị Top-3 bệnh dự đoán kèm thanh xác suất và mô tả ngắn.
    - Hiển thị **bản đồ nhiệt Grad-CAM** trực quan vùng mô hình chú ý.
    - Hiển thị cảnh báo miễn trừ trách nhiệm y tế (chỉ phục vụ mục đích học tập & hỗ trợ tham khảo, không thay thế chẩn đoán bác sĩ).
- **Checkpoint:** Chạy thử demo và kiểm tra trải nghiệm người dùng.

#### Bước 6.2: Tổng hợp tài liệu cho Báo cáo & Thuyết trình
- **Mục tiêu:** Hoàn thiện toàn bộ số liệu, bảng biểu, hình ảnh sẵn sàng đưa vào báo cáo Word/LaTeX và slide.
- **Đầu việc:**
  - Bảng tổng hợp Ablation Study (so sánh Params, Thời gian train, Macro F1, Recall `mel`, AUC).
  - Bộ biểu đồ sạch, độ phân giải cao (EDA, Learning Curves, Confusion Matrix, ROC-AUC, Grad-CAM).
  - Tóm tắt điểm mạnh, hạn chế và hướng phát triển tương lai.
- **Checkpoint:** Nghiệm thu toàn bộ đồ án và đóng sổ nhật ký `memory.md`.

