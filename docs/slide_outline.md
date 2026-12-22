# DÀN Ý SLIDE THUYẾT TRÌNH & KỊCH BẢN DEMO (15 SLIDES)

> **Môn học:** Học máy và ứng dụng  
> **Đề tài:** Xây dựng & Tối ưu hóa Mô hình Học sâu Custom (CNN + Attention + Focal Loss) cho Bài toán Nhận diện 8 Loại Bệnh Về Da Chuẩn ISIC kèm Giải thích Grad-CAM  
> **Thời lượng thuyết trình dự kiến:** 10–12 phút (8 phút Slide + 2 phút Demo trực tiếp + 2 phút Hỏi–Đáp)

---

## Slide 1 — Trang bìa (Title Slide)
- **Tiêu đề:** Nhận diện 8 Loại Bệnh Về Da Chuẩn ISIC bằng Kiến trúc CNN Custom Kết hợp Cơ chế Attention & Giải thích Grad-CAM *(100% Train From Scratch)*
- **Thông tin:** Họ tên sinh viên, MSSV, Giảng viên hướng dẫn, Lớp/Môn học.
- **Ghi chú cuối trang (Bắt buộc):** *Hệ thống chỉ phục vụ mục đích nghiên cứu & học tập, không thay thế chẩn đoán của bác sĩ chuyên khoa.*

## Slide 2 — Đặt vấn đề & 4 Thách thức cốt lõi
- Bối cảnh: Ung thư da (`mel`, `bcc`, `scc`) cần phát hiện sớm; chẩn đoán bằng mắt thường dễ nhầm lẫn.
- **4 thách thức lớn của ảnh da liễu:**
  1. Đặc trưng vi mô rất giống nhau (viền, sắc tố, vân da).
  2. Nhiễu nền dày đặc (lông, thước đo, bọt khí, viền kính soi da).
  3. Mất cân bằng lớp nghiêm trọng (`nv` chiếm ~67% trong HAM10000, còn `df`, `vasc` chỉ ~1%).
  4. Nguy cơ **Data Leakage** do nhiều ảnh chụp cùng 1 tổn thương (`lesion_id`).

## Slide 3 — Mục tiêu & Quy trình tổng thể (End-to-End Pipeline)
- Sơ đồ 6 bước: **Thu thập đa nguồn (8 lớp)** → **Chống rò rỉ dữ liệu & Custom đặc trưng** → **Tiền xử lý ảnh da liễu** → **Huấn luyện 100% From Scratch 4 mô hình công bằng** → **Đánh giá y khoa & Grad-CAM** → **Ứng dụng Demo Streamlit**.

## Slide 4 — Mở rộng dữ liệu & Đạo đức / Bản quyền (Giai đoạn 1)
- Hợp nhất 3 nguồn hợp pháp, đã ẩn danh (`CC-0` / `CC-BY-NC`):
  - **HAM10000** (`10,015` ảnh, 7 lớp) + **ISIC 2019** (`14,313` ảnh không trùng) + **Tự thu thập qua ISIC Archive REST API v2** (`4,943` ảnh).
  - Lọc bỏ **`255` ảnh trùng lặp nội dung bằng Perceptual Hash (`pHash`)** → **`29,016` ảnh sạch (8 lớp)**, thêm lớp ác tính **`scc` (`1,196` ảnh)** và tăng lớp hiếm gấp **4–8 lần**.
- **Hình chèn:** `outputs/figures/eda_class_before_after.png`

## Slide 5 — Chống Data Leakage & Chia tập chuẩn y khoa
- Chia **`70.2% Train (20,366) / 14.9% Val (4,316) / 14.9% Test (4,334)`** bằng `StratifiedGroupKFold` theo **`lesion_id` TRƯỚC KHI** encode, scale hay tăng cường dữ liệu.
- Kiểm chứng tự động `verify_no_leakage()`: **`0` trùng lặp `lesion_id` và `0` trùng lặp `image_id`**.
- **Chỉ áp dụng Augmentation cho tập Train** (xoay, lật, Affine, Brightness/Contrast nhẹ, Cutout).
- **Hình chèn:** `outputs/figures/eda_split_70_15_15.png` & `outputs/figures/augmentation_train_samples.png`

## Slide 6 — Khám phá dữ liệu (EDA), Biến ngoại sinh & Đặc trưng ABCD
- Thêm **biến ngoại sinh y khoa:** `uv_exposure_risk` (High/Medium/Low UV theo vùng cơ thể) & `age_risk_group`.
- Rút trích **15 đặc trưng lâm sàng ABCD** (Asymmetry, Border irregularity, CIELAB/HSV Color moments, Laplacian Texture).
- **Hình chèn:** `outputs/figures/eda_localization_heatmap.png` & `outputs/figures/eda_uv_exposure_by_class.png` (kèm `eda_age_by_class.png`).

## Slide 7 — Encode & Giảm chiều dữ liệu (PCA, t-SNE, UMAP)
- `TabularFeatureEncoder` (`SimpleImputer` + `StandardScaler` + `OneHotEncoder`) — **chỉ `fit` trên tập Train**.
- Phân tích cấu trúc cụm & kiểm tra Domain Shift giữa 3 nguồn dữ liệu.
- **Hình chèn:** `outputs/figures/dimred_pca_analysis.png` & `outputs/figures/dimred_umap_2d.png`

## Slide 8 — Tiền xử lý ảnh chuyên biệt cho da liễu
- So sánh trực quan 4 bước: **Ảnh gốc → Crop viền đen kính soi da → Khử lông DullRazor (tùy chọn) → Chuẩn hóa màu Shades of Gray** (giảm lệch ánh sáng giữa HAM10000 / ISIC 2019 / ISIC API).
- Kỹ thuật tối ưu tốc độ trên Kaggle: **Pre-cache `256×256` 1 lần duy nhất** giúp tăng tốc huấn luyện gấp **~20–30 lần**.
- **Hình chèn:** `outputs/figures/preprocess_before_after_comparison.png`

## Slide 9 — Thiết kế 4 Kiến trúc Custom (So sánh Trước vs Sau khi thay đổi)
| Mô hình | Trước Custom (Gốc) | Sau Custom | Cắt bỏ (`❌`) | Thêm / Thay thế (`✅`) | Thay đổi tham số | Tối ưu nổi bật (V12) |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **`DermDense-CBAM-Dual`** | 6.96M | **8.14M** | `AvgPool + FC(1024→8)` | `CBAM + DualPool(2048) + Head(512)` | `+16.96%` | **F1 đơn 62.71%**, thắng 5/8 lớp |
| **`ResNet-34 + CBAM`** | 21.29M | **21.59M** | `AvgPool + FC(512→8)` | `3×CBAM(L2/3/4) + DualPool(1024) + Head(256)` | `+1.44%` | **Recall `mel` cao nhất 50.67%** |
| **`EfficientNet-B0 + CA`** | 4.02M | **5.16M** | `AvgPool + FC(1280→8)` | `CoordAttn + DualPool(2560) + Head(384)` | `+28.32%` | **AUC 0.9303**, lỗi `Conf≥80%` **1.74%** |
| **`MobileNetV3-Large + CA`** | 4.21M | **5.04M** | `AvgPool + conv_head + FC` | `CoordAttn + DualPool(1920) + Head(384)` | `+19.54%` | **Nhẹ nhất 19.6MB**, train nhanh nhất |
- **Hình chèn:** `outputs/figures/custom_modules_architecture.png`
- **Hàm Loss:** **Class-Weighted Multi-Class Focal Loss** (trọng số *Effective Number of Samples*) xử lý mất cân bằng lớp và ưu tiên Recall các bệnh ung thư (`mel`, `bcc`, `scc`, `akiec`).

## Slide 10 — So sánh Công bằng 4 Mô hình (100% Train From Scratch)
- Nhấn mạnh thiết lập công bằng: cùng tập dữ liệu `29,016` ảnh, cùng split `70/15/15`, cùng `IMG_SIZE=224`, cùng `seed=42`, cùng `pretrained=False` (100% Train From Scratch).
- **Bảng chèn:** Lấy trực tiếp từ `outputs/logs/model_comparison.csv` (bản mới nhất sau Version 10 — 65 epochs).
- **Hình chèn:** `outputs/figures/eval/eval_learning_curves.png`

## Slide 11 — Đánh giá Chuyên sâu trên Tập Test (Confusion Matrix & ROC-AUC)
- Trình bày chỉ số y khoa từng lớp (`Precision`, `Recall/Sensitivity`, `Specificity`, `F1`, `AUC`).
- Làm nổi bật hiệu năng trên lớp ác tính mở rộng **`scc`** và các lớp hiếm (`vasc`, `df`, `bcc`).
- **Hình chèn:** `outputs/figures/eval/cm_dermdense_cbam_dual.png` & `outputs/figures/eval/roc_dermdense_cbam_dual.png`

## Slide 12 — Phân tích lỗi (Error Analysis) & Không gian đặc trưng Sau Huấn luyện
- Phân tích các ca nhầm lẫn khó (ví dụ `mel` ↔ `nv` / `bkl` do tương đồng sắc tố).
- So sánh trực quan bản đồ **UMAP Trước khi train (Slide 7)** vs **UMAP Sau khi train (Slide 12)** → các cụm bệnh tách biệt rõ rệt!
- **Hình chèn:** `outputs/figures/eval/error_analysis_dermdense_cbam_dual.png` & `outputs/figures/eval/umap_post_train_dermdense_cbam_dual.png`

## Slide 13 — Giải thích Mô hình bằng Grad-CAM (So sánh 2 Kiến trúc Custom)
- Chứng minh bằng hình ảnh: Cả **`ResNet-34 + CBAM`** và **`DermDense-CBAM-Dual`** đều tập trung chặt vùng nhiệt đỏ vào lõi và ranh giới tổn thương da, loại bỏ lông và viền tối kính soi da.
- **Hình chèn:** `outputs/figures/eval/gradcam_models_comparison.png`

## Slide 14 — Demo Ứng dụng Web (Streamlit) — Kịch bản Demo 2 phút
- **Bước 1 (20s):** Mở `http://localhost:8501`, giới thiệu khung miễn trừ trách nhiệm y tế & sidebar chọn kiến trúc (`DermDense-CBAM-Dual` / `ResNet-34 + CBAM` / `EfficientNet-B0 + CA`) + tùy chọn tiền xử lý.
- **Bước 2 (40s):** Upload ảnh tổn thương ác tính mẫu (`outputs/demo_samples/`), chỉ rõ 3 ảnh hiển thị song song: **Ảnh gốc | Ảnh tiền xử lý | Bản đồ nhiệt Grad-CAM**.
- **Bước 3 (40s):** Chỉ vào **Top-3 dự đoán xác suất** và cảnh báo nhóm nguy cơ cao (`mel` / `scc` / `bcc`).
- **Bước 4 (20s):** Bật thử `DullRazor` trên 1 ảnh có lông để minh họa trực tiếp tiền xử lý da liễu.

## Slide 15 — Kết luận, Hạn chế & Hướng phát triển
- **Kết luận:** Đạt đầy đủ mục tiêu mở rộng 8 lớp, chống Data Leakage, Custom dữ liệu & kiến trúc From Scratch, giải thích Grad-CAM và Demo thực tế.
- **Hạn chế:** Dữ liệu chủ yếu là ảnh kính soi da (dermoscopic), chưa tối ưu cho ảnh điện thoại thiếu sáng.
- **Hướng phát triển:** Multimodal Fusion (ghép trực tiếp nhánh ảnh CNN + nhánh Metadata/ABCD đã encode), chạy lặp 3 seeds & Test-Time Augmentation (TTA).

---

## Phụ lục: 5 Câu hỏi Phản biện Thường Gặp & Cách Trả lời Ăn Điểm

1. **Hỏi:** *Tại sao không dùng Accuracy làm tiêu chí chính để lưu mô hình tốt nhất?*
   - **Đáp:** Vì dữ liệu da liễu mất cân bằng nặng (`nv` chiếm ~44% ngay cả sau khi mở rộng). Một mô hình đoán thiên lệch về `nv` vẫn có Accuracy cao nhưng bỏ sót ung thư (`mel`, `scc`). Do đó em chọn **Validation Macro F1-score** để đánh giá công bằng cả 8 lớp và theo dõi sát **Recall của 4 lớp ung thư nguy hiểm**.
2. **Hỏi:** *Làm sao đảm bảo không bị rò rỉ dữ liệu (Data Leakage) khi gộp 3 nguồn dữ liệu?*
   - **Đáp:** Em áp dụng 3 lớp bảo vệ: (1) Loại trừ trực tiếp `image_id` & attribution của HAM10000 khi gọi ISIC API và ISIC 2019; (2) Khử trùng nội dung ảnh bằng **Perceptual Hash (`pHash`)** loại bỏ 255 ảnh trùng; (3) Chia Train/Val/Test bằng **StratifiedGroupKFold theo `lesion_id`** TRƯỚC khi fit `StandardScaler`/`OneHotEncoder`, tính trọng số lớp hay áp dụng Data Augmentation (chỉ augment tập Train).
3. **Hỏi:** *Tại sao dùng Dual Pooling (Avg + Max) thay vì Global Average Pooling thông thường?*
   - **Đáp:** Global Average Pooling nắm bắt sắc tố nền tổng thể của tổn thương, trong khi Global Max Pooling rất nhạy với các đặc trưng dị thường cục bộ (như đốm sắc tố đậm, viền không đều ở Melanoma/SCC). Nối song song cả 2 giúp giữ trọn cả 2 nguồn thông tin.
4. **Hỏi:** *Tại sao lại chọn Train From Scratch thay vì Pretrained ImageNet?*
   - **Đáp:** Đề tài yêu cầu đánh giá thực chất năng lực học đặc trưng y khoa từ đầu của kiến trúc custom (CBAM, Coordinate Attention, Dual Pooling, Focal Loss) trên tập ảnh da liễu mở rộng 29,016 ảnh, tránh phụ thuộc vào trọng số học từ ảnh tự nhiên (chó/mèo/xe cộ) của ImageNet.
5. **Hỏi:** *Mô hình này có thể dùng thay bác sĩ chẩn đoán ở bệnh viện không?*
   - **Đáp:** Tuyệt đối không. Đây là hệ thống nghiên cứu/hỗ trợ sàng lọc tham khảo (decision support), mọi chẩn đoán cuối cùng bắt buộc phải qua bác sĩ chuyên khoa da liễu và sinh thiết mô bệnh học khi nghi ngờ ác tính.

