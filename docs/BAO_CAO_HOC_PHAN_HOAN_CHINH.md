<div align="center">

**TRƯỜNG ĐẠI HỌC BÁCH KHOA**  
**KHOA CÔNG NGHỆ THÔNG TIN**

---

# BÁO CÁO HỌC PHẦN  
## HỌC MÁY VÀ ỨNG DỤNG

# HỆ THỐNG NHẬN DIỆN VÀ PHÂN LOẠI 8 LOẠI BỆNH VỀ DA CHUẨN ISIC BẰNG HÌNH ẢNH

**Giảng viên hướng dẫn:** *(Điền tên Giảng viên hướng dẫn)*  
**Sinh viên thực hiện:** *(Điền Họ và tên sinh viên — MSSV — Lớp sinh hoạt)*  

*Đà Nẵng, 12/2026*

</div>

---

## TÓM TẮT

Các bệnh lý về da — đặc biệt là nhóm ung thư da ác tính như Ung thư hắc tố (*Melanoma* — `mel`), Ung thư biểu mô tế bào đáy (*Basal Cell Carcinoma* — `bcc`) và Ung thư biểu mô tế bào vảy (*Squamous Cell Carcinoma* — `scc`) — có tỷ lệ chữa khỏi rất cao nếu được phát hiện sớm. Tuy nhiên, việc nhận diện và phân loại tổn thương da bằng mắt thường gặp nhiều thách thức lớn do đặc trưng vi mô giữa các bệnh lành tính và ác tính rất tương đồng (đường viền, sắc tố, vân da), sự xuất hiện phổ biến của nhiễu nền (lông, bọt khí, thước đo, viền đen kính soi da) và tình trạng mất cân bằng lớp nghiêm trọng trong dữ liệu y khoa. Xuất phát từ thực trạng đó, đề tài **“Hệ thống nhận diện và phân loại 8 loại bệnh về da chuẩn ISIC bằng hình ảnh”** được thực hiện nhằm ứng dụng các kỹ thuật xử lý dữ liệu chuẩn y khoa và kiến trúc học sâu tùy biến (Custom CNN kết hợp cơ chế chú ý Attention) vào bài toán phân loại tổn thương da tự động, hỗ trợ học tập, nghiên cứu và sàng lọc tham khảo.

Bộ dữ liệu nghiên cứu được xây dựng bằng cách hợp nhất và mở rộng từ bộ **HAM10000** gốc (10.015 ảnh, 7 lớp) kết hợp với **ISIC 2019** (14.313 ảnh không trùng lặp) và **4.943 ảnh thu thập tự động qua ISIC Archive REST API v2**, sau đó kiểm toán tính toàn vẹn và khử trùng lặp nội dung ảnh bằng **Perceptual Hash (pHash)** (loại bỏ 255 ảnh trùng). Kết quả thu được bộ dữ liệu chuẩn hóa gồm **29.016 ảnh soi da sạch thuộc 8 lớp chuẩn ISIC** (mở rộng thêm lớp ác tính `scc` và nâng số lượng các lớp thiểu số lên gấp 4–8 lần). Để chống rò rỉ dữ liệu (*Data Leakage*) tuyệt đối, toàn bộ dữ liệu được chia theo nhóm tổn thương **`lesion_id`** bằng **StratifiedGroupKFold** theo tỷ lệ **70,19% Train (20.366) – 14,87% Validation (4.316) – 14,94% Test (4.334)** trước mọi bước mã hóa, chuẩn hóa hay tăng cường dữ liệu (chỉ áp dụng Data Augmentation trên tập Train). Bên cạnh đó, đề tài thực hiện làm giàu đặc trưng bằng biến ngoại sinh y khoa (mức phơi nhiễm tia UV, nhóm tuổi nguy cơ), rút trích 15 đặc trưng lâm sàng ABCD, chuẩn hóa/mã hóa không rò rỉ, giảm chiều dữ liệu (PCA, t-SNE, UMAP) và tiền xử lý ảnh da liễu (Border Crop, Shades of Gray, Pre-cache 256×256).

Trên cùng một bộ dữ liệu, cùng tỷ lệ chia, cùng hạt giống ngẫu nhiên (`seed = 42`) và cùng số vòng lặp tối đa (**90 epochs**, kết hợp **EMA `decay = 0,999`**, **MixUp $\alpha = 0,2$ + CutMix $\alpha = 1,0$ có Mix Taper** và **Linear Warmup 5 epochs + Cosine Annealing**), đề tài triển khai **huấn luyện hoàn toàn từ đầu (Training from Scratch, `pretrained = False`)** bốn kiến trúc mạng nơ-ron tích chập (CNN) trên nền tảng Kaggle GPU NVIDIA Tesla P100:

- **Mô hình ResNet-34 Baseline (Mô hình gốc):** Sử dụng kiến trúc mạng dư 34 lớp nguyên bản với Global Average Pooling và hàm mất mát Cross-Entropy chuẩn, đóng vai trò mốc đối chứng cơ sở.
- **Mô hình ResNet-34 + Multi-stage CBAM + Dual Pooling:** Tùy biến trực tiếp trên cùng backbone ResNet-34 bằng cách chèn khối chú ý CBAM (Channel + Spatial Attention) sau các khối `layer2`, `layer3`, `layer4`, thay thế pooling bằng Dual Pooling (`Avg ‖ Max`), Custom Classifier Head (`BN → Dropout → Linear → SiLU`) và hàm mất mát Class-Weighted Multi-Class Focal Loss ($\gamma = 1,5$, Effective Number $\beta = 0,99$).
- **Mô hình DermDense-CBAM-Dual (Mô hình đề xuất chủ lực):** Kết hợp khả năng tái sử dụng đặc trưng từ tầng nông đến tầng sâu của DenseNet-121 với khối chú ý CBAM, Dual Pooling, Custom Classifier Head và Class-Weighted Focal Loss (chỉ 8,14 triệu tham số — nhẹ hơn ResNet-34 gốc 2,6 lần).
- **Mô hình EfficientNet-B0 + Coordinate Attention (Mô hình hạng nhẹ cho triển khai):** Kết hợp kiến trúc siêu nhẹ EfficientNet-B0 với cơ chế Coordinate Attention (bảo toàn tọa độ không gian 2D) và Dual Pooling (chỉ 5,16 triệu tham số — nhẹ hơn ResNet-34 gốc 4,1 lần).

Kết quả thực nghiệm trên tập kiểm thử độc lập cho thấy mô hình đề xuất **DermDense-CBAM-Dual** đạt hiệu suất vượt trội toàn diện so với mô hình gốc ResNet-34 Baseline trên mọi chỉ số chính: **Test Top-1 Accuracy đạt 71,74% (+1,92%)**, **Test Top-3 Accuracy đạt 93,80%**, **Test Macro Precision đạt 70,08% (+5,25%)**, **Test Macro F1 đạt 62,34% (+1,77%)**, **Test Macro AUC đạt 0,9266 (+1,29%)** và **Recall lớp `bcc` đạt 79,57% (+5,38%)**. Khi áp dụng **4-view Test-Time Augmentation (TTA)**, `DermDense-CBAM-Dual` đạt **72,46% Top-1 Accuracy**, **63,06% Macro F1** và **0,9292 Macro AUC**. Đặc biệt, khi kết hợp **Soft-Voting Ensemble 4 mô hình + 4-view TTA**, hệ thống đạt **72,69% Top-1 Accuracy**, **94,52% Top-3 Accuracy**, **63,85% Macro F1**, **0,9360 Macro AUC** và **55,75% Recall lớp ung thư hắc tố `mel`**. Về độ an toàn hiệu chuẩn xác suất (`Confidence ≥ 0,80`), các mô hình tùy biến giảm tỷ lệ lỗi tự tin cao xuống thấp hơn **2,3–4,7 lần** so với Baseline (`13,54%` ở Baseline xuống còn `4,71%` ở `DermDense` và `2,89%` ở `EfficientNet-B0 + CA`). Bản đồ nhiệt **Grad-CAM** khẳng định các mô hình tùy biến tập trung chặt vào lõi và ranh giới tổn thương da thay vì nhiễu nền. Cuối cùng, hệ thống được đóng gói thành ứng dụng Web Demo so sánh đồng thời 4 mô hình kèm khối đồng thuận (Streamlit). *Tuy nhiên, kết quả dự đoán của hệ thống chỉ mang tính chất nghiên cứu và hỗ trợ tham khảo, tuyệt đối không thay thế chẩn đoán lâm sàng của bác sĩ chuyên khoa da liễu.*

---

## DANH MỤC HÌNH ẢNH

- **Hình 1.1.** Minh họa ảnh soi da đại diện của 8 lớp bệnh chuẩn ISIC (`eda_sample_grid_8classes.png`)
- **Hình 2.1.** Phân bố số lượng ảnh 8 lớp trước (HAM10000) và sau khi mở rộng dữ liệu (`eda_class_before_after.png`)
- **Hình 2.2.** Phân bố phân chia tập dữ liệu Train / Validation / Test (70,2% / 14,9% / 14,9%) (`eda_split_70_15_15.png`)
- **Hình 2.3.** Phân bố độ tuổi bệnh nhân theo 8 lớp tổn thương da (`eda_age_by_class.png`)
- **Hình 2.4.** Bản đồ nhiệt (Heatmap) vị trí giải phẫu trên cơ thể theo từng lớp bệnh (`eda_localization_heatmap.png`)
- **Hình 2.5.** Phân bố biến ngoại sinh mức phơi nhiễm tia UV theo lớp bệnh (`eda_uv_exposure_by_class.png`)
- **Hình 2.6.** Phân tích giảm chiều dữ liệu PCA (Scree Plot & chiếu 2D) (`dimred_pca_analysis.png`)
- **Hình 2.7.** Trực quan hóa không gian đặc trưng t-SNE 2D theo lớp bệnh và nguồn dữ liệu (`dimred_tsne_2d.png`)
- **Hình 2.8.** Trực quan hóa không gian đặc trưng UMAP 2D theo lớp bệnh và nguồn dữ liệu (`dimred_umap_2d.png`)
- **Hình 2.9.** So sánh trực quan các bước tiền xử lý ảnh da liễu Trước và Sau (`preprocess_before_after_comparison.png`)
- **Hình 2.10.** Minh họa 8 biến thể tăng cường dữ liệu (Data Augmentation) chỉ áp dụng trên tập Train (`augmentation_train_samples.png`)
- **Hình 3.1.** Đường cong Validation Loss và Validation Macro F1 của 4 mô hình qua 65 epochs (`eval_learning_curves.png`)
- **Hình 3.2.** Ma trận nhầm lẫn (Counts và Normalized Recall %) của DermDense-CBAM-Dual trên tập Test (`cm_dermdense_cbam_dual.png`)
- **Hình 3.3.** Đường cong ROC-AUC 8 lớp (One-vs-Rest) của DermDense-CBAM-Dual trên tập Test (`roc_dermdense_cbam_dual.png`)
- **Hình 3.4.** Phân tích lỗi — Top các trường hợp dự đoán sai tự tin nhất trên tập Test (`error_analysis_dermdense_cbam_dual.png`)
- **Hình 3.5.** Bản đồ UMAP 2D không gian đặc trưng học được sau huấn luyện (`umap_post_train_dermdense_cbam_dual.png`)
- **Hình 3.6.** So sánh trực quan Grad-CAM giữa ResNet-34 Baseline và DermDense-CBAM-Dual (`gradcam_baseline_vs_custom.png`)
- **Hình 3.7.** Biểu đồ so sánh hiệu năng toàn diện giữa Mô hình gốc và 3 Mô hình biến đổi (`model_before_after_bar_comparison.png`)

## DANH MỤC BẢNG

- **Bảng 1.1.** So sánh hướng tiếp cận và đặc điểm kiến trúc của bốn mô hình
- **Bảng 1.2.** Đặc tả đầu vào và đầu ra của bài toán
- **Bảng 2.1.** Thống kê số lượng ảnh theo từng nguồn trước và sau mở rộng dữ liệu
- **Bảng 2.2.** Số lượng và tỷ lệ phân chia tập dữ liệu Train / Validation / Test (chống Data Leakage)
- **Bảng 2.3.** Cấu hình tiền xử lý ảnh da liễu và tối ưu Pre-cache
- **Bảng 2.4.** Thống kê chuẩn hóa giá trị pixel (Mean và Standard Deviation)
- **Bảng 2.5.** Cấu hình tăng cường dữ liệu (Data Augmentation — chỉ áp dụng tập Train)
- **Bảng 2.6.** Môi trường phần cứng và phần mềm huấn luyện
- **Bảng 2.7.** Tham số cấu hình huấn luyện đồng nhất cho 4 mô hình (100% Train from Scratch)
- **Bảng 2.8.** So sánh chi tiết các thành phần tùy biến Trước và Sau Custom
- **Bảng 2.9.** Các độ đo đánh giá phân loại đa lớp trong y khoa
- **Bảng 2.10.** Các thách thức kỹ thuật và biện pháp xử lý đã áp dụng
- **Bảng 3.1.** Các mốc hội tụ huấn luyện của ResNet-34 Baseline (65 epochs)
- **Bảng 3.2.** Các mốc hội tụ huấn luyện của ResNet-34 + CBAM + DualPool (61 epochs)
- **Bảng 3.3.** Các mốc hội tụ huấn luyện của DermDense-CBAM-Dual (65 epochs)
- **Bảng 3.4.** Báo cáo phân loại chi tiết từng lớp (Classification Report) của DermDense-CBAM-Dual trên tập Test
- **Bảng 3.5.** Các mốc hội tụ huấn luyện của EfficientNet-B0 + Coordinate Attention (65 epochs)
- **Bảng 3.6.** So sánh hiệu suất tổng thể trên tập Validation và Test của bốn mô hình (100% Train from Scratch)
- **Bảng 3.7.** So sánh độ phức tạp, kích thước trọng số và thời gian huấn luyện của bốn mô hình
- **Bảng 5.1.** Đánh giá mức độ hoàn thành sản phẩm so với mục tiêu đề ra

---

# CHƯƠNG 1: TỔNG QUAN ĐỀ TÀI

## 1.1. Thực trạng

Bệnh lý da liễu là một trong những nhóm bệnh phổ biến nhất toàn cầu, trong đó nhóm ung thư da gồm Ung thư hắc tố (*Melanoma* — `mel`), Ung thư biểu mô tế bào đáy (*Basal Cell Carcinoma* — `bcc`) và Ung thư biểu mô tế bào vảy (*Squamous Cell Carcinoma* — `scc`) có nguy cơ đe dọa trực tiếp đến tính mạng nếu không được phát hiện kịp thời. Trong thực hành lâm sàng, bác sĩ da liễu sử dụng kính soi da (*dermoscopy*) để quan sát các cấu trúc vi mô dưới bề mặt thượng bì như mạng lưới sắc tố, đường viền, chấm/cầu sắc tố và cấu trúc mạch máu. Tuy nhiên, việc chẩn đoán bằng mắt thường phụ thuộc lớn vào kinh nghiệm chuyên môn và dễ bị nhầm lẫn do hình thái giữa các tổn thương lành tính và ác tính ở giai đoạn sớm rất giống nhau.

Bài toán nhận diện tổn thương da thuộc lớp bài toán **phân loại ảnh tinh hạt (Fine-Grained Visual Classification)** kết hợp với các thách thức đặc thù của ảnh y khoa: mất cân bằng lớp nghiêm trọng, nhiễu nền (lông, bọt khí, thước đo, viền kính soi da) và biến thiên ánh sáng giữa các thiết bị chụp. Do đó, việc xây dựng các mô hình học sâu có cơ chế chú ý tập trung đúng vào vùng tổn thương, kết hợp hàm mất mát chuyên biệt và công cụ giải thích trực quan Grad-CAM có ý nghĩa thực tiễn rất lớn.

Đề tài tập trung xây dựng hệ thống phân loại ảnh tổn thương da gồm **8 lớp chuẩn ISIC**, mở rộng dữ liệu đa nguồn, kiểm soát nghiêm ngặt chống rò rỉ dữ liệu, **huấn luyện hoàn toàn từ đầu (Training from Scratch)** bốn kiến trúc CNN và đối chiếu công bằng kết quả thực nghiệm. Đây là bài toán học thuật hỗ trợ nghiên cứu và tham khảo, không phải thiết bị y tế thay thế chẩn đoán lâm sàng của bác sĩ.

## 1.2. Tổng quan về bài toán nhận diện và phân loại bệnh về da

### 1.2.1. Đặc điểm của bài toán phân loại 8 loại tổn thương da chuẩn ISIC

Tám lớp tổn thương da chuẩn ISIC trong nghiên cứu được chia thành hai nhóm lâm sàng rõ ràng:

- **Nhóm ác tính & tiền ung thư (4 lớp — yêu cầu độ nhạy Recall cao):**
  1. `mel` (*Melanoma* — Ung thư hắc tố): Nguy hiểm nhất, có tốc độ di căn nhanh; đặc trưng bởi tính bất đối xứng, viền răng cưa và đa sắc tố, nhưng ở giai đoạn sớm rất dễ nhầm với `nv` hoặc `bkl`.
  2. `bcc` (*Basal Cell Carcinoma* — Ung thư biểu mô tế bào đáy): Phổ biến nhất, thường gặp ở vùng phơi nắng (`high_uv`), đặc trưng bởi bề mặt bóng và mạch máu hình cành cây.
  3. `scc` (*Squamous Cell Carcinoma* — Ung thư biểu mô tế bào vảy, **lớp mới mở rộng**): Ung thư da phổ biến thứ hai, mảng đỏ gồ có vảy sừng trắng-vàng dày, liên quan chặt đến tia UV tích lũy.
  4. `akiec` (*Actinic Keratoses / Bowen's Disease* — Dày sừng quang hóa / Tiền ung thư): Giai đoạn tiền ung thư của chính `scc` (*SCC in situ*), nên về mặt hình ảnh rất dễ giao thoa với `scc`.
- **Nhóm lành tính (4 lớp):**
  5. `nv` (*Melanocytic Nevi* — Nốt ruồi sắc tố lành tính): Chiếm tỷ lệ áp đảo trong dữ liệu lâm sàng, hình thái đối xứng, viền gọn, màu đồng nhất.
  6. `bkl` (*Benign Keratosis-like Lesions* — Dày sừng lành tính): Gồm dày sừng tiết bã, đốm đồi mồi ở người lớn tuổi; bề mặt sần tối màu dễ nhầm với `mel`.
  7. `df` (*Dermatofibroma* — U xơ bì lành tính): Thường có vùng trắng như sẹo ở trung tâm kèm vòng sắc tố nâu nhạt bao quanh.
  8. `vasc` (*Vascular Lesions* — Tổn thương mạch máu): Có màu đỏ tươi/đỏ tím rất đặc trưng của cụm mạch máu giãn, dễ phân tách nhất trong 8 lớp.

![Hình 1.1. Minh họa ảnh soi da đại diện của 8 lớp bệnh chuẩn ISIC](../outputs/figures/eda_sample_grid_8classes.png)

### 1.2.2. Hướng tiếp cận các mô hình học sâu

#### 1.2.2.1. Mô hình ResNet-34 Baseline (Mô hình gốc đối chứng)
ResNet (*Residual Networks*, He et al., CVPR 2016 [3]) giải quyết vấn đề suy biến đạo hàm khi tăng chiều sâu mạng bằng kết nối tắt (*skip connections*): $y = \mathcal{F}(x) + x$. Biến thể **ResNet-34** gồm 4 giai đoạn khối dư `[3, 4, 6, 3]` với tổng cộng **21.288.776 tham số**, sử dụng Global Average Pooling và một tầng kết nối đầy đủ `Linear(512 → 8)` cùng hàm mất mát Cross-Entropy chuẩn. Trong đề tài, ResNet-34 nguyên bản đóng vai trò **Baseline** để đánh giá trực tiếp hiệu quả của các cải tiến kiến trúc và hàm mất mát.

#### 1.2.2.2. Mô hình ResNet-34 + Multi-stage CBAM + Dual Pooling (Tùy biến 1-đối-1)
Để kiểm chứng tác động trực tiếp của việc tùy biến trên cùng một backbone ResNet-34, mô hình chèn khối chú ý **CBAM** (*Convolutional Block Attention Module*, Woo et al., ECCV 2018 [6]) vào cuối các giai đoạn `layer2` (128 kênh), `layer3` (256 kênh) và `layer4` (512 kênh). CBAM kết hợp **Channel Attention** (ưu tiên kênh màu/sắc tố bệnh lý) và **Spatial Attention** (tạo mặt nạ 2D lọc bỏ lông, thước đo, viền kính soi da). Đầu ra tích chập đi qua **Dual Pooling** (`GlobalAvgPool2d ‖ GlobalMaxPool2d`, 512 → 1024 chiều) và **Custom Classifier Head** (`BN → Dropout(0,25) → Linear(256) → SiLU → BN → Dropout(0,20) → Linear(8)`). Tổng số tham số là **21.594.734** (chỉ tăng **+1,44%** so với ResNet-34 gốc).

#### 1.2.2.3. Mô hình DermDense-CBAM-Dual (Mô hình đề xuất chủ lực — Custom DenseNet-121)
DenseNet (*Densely Connected Convolutional Networks*, Huang et al., CVPR 2017 [4]) kết nối dày đặc mọi tầng trong cùng một Dense Block bằng phép nối kênh (*Channel Concatenation*), giúp bảo toàn đồng thời đặc trưng tầng nông (màu sắc, ranh giới sắc tố vi mô) và đặc trưng tầng sâu (hình thái tổng thể) với số lượng tham số rất gọn. Mô hình đề xuất **DermDense-CBAM-Dual** mở rộng DenseNet-121 bằng khối **CBAM** trên bản đồ đặc trưng cuối (1024 kênh), kết hợp **Dual Pooling** (1024 → 2048 chiều) để đồng thời bắt phân bố nền màu (Avg) và đốm sắc tố dị thường cục bộ (Max), đi qua **Custom Classifier Head** (`2048 → 512 → 8`) và tối ưu bằng **Class-Weighted Focal Loss**. Tổng số tham số chỉ **8.142.826** — nhẹ hơn ResNet-34 gốc **2,6 lần**.

#### 1.2.2.4. Mô hình EfficientNet-B0 + Coordinate Attention (Mô hình hạng nhẹ cho ứng dụng)
EfficientNet-B0 (Tan & Le, ICML 2019 [5]) cân bằng đồng thời chiều sâu, chiều rộng và độ phân giải bằng phương pháp mở rộng hợp nhất (*Compound Scaling*) với các khối MBConv hiệu quả. Để tăng khả năng định vị chính xác vùng tổn thương da mà vẫn duy trì độ nhẹ, mô hình tích hợp khối **Coordinate Attention** (Hou et al., CVPR 2021 [7]) — tách gộp không gian riêng theo 2 trục ngang ($W$) và dọc ($H$) để giữ nguyên tọa độ 2D — kết hợp **Dual Pooling** (`1280 → 2560`) và **Custom Classifier Head** (`2560 → 384 → 8`). Tổng số tham số chỉ **5.155.796** (nhẹ hơn ResNet-34 gốc **4,1 lần**, file trọng số chỉ ~20 MB).

### 1.2.3. So sánh bốn hướng tiếp cận

**Bảng 1.1.** So sánh hướng tiếp cận và đặc điểm kiến trúc của bốn mô hình.

| Tiêu chí | ResNet-34 Baseline | ResNet-34 + CBAM | DermDense-CBAM-Dual | EfficientNet-B0 + CA |
| :--- | :--- | :--- | :--- | :--- |
| **Vai trò thực nghiệm** | Mô hình gốc (Baseline) | Đối chứng 1-đối-1 sau Custom | **Mô hình đề xuất chủ lực** | Mô hình hạng nhẹ cho Demo |
| **Backbone** | ResNet-34 nguyên bản | ResNet-34 + 3 khối CBAM | DenseNet-121 + CBAM | EfficientNet-B0 + CoordAttn |
| **Cơ chế chú ý** | Không | Channel + Spatial (CBAM) | Channel + Spatial (CBAM) | Coordinate Attention (H & W) |
| **Lớp Pooling** | Global Avg Pool (`512`) | Dual Pool Avg‖Max (`1024`) | Dual Pool Avg‖Max (`2048`) | Dual Pool Avg‖Max (`2560`) |
| **Classifier Head** | `Linear(512 → 8)` | `BN-Drop-FC(256)-SiLU-FC(8)` | `BN-Drop-FC(512)-SiLU-FC(8)` | `BN-Drop-FC(384)-SiLU-FC(8)` |
| **Hàm mất mát** | Cross-Entropy chuẩn | Class-Weighted Focal Loss | Class-Weighted Focal Loss | Class-Weighted Focal Loss |
| **Số tham số** | 21.288.776 (21,29M) | 21.594.734 (21,59M) | **8.142.826 (8,14M)** | **5.155.796 (5,16M)** |

## 1.3. Mục tiêu và phạm vi đề tài

### 1.3.1. Mục tiêu
1. **Xây dựng và mở rộng bộ dữ liệu y khoa chuẩn sạch:** Mở rộng từ HAM10000 (7 lớp) lên 8 lớp chuẩn ISIC (`29.016` ảnh), khử trùng lặp bằng `pHash`, chia tập chống Data Leakage theo `lesion_id`, làm giàu biến ngoại sinh & đặc trưng ABCD, Encode và giảm chiều trực quan hóa.
2. **Huấn luyện từ đầu và so sánh công bằng 4 kiến trúc CNN:** Cả 4 mô hình đều được huấn luyện **100% Training from Scratch (`pretrained = False`)** bằng PyTorch trên cùng bộ chia `70/15/15`, cùng kích thước `224 × 224`, cùng `seed = 42`, cùng `65 epochs`.
3. **Đánh giá chuyên sâu chuẩn y khoa & giải thích mô hình:** Phân tích Learning Curves, Ma trận nhầm lẫn, ROC-AUC 8 lớp, Classification Report từng lớp (Sensitivity/Specificity), Error Analysis, không gian đặc trưng UMAP sau huấn luyện và bản đồ nhiệt **Grad-CAM**.
4. **Đóng gói ứng dụng thực tế:** Xây dựng ứng dụng Web Demo (Streamlit) nhận ảnh tổn thương da, hiển thị Top-3 xác suất chẩn đoán kèm bản đồ nhiệt Grad-CAM và cảnh báo miễn trừ trách nhiệm y tế.

### 1.3.2. Phạm vi đề tài và giới hạn nghiên cứu
- **Phạm vi bài toán:** Phân loại ảnh đa lớp, đơn nhãn (*Single-label Multi-class Image Classification*) trên 8 lớp chuẩn ISIC. Không bao gồm bài toán phát hiện đối tượng (*Object Detection*) hay phân đoạn ranh giới từng pixel (*Semantic Segmentation*).
- **Giới hạn & đạo đức y tế:** Phần lớn dữ liệu là ảnh kính soi da (*dermoscopic*), do đó hiệu năng có thể giảm trên ảnh chụp bằng điện thoại thiếu sáng hoặc bệnh lý ngoài 8 lớp. Mọi dữ liệu đều có nguồn học thuật công khai đã ẩn danh (`CC-0`, `CC-BY-NC`). Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu, **không thay thế chẩn đoán lâm sàng và sinh thiết mô bệnh học của bác sĩ chuyên khoa**.

## 1.4. Khái quát hóa bài toán

### 1.4.1. Phát biểu bài toán
Cho tập nhãn gồm $K = 8$ lớp bệnh da liễu:

$$C = \{c_1, c_2, \dots, c_8\} = \{\text{akiec}, \text{bcc}, \text{bkl}, \text{df}, \text{mel}, \text{nv}, \text{scc}, \text{vasc}\}$$

Mô hình học sâu $f_\theta$ với bộ tham số $\theta$ ánh xạ một hình ảnh tổn thương da đầu vào $X \in \mathbb{R}^{3 \times H \times W}$ sang phân bố xác suất hậu nghiệm trên 8 lớp thông qua hàm Softmax:

$$f_\theta: X \rightarrow P(C \mid X) = \big(P(c_1 \mid X), \dots, P(c_8 \mid X)\big), \quad \sum_{i=1}^{8} P(c_i \mid X) = 1$$

Nhãn dự đoán cuối cùng $\hat{y}$ được xác định bởi lớp có xác suất lớn nhất:

$$\hat{y} = \arg\max_{i \in \{1, \dots, 8\}} P(c_i \mid X)$$

### 1.4.2. Đầu vào và đầu ra của bài toán

**Bảng 1.2.** Đặc tả đầu vào và đầu ra của hệ thống.

| Thành phần | Đặc tả chi tiết |
| :--- | :--- |
| **Input** | Ảnh màu RGB tổn thương da; 1 nhãn mục tiêu trong 8 lớp ISIC |
| **Tiền xử lý** | Border Crop + Shades of Gray + Resize `224 × 224` + Normalize RGB |
| **Output logits** | Tensor kích thước $B \times 8$ |
| **Output suy luận** | Nhãn Top-1, bảng xác suất Softmax Top-3, mức nguy cơ (Ác tính / Lành tính), bản đồ nhiệt Grad-CAM |
| **Ngoài phạm vi** | Chẩn đoán lâm sàng thay bác sĩ, phân đoạn pixel, bệnh lý ngoài 8 lớp ISIC |

---

# CHƯƠNG 2: DỮ LIỆU VÀ PHƯƠNG PHÁP NGHIÊN CỨU

## 2.1. Quy trình thu thập dữ liệu

Để khắc phục tình trạng mất cân bằng lớp nghiêm trọng của bộ HAM10000 gốc (trong đó `nv` chiếm 66,8% còn `df` chỉ có 115 ảnh và chưa có lớp ung thư `scc`), đề tài thiết kế quy trình **hợp nhất 3 nguồn dữ liệu chuẩn học thuật, cùng miền ảnh soi da (`dermoscopic`) và tuân thủ bản quyền mở**:

1. **HAM10000** (`kmader/skin-cancer-mnist-ham10000`, giấy phép `CC-BY-NC-4.0`): **10.015 ảnh** (7 lớp) kèm đầy đủ metadata lâm sàng (`lesion_id`, `age`, `sex`, `localization`).
2. **ISIC Archive REST API v2** (`https://api.isic-archive.com/api/v2/images/search/`, giấy phép `CC-0` / `CC-BY`): Tự xây dựng module `ISICAPICrawler` ([src/data/isic_api_crawler.py](../src/data/isic_api_crawler.py)) truy vấn tự động lọc đúng `image_type:"dermoscopic"`, loại trừ toàn bộ `image_id` và `attribution` thuộc HAM10000, thu thập được **4.943 ảnh xác thực** tập trung vào lớp mở rộng `scc` (1.200) và các lớp hiếm (`akiec`: 1.000, `bcc`: 1.000, `mel`: 850, `df`: 560, `vasc`: 333).
3. **ISIC 2019** (`andrewmvd/isic-2019`, giấy phép `CC-BY-NC`): Bổ sung **14.313 ảnh** không trùng lặp ID với hai nguồn trên.

![Hình 2.1. Phân bố số lượng ảnh 8 lớp trước (HAM10000) và sau khi mở rộng dữ liệu](../outputs/figures/eda_class_before_after.png)

### 2.1.1. Thống kê số lượng ảnh theo loại bệnh

Sau khi gộp 3 nguồn và loại bỏ **255 ảnh trùng lặp nội dung bằng Perceptual Hash (`pHash`)**, bộ dữ liệu chuẩn cuối cùng gồm **29.016 ảnh sạch**, nâng số lượng các lớp hiếm lên **gấp 4,1 đến 8,4 lần** và hạ tỷ lệ áp đảo của lớp `nv` từ 66,8% xuống còn 44,2%.

**Bảng 2.1.** Thống kê số lượng ảnh theo từng nguồn trước và sau mở rộng dữ liệu.

| STT | Mã lớp | Tên bệnh | HAM10000 | ISIC 2019 | ISIC API v2 | **Tổng sau làm giàu** | Hệ số tăng |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `akiec` | Dày sừng quang hóa / Tiền ung thư | 327 | 342 | 992 | **1.661** | ×5,1 |
| 2 | `bcc` | Ung thư biểu mô tế bào đáy | 514 | 2.793 | 991 | **4.298** | ×8,4 |
| 3 | `bkl` | Dày sừng lành tính | 1.098 | 1.509 | 0 | **2.607** | ×2,4 |
| 4 | `df` | U xơ bì lành tính | 115 | 0 | 557 | **672** | ×5,8 |
| 5 | `mel` | Ung thư hắc tố (Melanoma) | 1.111 | 3.221 | 834 | **5.166** | ×4,6 |
| 6 | `nv` | Nốt ruồi sắc tố lành tính | 6.689 | 6.144 | 0 | **12.833** | ×1,9 |
| 7 | `scc` | Ung thư biểu mô tế bào vảy *(mở rộng)* | 0 | 0 | 1.196 | **1.196** | Lớp mới |
| 8 | `vasc` | Tổn thương mạch máu | 142 | 111 | 330 | **583** | ×4,1 |
| | **Tổng** | **8 lớp chuẩn ISIC** | **10.015** | **14.313** | **4.943** | **29.016** | **×2,9** |

### 2.1.2. Phân chia train, validation và test (Chống Data Leakage)

Trong dữ liệu HAM10000, một tổn thương (`lesion_id`) thường được chụp nhiều góc độ khác nhau. Nếu chia ngẫu nhiên hoặc tăng cường dữ liệu trước khi chia, ảnh cùng một bệnh nhân sẽ lọt vào cả Train và Test gây rò rỉ dữ liệu nghiêm trọng. Đề tài áp dụng **`StratifiedGroupKFold` (20 folds, `seed = 42`)** nhóm theo `lesion_id` ([src/data/splitter.py](../src/data/splitter.py)) **trước mọi bước mã hóa, chuẩn hóa và tăng cường dữ liệu**, kèm hàm `verify_no_leakage()` xác nhận **0 trùng lặp `lesion_id`** và **0 trùng lặp `image_id`** giữa cả 3 tập.

**Bảng 2.2.** Số lượng và tỷ lệ phân chia tập dữ liệu Train / Validation / Test.

| Tập dữ liệu | Số lớp | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `scc` | `vasc` | **Tổng ảnh** | **Tỷ lệ** |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: |
| **Train** | 8 | 1.185 | 3.028 | 1.881 | 485 | 3.591 | 8.933 | 850 | 413 | **20.366** | **70,19%** |
| **Validation** | 8 | 247 | 612 | 378 | 92 | 804 | 1.940 | 167 | 76 | **4.316** | **14,87%** |
| **Test** | 8 | 229 | 658 | 348 | 95 | 771 | 1.960 | 179 | 94 | **4.334** | **14,94%** |
| **Tổng** | **8** | **1.661** | **4.298** | **2.607** | **672** | **5.166** | **12.833** | **1.196** | **583** | **29.016** | **100%** |

![Hình 2.2. Phân bố phân chia tập dữ liệu Train / Validation / Test (70,2% / 14,9% / 14,9%)](../outputs/figures/eda_split_70_15_15.png)

### 2.1.3. Kiểm toán dữ liệu và phát hiện ảnh trùng

Quy trình kiểm toán dữ liệu (*Data Audit*) trong [src/data/merge_and_dedup.py](../src/data/merge_and_dedup.py) gồm 3 lớp lọc:
1. **Kiểm tra giải mã và kích thước:** Mọi tệp ảnh đều được xác thực qua `PIL.Image.verify()` và yêu cầu kích thước tối thiểu `64 × 64` pixel (ghi nhận **0 ảnh lỗi** lọt vào tập tổng).
2. **Khử trùng mã định danh (`image_id`):** Loại bỏ tuyệt đối các bản ghi trùng ID giữa HAM10000, ISIC 2019 và ISIC API v2.
3. **Khử trùng lặp nội dung ảnh bằng Perceptual Hash (`pHash`):** Tính mã băm tri giác 64-bit theo thứ tự ưu tiên giữ lại bản gốc HAM10000 (bảo toàn `lesion_id`), phát hiện và loại bỏ chính xác **255 ảnh trùng/gần trùng nội dung** khác mã ID.

### 2.1.4. Khám phá dữ liệu lâm sàng, biến ngoại sinh, đặc trưng ABCD, Encode và Giảm chiều

Để phân tích sâu cấu trúc tập dữ liệu trước khi huấn luyện ([src/data/feature_engineering.py](../src/data/feature_engineering.py)), đề tài bổ sung:
- **Biến ngoại sinh y khoa:** `uv_exposure_risk` (ánh xạ vùng cơ thể thành `high_uv`, `medium_uv`, `low_uv`) và `age_risk_group` (`<30`, `30–49`, `50–69`, `>=70`). Kết quả EDA xác nhận nhóm ung thư da (`akiec`, `bcc`, `scc`) tập trung mạnh ở vùng `high_uv` (mặt, cổ, da đầu) và nhóm tuổi cao (`>=50`).
- **Rút trích 15 đặc trưng lâm sàng ABCD từ ảnh:** Độ bất đối xứng ngang/dọc (**A**), chỉ số phức tạp đường viền $C = P^2/(4\pi A)$ và tỷ lệ diện tích tổn thương (**B**), thống kê màu `CIELAB` & `HSV` (**C**), phương sai Laplacian và tỷ lệ sắc tố tối (**D/Texture**).
- **Encode & Scale không rò rỉ (`TabularFeatureEncoder`):** `SimpleImputer(median)` + `StandardScaler` cho biến số, `OneHotEncoder` cho biến phân loại — **chỉ `fit` trên tập Train**, sau đó `transform` sang Val và Test.
- **Giảm chiều dữ liệu (PCA, t-SNE, UMAP):** Chiếu không gian đặc trưng bảng đã chuẩn hóa xuống 2D theo 8 lớp bệnh và theo 3 nguồn ảnh để đánh giá mức độ chồng lấn giữa các lớp khó (`mel`–`nv`–`bkl`) và kiểm tra độ hòa trộn miền dữ liệu (*Domain Shift*).

![Hình 2.3. Phân bố độ tuổi bệnh nhân theo 8 lớp tổn thương da](../outputs/figures/eda_age_by_class.png)
![Hình 2.4. Bản đồ nhiệt vị trí giải phẫu trên cơ thể theo từng lớp bệnh](../outputs/figures/eda_localization_heatmap.png)
![Hình 2.5. Phân bố biến ngoại sinh mức phơi nhiễm tia UV theo lớp bệnh](../outputs/figures/eda_uv_exposure_by_class.png)
![Hình 2.6. Phân tích giảm chiều dữ liệu PCA (Scree Plot và chiếu 2D)](../outputs/figures/dimred_pca_analysis.png)
![Hình 2.7. Trực quan hóa không gian đặc trưng t-SNE 2D](../outputs/figures/dimred_tsne_2d.png)
![Hình 2.8. Trực quan hóa không gian đặc trưng UMAP 2D](../outputs/figures/dimred_umap_2d.png)

## 2.2. Các kỹ thuật tiền xử lý ảnh da liễu và trích xuất đặc trưng

### 2.2.1. Tiền xử lý chuyên biệt da liễu và tối ưu Pre-cache `256 × 256`

Toàn bộ ảnh đầu vào đi qua pipeline tiền xử lý chuyên biệt trong [src/data/image_preprocess.py](../src/data/image_preprocess.py):
1. **Border Crop (`crop_black_borders`):** Tự động phát hiện và cắt bỏ viền đen tròn của kính soi da.
2. **Shades of Gray Color Constancy:** Chuẩn hóa ánh sáng bằng chuẩn Minkowski ($p = 6$), giúp đồng nhất tông màu da và điều kiện chiếu sáng giữa 3 nguồn dữ liệu (`HAM10000`, `ISIC 2019`, `ISIC API`).
3. **DullRazor Hair Removal (tùy chọn):** Kết hợp toán tử Morphological Black-Hat và Telea Inpainting. Qua đối chiếu trực quan (Hình 2.9), tính năng này được để ở chế độ tùy chọn trên ứng dụng Demo và tắt trong lúc train (`use_hair_removal = False`) nhằm bảo toàn trọn vẹn cấu trúc sắc tố vi mô.
4. **Pre-cache `256 × 256` một lần duy nhất (`precache_preprocessed_images`):** Trong thực nghiệm ban đầu (Version 7), việc đọc ảnh gốc độ phân giải tới 4K và chạy xử lý CPU lặp lại mỗi epoch khiến tốc độ chỉ đạt ~28 phút/epoch. Khi áp dụng Pre-cache đa luồng `256 × 256` một lần duy nhất vào SSD tạm `/tmp/cache_256`, tốc độ tăng gấp **~25–30 lần** (xuống còn **~55 giây/epoch** trên GPU P100).

![Hình 2.9. So sánh trực quan các bước tiền xử lý ảnh da liễu Trước và Sau](../outputs/figures/preprocess_before_after_comparison.png)

**Bảng 2.3.** Cấu hình tiền xử lý ảnh đầu vào đồng nhất cho cả bốn mô hình.

| Thành phần | Cấu hình | Vai trò |
| :--- | :--- | :--- |
| Kích thước Pre-cache | `256 × 256` (JPEG quality 92) | Loại bỏ cổ chai CPU giải mã ảnh 4K mỗi epoch |
| Kích thước đầu vào mạng | `224 × 224 × 3` | Chuẩn hóa đồng nhất đầu vào cho 4 kiến trúc CNN |
| Tiền xử lý chuyên biệt | Border Crop + Shades of Gray ($p=6$) | Loại viền đen kính soi da, giảm lệch ánh sáng đa nguồn |
| Biến đổi Validation / Test | `Resize(224, 224)` + `Normalize` | Đánh giá sạch, hoàn toàn không áp dụng Augmentation |

### 2.2.2. Chuẩn hóa giá trị pixel

Mỗi ảnh RGB được chuyển sang tensor `C × H × W` trong miền $[0, 1]$, sau đó chuẩn hóa từng kênh theo công thức $x'_c = (x_c - \mu_c) / \sigma_c$ nhằm ổn định gradient khi huấn luyện từ đầu.

**Bảng 2.4.** Thống kê chuẩn hóa giá trị pixel áp dụng đồng nhất cho 4 mô hình.

| Mô hình | Mean RGB ($\mu_R, \mu_G, \mu_B$) | Std RGB ($\sigma_R, \sigma_G, \sigma_B$) |
| :--- | :---: | :---: |
| Cả 4 mô hình (ResNet-34, ResNet-34+CBAM, DermDense, EfficientNet-B0+CA) | `(0,485; 0,456; 0,406)` | `(0,229; 0,224; 0,225)` |

## 2.3. Các phương pháp tăng cường dữ liệu (Data Augmentation)

Nhằm tăng tính đa dạng hình học, chống học thuộc nền và cải thiện khả năng tổng quát hóa khi huấn luyện từ đầu, pipeline Albumentations được áp dụng **nghiêm ngặt chỉ trên tập Train** (sau khi đã chia 70/15/15 theo `lesion_id`). Ảnh soi da tổn thương có tính bất biến theo phép xoay và lật, trong khi biến đổi màu sắc chỉ giữ ở ngưỡng nhẹ để không làm sai lệch sắc tố chẩn đoán.

**Bảng 2.5.** Cấu hình tăng cường dữ liệu (Albumentations — chỉ áp dụng tập Train).

| Phép biến đổi | Tham số | Xác suất ($p$) | Mục đích |
| :--- | :--- | :---: | :--- |
| `HorizontalFlip` / `VerticalFlip` | Lật ngang & lật dọc | 0,5 / 0,5 | Khai thác tính bất biến hướng của tổn thương da |
| `RandomRotate90` | Xoay góc vuông 90°/180°/270° | 0,5 | Đa dạng hóa góc chụp kính soi da |
| `Affine` | Scale `[0,88; 1,12]`, dịch `±6%`, xoay `±45°` | 0,7 | Mô phỏng khoảng cách & góc đặt kính khác nhau |
| `RandomBrightnessContrast` | Brightness/Contrast `±0,15` | 0,5 | Tăng sức bền với biến thiên cường độ sáng |
| `HueSaturationValue` | Hue `±8`, Sat `±15`, Val `±10` | 0,35 | Mô phỏng sai lệch tông màu da nhẹ |
| `CoarseDropout` | 1–4 vùng che, kích thước `8–26 px` | 0,25 | Chống phụ thuộc cục bộ, chống overfitting nền |

![Hình 2.10. Minh họa 8 biến thể tăng cường dữ liệu chỉ áp dụng trên tập Train](../outputs/figures/augmentation_train_samples.png)

## 2.4. Cấu hình và huấn luyện mô hình

Toàn bộ bốn mô hình được cài đặt bằng **PyTorch** kết hợp **timm** và huấn luyện **hoàn toàn từ đầu (Training from Scratch, `pretrained = False`)** trong cùng một khung huấn luyện chuẩn hóa ([src/engine/trainer.py](../src/engine/trainer.py)) nhằm đảm bảo so sánh công bằng tuyệt đối.

**Bảng 2.6.** Môi trường phần cứng và phần mềm huấn luyện.

| Thành phần | Cấu hình thực tế |
| :--- | :--- |
| Nền tảng & GPU | Kaggle Notebook — NVIDIA Tesla P100 (16 GB VRAM) |
| Framework & Thư viện | Python 3.10+, PyTorch 2.x (CUDA), `timm`, `albumentations`, `scikit-learn`, `umap-learn` |
| Độ chính xác tính toán | Automatic Mixed Precision (`AMP — FP16`) + Gradient Clipping (`max_norm = 2,0`) |
| DataLoader | `batch_size = 64`, `num_workers = 4`, `pin_memory = True` |
| Tái lập thực nghiệm | Cố định `seed = 42` (`random`, `numpy`, `torch`, `cudnn.deterministic = True`) |

### 2.4.1–2.4.4. Cấu hình chi tiết 4 kiến trúc và đối chiếu Trước/Sau Custom

**Bảng 2.7.** Tham số cấu hình huấn luyện đồng nhất cho cả bốn mô hình (Version 11 — 100% Train from Scratch + EMA + MixUp/CutMix).

| Thành phần | ResNet-34 Baseline | 3 Mô hình Custom (`ResNet-34+CBAM`, `DermDense-CBAM-Dual`, `EfficientNet-B0+CA`) |
| :--- | :--- | :--- |
| **Phương pháp huấn luyện** | Training from Scratch (`pretrained = False`) | Training from Scratch (`pretrained = False`) |
| **Số lớp / Kích thước ảnh** | 8 lớp / `224 × 224 × 3` | 8 lớp / `224 × 224 × 3` |
| **Số Epochs tối đa** | 90 epochs (`lr_warmup = 5 epochs`) | 90 epochs (`lr_warmup = 5 epochs`) |
| **Batch Size / Optimizer** | 64 / `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) | 64 / `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`) |
| **LR Scheduler** | Linear Warmup (5 ep) + Cosine Annealing | Linear Warmup (5 ep) + Cosine Annealing |
| **EMA / Early Stopping** | `EMA decay = 0,999` / `patience = 20` | `EMA decay = 0,999` / `patience = 20` |
| **MixUp / CutMix (Mix Taper)** | `mix_prob = 0,4` ($\alpha_{mix}=0,2, \alpha_{cut}=1,0$), giảm về 0 cuối kỳ | `mix_prob = 0,4` ($\alpha_{mix}=0,2, \alpha_{cut}=1,0$), giảm về 0 cuối kỳ |
| **Dropout (Custom Head)** | Không (Linear đơn) | `Dropout(0,25)` → `Dropout(0,20)` |
| **Hàm mất mát (Loss)** | Cross-Entropy (`label_smoothing = 0,05`) | Class-Weighted Focal Loss ($\gamma = 1,5$, $\beta = 0,99$, `smoothing = 0,05`) |
| **Tiêu chí lưu `best_model.pt`** | Highest Validation Macro F1-score (EMA) | Highest Validation Macro F1-score (EMA) |

**Bảng 2.8.** Tổng hợp chi tiết các thay đổi kiến trúc Trước và Sau khi Custom.

| Khối kiến trúc | Trước Custom (Baseline) | Sau Custom (Đề xuất) | Ý nghĩa trên ảnh da liễu |
| :--- | :--- | :--- | :--- |
| **Attention** | Không có | CBAM (`Channel + Spatial`) / Coordinate Attention (`H & W`) | Tập trung vùng lõi & viền tổn thương, triệt tiêu nhiễu lông, thước đo, viền đen |
| **Pooling** | Global Average Pooling ($C$) | Dual Pooling: `AvgPool ‖ MaxPool` ($2C$) | Kết hợp nền màu tổng thể (Avg) và đốm sắc tố dị thường cục bộ (Max) |
| **Classifier Head** | `Linear(C → 8)` | `BN → Drop(0,25) → Linear → SiLU → BN → Drop(0,20) → Linear(8)` | Tăng khả năng chống overfitting nền, đạo hàm `SiLU` mượt hơn ReLU |
| **Hàm Loss** | Cross-Entropy chuẩn | Class-Weighted Focal Loss ($\gamma=1,5$, $\beta=0,99$) | Giảm chi phối của lớp `nv`, tăng gradient phạt sai cho ung thư & lớp hiếm |

### 2.4.5. Hàm mất mát và thuật toán cập nhật

Để xử lý tình trạng mất cân bằng lớp nghiêm trọng (ngay cả sau khi làm giàu, `nv` vẫn chiếm 44,2% trong khi `vasc` chỉ chiếm 2,0%), các mô hình tùy biến sử dụng **Multi-Class Focal Loss** (Lin et al., ICCV 2017 [8]) kết hợp trọng số lớp theo **Effective Number of Samples** (Cui et al., CVPR 2019 [9]) tính **duy nhất từ tập Train**:

$$\alpha_c \propto \frac{1 - \beta}{1 - \beta^{n_c}} \quad (\beta = 0,99), \qquad \mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^{\gamma} \log(p_t) \quad (\gamma = 1,5)$$

Trong đó $n_c$ là số mẫu huấn luyện của lớp $c$, $p_t$ là xác suất dự đoán cho lớp đúng, hệ số $(1 - p_t)^\gamma$ tự động hạ trọng số các mẫu dễ đoán (phần lớn `nv`) và dồn gradient vào các ca khó/ung thư. Bộ tối ưu sử dụng là **AdamW** (Loshchilov & Hutter, ICLR 2019 [11]) giúp tách biệt hoàn toàn Weight Decay khỏi bước cập nhật gradient thích nghi.

### 2.4.6. Lịch Learning Rate và lựa chọn Checkpoint

Vì cả 4 mô hình đều huấn luyện từ đầu (`warmup_epochs = 0`), tốc độ học bắt đầu từ `1e-3` và giảm mượt theo hàm cosine (`CosineAnnealingLR`) về `1e-6` trong 65 epochs. Khác với các bài toán cân bằng chọn checkpoint theo Accuracy, hệ thống chọn và lưu `best_model.pt` dựa trên **Validation Macro F1-score cao nhất** (không bao giờ sử dụng tập Test trong quá trình chọn checkpoint).

## 2.5. Đánh giá và phân tích kết quả

**Bảng 2.9.** Các độ đo đánh giá phân loại đa lớp trong bài toán y khoa.

| Độ đo | Công thức / Ý nghĩa | Vai trò trong bài toán da liễu |
| :--- | :--- | :--- |
| **Overall Accuracy** | $\sum TP / N$ | Đo tỷ lệ đúng chung (dễ bị lệch bởi lớp đa số `nv`) |
| **Precision lớp $i$** | $TP_i / (TP_i + FP_i)$ | Độ tin cậy khi mô hình cảnh báo bệnh $i$ |
| **Recall / Sensitivity lớp $i$** | $TP_i / (TP_i + FN_i)$ | **Quan trọng nhất với 4 lớp ung thư (`mel`, `bcc`, `scc`, `akiec`)** — hạn chế bỏ sót bệnh |
| **Specificity lớp $i$** | $TN_i / (TN_i + FP_i)$ | Khả năng loại trừ đúng các ca không mắc bệnh $i$ |
| **Macro F1-score** | $\frac{1}{8}\sum_{i=1}^{8} \frac{2 P_i R_i}{P_i + R_i}$ | **Tiêu chí chính** — đánh giá công bằng cả lớp lớn lẫn lớp hiếm |
| **Macro AUC-ROC (OvR)** | Trung bình diện tích dưới đường cong ROC 8 lớp | Đánh giá khả năng phân tách tổng quát độc lập ngưỡng phân loại |

### 2.5.1. Ma trận nhầm lẫn, phân tích lỗi và Grad-CAM
- **Ma trận nhầm lẫn chuẩn hóa theo hàng** giúp đọc trực tiếp Recall trên đường chéo chính và xác định các cặp bệnh dễ nhầm lẫn nhất (như `mel` ↔ `nv`/`bkl`, `akiec` ↔ `scc`).
- **Phân tích lỗi (Error Analysis):** Trích xuất các ca dự đoán sai tự tin nhất (ưu tiên các trường hợp False Negative ở nhóm ác tính).
- **Grad-CAM** (Selvaraju et al., ICCV 2017 [10]): Tính gradient ngược từ lớp tích chập cuối cùng để tạo bản đồ nhiệt 2D, so sánh song song vùng tập trung của `ResNet-34 Baseline` và `DermDense-CBAM-Dual`.

### 2.5.2. Các thách thức và giới hạn của phương pháp

**Bảng 2.10.** Tổng hợp thách thức và biện pháp xử lý trong đề tài.

| Thách thức | Biện pháp đã triển khai |
| :--- | :--- |
| Rò rỉ dữ liệu nhiều góc chụp (`lesion_id`) | Chia `StratifiedGroupKFold` theo `lesion_id` trước mọi xử lý + `verify_no_leakage()` |
| Trùng lặp ảnh giữa 3 nguồn | Lọc `image_id` + Perceptual Hash (`pHash`) loại bỏ 255 ảnh trùng |
| Mất cân bằng lớp nghiêm trọng | Mở rộng ISIC API + ISIC 2019 (tăng lớp hiếm 4–8×) + Class-Weighted Focal Loss |
| Nhiễu lông, thước đo, viền kính soi da | Border Crop + Shades of Gray + CBAM / Coordinate Attention + Grad-CAM |
| Tốc độ đọc ảnh 4K chậm trên Kaggle | Pre-cache `256 × 256` đa luồng 1 lần duy nhất (tăng tốc ~25–30×) |

---

# CHƯƠNG 3: THỰC NGHIỆM VÀ ĐÁNH GIÁ KẾT QUẢ

Toàn bộ kết quả trong Chương 3 được trích xuất trực tiếp từ phiên thực nghiệm **Version 10** chạy trên **Kaggle GPU NVIDIA Tesla P100** (100% Train from Scratch, 65 epochs, `batch_size = 64`, `seed = 42`, tập Test độc lập gồm **4.334 ảnh**).

## 3.1. Thực nghiệm 1: ResNet-34 Baseline (Mô hình gốc)

Mô hình `ResNet-34 Baseline` (21,29M tham số, hàm mất mát Cross-Entropy) hoàn tất đủ **65 epochs** trong **60,94 phút** (~56 giây/epoch). Mô hình đạt **Validation Macro F1 cao nhất là 61,56%** tại **Epoch 50** (Val Acc `69,93%`, Val AUC `0,9114`). Trên tập Test độc lập, mô hình đạt **Test Accuracy 66,87%**, **Test Macro Precision 60,36%**, **Test Macro Recall 55,75%**, **Test Macro F1 57,59%** và **Test Macro AUC 0,9024**.

**Bảng 3.1.** Các mốc hội tụ huấn luyện của ResNet-34 Baseline (`exp01_resnet34_baseline_ce`).

| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Val AUC | Val Recall (`mel`) | Val Recall (`scc`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 1,4731 | 1,4050 | 53,84% | 26,99% | 0,7935 | 34,70% | 10,00% |
| 5 | 1,2700 | 1,2919 | 55,64% | 34,73% | 0,8447 | 50,26% | 11,18% |
| 10 | 1,1641 | 1,1620 | 61,05% | 44,98% | 0,8895 | 58,84% | 15,29% |
| 20 | 1,0074 | 1,0874 | 65,24% | 54,34% | 0,9112 | 61,48% | 41,76% |
| 30 | 0,8959 | 1,0645 | 66,22% | 55,61% | 0,9107 | 54,35% | 26,47% |
| 40 | 0,7800 | 1,0733 | 66,91% | 59,49% | 0,9180 | 67,68% | 47,65% |
| **50 (Best)** | **0,6922** | **1,0605** | **69,93%** | **61,56%** | **0,9114** | **57,26%** | **37,06%** |
| 65 | 0,6370 | 1,0798 | 70,00% | 61,42% | 0,9084 | 57,12% | 39,41% |

**Nhận xét:** ResNet-34 Baseline có tốc độ hội tụ ổn định, tuy nhiên do dùng Cross-Entropy không trọng số nên độ nhạy trên lớp ung thư mở rộng **`scc`** trên tập Test chỉ đạt **31,94%** và Macro Recall bị kéo xuống **55,75%**.

## 3.2. Thực nghiệm 2: ResNet-34 + CBAM + Dual Pooling (Tùy biến 1-đối-1)

Mô hình `ResNet-34 + CBAM + DualPool` (21,59M tham số, Class-Weighted Focal Loss) dừng sớm tại **Epoch 61** sau **58,99 phút** nhờ cơ chế Early Stopping (`patience = 15`), đạt đỉnh Validation Macro F1 là **60,70%** tại **Epoch 46**. Trên tập Test, mô hình đạt **Test Accuracy 67,01%** (+0,14% so với Baseline), **Test Macro AUC 0,9144 (+1,20% so với Baseline)** và đặc biệt đạt **Recall ung thư hắc tố `mel` cao nhất trong cả bốn mô hình: 49,87% (+2,57% so với Baseline)**.

**Bảng 3.2.** Các mốc hội tụ huấn luyện của ResNet-34 + CBAM + DualPool (`exp02_resnet34_cbam_dual_focal`).

| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Val AUC | Val Recall (`mel`) | Val Recall (`scc`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 1,1206 | 0,9127 | 55,37% | 28,21% | 0,8142 | 47,49% | 7,65% |
| 5 | 0,8044 | 0,7555 | 60,89% | 36,65% | 0,8714 | 45,65% | 8,82% |
| 10 | 0,7049 | 0,6780 | 64,39% | 49,03% | 0,8936 | 46,70% | 18,82% |
| 20 | 0,5825 | 0,6242 | 66,43% | 55,29% | 0,9097 | 56,86% | 34,71% |
| 30 | 0,4971 | 0,6271 | 68,03% | 55,73% | 0,9113 | 56,99% | 27,65% |
| 40 | 0,4052 | 0,6377 | 67,76% | 58,54% | 0,9127 | 63,59% | 41,18% |
| **46 (Best)** | **0,3641** | **0,6405** | **68,99%** | **60,70%** | **0,9141** | **56,73%** | **37,06%** |
| 61 | 0,3105 | 0,6437 | 69,06% | 59,89% | 0,9160 | 56,73% | 39,41% |

**Nhận xét:** So sánh trực tiếp 1-đối-1 trên cùng backbone ResNet-34 cho thấy việc bổ sung CBAM + Dual Pooling + Focal Loss cải thiện rõ rệt khả năng phân tách xác suất (**Test AUC tăng +1,20%**) và độ nhạy trên lớp ác tính nguy hiểm nhất **`mel` (+2,57%)**, với mức tăng tham số không đáng kể (+1,44%).

## 3.3. Thực nghiệm 3: DermDense-CBAM-Dual (Mô hình đề xuất chủ lực)

Mô hình đề xuất **DermDense-CBAM-Dual** (8,14M tham số, Class-Weighted Focal Loss) hoàn tất **65 epochs** trong **114,26 phút**, đạt **Validation Macro F1 = 62,55%** và **Val AUC = 0,9258** tại **Epoch 52**. Trên tập Test độc lập, mô hình đứng đầu toàn diện cả 4 mô hình về **Test Accuracy (69,14%)**, **Test Macro Precision (62,27%)**, **Test Macro Recall (58,72%)**, **Test Macro F1 (60,27%)** và **Test Macro AUC (0,9206)**.

**Bảng 3.3.** Các mốc hội tụ huấn luyện của DermDense-CBAM-Dual (`exp03_dermdense_cbam_dual_focal`).

| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Val AUC | Val Recall (`mel`) | Val Recall (`scc`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 1,1168 | 0,9802 | 52,64% | 23,27% | 0,7876 | 45,25% | 0,00% |
| 5 | 0,8428 | 0,8131 | 58,60% | 35,85% | 0,8491 | 47,76% | 14,71% |
| 10 | 0,7490 | 0,7007 | 63,84% | 47,51% | 0,8839 | 48,68% | 27,06% |
| 20 | 0,5957 | 0,6050 | 67,46% | 55,06% | 0,9170 | 61,21% | 26,47% |
| 30 | 0,4892 | 0,5887 | 68,45% | 59,03% | 0,9202 | 60,69% | 33,53% |
| 40 | 0,3826 | 0,6055 | 68,79% | 61,25% | 0,9233 | 62,66% | 36,47% |
| **52 (Best)** | **0,2934** | **0,6146** | **70,78%** | **62,55%** | **0,9258** | **56,99%** | **39,41%** |
| 65 | 0,2604 | 0,6208 | 71,28% | 62,23% | 0,9273 | 57,78% | 35,29% |

### 3.3.1. Ma trận nhầm lẫn, ROC-AUC và Classification Report 8 lớp

**Bảng 3.4.** Báo cáo chỉ số y khoa từng lớp trên tập Test của DermDense-CBAM-Dual.

| Lớp | Tên đầy đủ | Nguy cơ cao | Support | Precision | Recall (Sensitivity) | Specificity | F1-Score | AUC (OvR) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `akiec` | Actinic Keratoses / Bowen's Disease | Có | 222 | 42,02% | 35,59% | 97,33% | 38,54% | 0,9062 |
| `bcc` | Basal Cell Carcinoma | Có | 639 | 67,32% | 69,64% | 94,11% | 68,46% | 0,9446 |
| `bkl` | Benign Keratosis-like Lesions | Không | 376 | 48,48% | 46,81% | 95,24% | 47,63% | 0,8669 |
| `df` | Dermatofibroma | Không | 103 | 68,54% | 59,22% | 99,33% | 63,54% | 0,9603 |
| `mel` | Melanoma | **Có** | 742 | 59,63% | 48,38% | 93,18% | 53,42% | 0,8649 |
| `nv` | Melanocytic Nevi | Không | 1.949 | 79,23% | 87,89% | 80,93% | 83,34% | 0,9229 |
| `scc` | Squamous Cell Carcinoma *(mở rộng)* | **Có** | 191 | 46,88% | 39,27% | 97,93% | 42,74% | 0,9165 |
| `vasc` | Vascular Lesions | Không | 82 | **86,08%** | **82,93%** | **99,74%** | **84,47%** | **0,9823** |

![Hình 3.2. Ma trận nhầm lẫn của DermDense-CBAM-Dual trên tập Test](../outputs/figures/eval/cm_dermdense_cbam_dual.png)
![Hình 3.3. Đường cong ROC-AUC 8 lớp (One-vs-Rest) của DermDense-CBAM-Dual](../outputs/figures/eval/roc_dermdense_cbam_dual.png)

**Phân tích sâu theo lớp:**
- Các lớp có hình thái đặc trưng rõ ràng đạt kết quả rất xuất sắc: **`vasc`** đạt F1 **84,47%**, AUC **0,9823**, Specificity **99,74%**; **`nv`** đạt F1 **83,34%**; **`bcc`** đạt F1 **68,46%**, AUC **0,9446**; **`df`** đạt AUC **0,9603**, Specificity **99,33%**.
- Trên lớp mở rộng **`scc`**, mô hình đạt **AUC 0,9165** và **Recall 39,27% (+7,33% so với Baseline)**. Các ca nhầm lẫn chủ yếu xảy ra giữa **`akiec` ↔ `scc`** (vốn nằm trên cùng một trục tiến triển tiền ung thư → ung thư tế bào vảy) và **`mel` ↔ `nv`/`bkl`** (tương đồng sắc tố giai đoạn sớm).

### 3.3.2. Phân tích lỗi (Error Analysis), UMAP sau huấn luyện và Grad-CAM

![Hình 3.4. Phân tích lỗi — Top các trường hợp dự đoán sai tự tin nhất](../outputs/figures/eval/error_analysis_dermdense_cbam_dual.png)
![Hình 3.5. Bản đồ UMAP 2D không gian đặc trưng học được sau huấn luyện](../outputs/figures/eval/umap_post_train_dermdense_cbam_dual.png)
![Hình 3.6. So sánh trực quan Grad-CAM: Ảnh gốc | ResNet-34 Baseline | DermDense-CBAM-Dual](../outputs/figures/eval/gradcam_baseline_vs_custom.png)

So sánh bản đồ **UMAP 2D sau huấn luyện (Hình 3.5)** với UMAP đặc trưng thô trước huấn luyện (Hình 2.8) cho thấy các cụm bệnh đã tách biệt rõ rệt hơn rất nhiều. Đặc biệt, đối chiếu **Grad-CAM (Hình 3.6)** chứng minh `DermDense-CBAM-Dual` tập trung vùng nhiệt đỏ chặt vào trung tâm và ranh giới tổn thương da, giảm hẳn hiện tượng phân tán ra vùng nền/lông/viền tối như ở `ResNet-34 Baseline`.

## 3.4. Thực nghiệm 4: EfficientNet-B0 + Coordinate Attention (Mô hình hạng nhẹ)

Mô hình `EfficientNet-B0 + Coordinate Attention` (chỉ **5,16M tham số**, file trọng số **20 MB**) hoàn tất **65 epochs** trong **67,98 phút**, đạt **Validation Macro F1 cao nhất trong cả 4 mô hình (62,73%)** tại **Epoch 54**. Trên tập Test, mô hình đạt **Test Accuracy 67,98% (+1,11% vs Baseline)**, **Test Macro F1 59,07% (+1,48% vs Baseline)**, **Test Macro AUC 0,9108**, và **Recall `bcc` cao nhất cả 4 mô hình (72,77%, +7,20% vs Baseline)**.

**Bảng 3.5.** Các mốc hội tụ huấn luyện của EfficientNet-B0 + CA (`exp04_efficientnet_b0_ca_focal`).

| Epoch | Train Loss | Val Loss | Val Acc | Val Macro F1 | Val AUC | Val Recall (`mel`) | Val Recall (`scc`) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 1,1822 | 0,9945 | 55,12% | 21,81% | 0,7874 | 42,08% | 4,71% |
| 5 | 0,8409 | 0,8230 | 57,89% | 32,08% | 0,8458 | 55,01% | 1,18% |
| 10 | 0,7415 | 0,7053 | 63,48% | 48,89% | 0,8835 | 52,24% | 31,76% |
| 20 | 0,6022 | 0,6247 | 67,25% | 56,31% | 0,9105 | 53,69% | 38,24% |
| 30 | 0,4998 | 0,5896 | 68,47% | 58,94% | 0,9170 | 57,78% | 38,24% |
| 40 | 0,4099 | 0,6386 | 69,29% | 61,65% | 0,9191 | 59,63% | 47,06% |
| **54 (Best)** | **0,3148** | **0,6841** | **70,12%** | **62,73%** | **0,9173** | **54,75%** | **38,82%** |
| 65 | 0,2957 | 0,6792 | 69,61% | 61,58% | 0,9171 | 52,11% | 41,18% |

## 3.5. So sánh và nhận xét tổng hợp bốn mô hình (Phiên bản nâng cấp Version 11 — EMA + MixUp/CutMix + 90 Epochs)

### 3.5.1. So sánh hiệu suất Single-view, 4-view TTA và Soft-Voting Ensemble

**Bảng 3.6.** So sánh hiệu suất Single-view, 4-view TTA và Soft-Voting Ensemble 4 mô hình trên tập Test (Version 11 — 100% Train from Scratch, 90 epochs, EMA + MixUp/CutMix).

| Mô hình | Chế độ suy luận | Top-1 Acc | Top-3 Acc | Macro Recall | Macro F1 | Macro AUC | Rec `mel` | Rec `scc` | Đúng / Sai |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `ResNet-34 Baseline` | Single-view | 69,82% | 92,91% | 57,68% | 60,57% | 0,9137 | 52,01% | **43,22%** | 2.994 / 1.294 |
| `ResNet-34 Baseline` | 4-view TTA | 71,32% | 93,73% | 59,42% | 62,57% | 0,9186 | 55,08% | 42,71% | 3.058 / 1.230 |
| `ResNet-34 + CBAM` | Single-view | 69,68% | 92,84% | 54,88% | 58,84% | 0,9162 | 52,27% | 36,68% | 2.988 / 1.300 |
| `ResNet-34 + CBAM` | 4-view TTA | 69,99% | 93,26% | 54,99% | 58,98% | 0,9201 | 52,81% | 35,18% | 3.001 / 1.287 |
| **`DermDense-CBAM-Dual`** | Single-view | **71,74%** | 93,80% | 57,86% | 62,34% | 0,9266 | 51,07% | 39,20% | 3.076 / 1.212 |
| **`DermDense-CBAM-Dual`** | **4-view TTA** | **72,46%** | 93,75% | 58,74% | **63,06%** | 0,9292 | 52,94% | 39,20% | 3.107 / 1.181 |
| `EfficientNet-B0 + CA` | Single-view | 69,59% | 93,80% | 53,30% | 57,68% | 0,9247 | 49,33% | 33,17% | 2.984 / 1.304 |
| `EfficientNet-B0 + CA` | 4-view TTA | 70,27% | 94,01% | 54,43% | 59,00% | **0,9304** | 50,80% | 36,68% | 3.013 / 1.275 |
| **`Ensemble 4 Mô hình`** | Single-view | 72,11% | 94,24% | 58,54% | 62,88% | 0,9343 | 53,48% | 40,20% | 3.092 / 1.196 |
| **`Ensemble 4 Mô hình`** | **4-view TTA** | **72,69%** | **94,52%** | **59,53%** | **63,85%** | **0,9360** | **55,75%** | 40,70% | **3.117 / 1.171** |

### 3.5.2. So sánh F1-score theo từng lớp giữa bốn mô hình

**Bảng 3.7.** So sánh F1-score trên tập Test (4-view TTA) theo từng lớp của bốn mô hình.

| Lớp | `ResNet-34 Baseline` | `ResNet-34 + CBAM` | **`DermDense-CBAM-Dual`** | `EfficientNet-B0 + CA` | Mô hình tốt nhất |
| :--- | :-: | :-: | :-: | :-: | :--- |
| `akiec` | 0,4435 | 0,4324 | **0,4728** | 0,3980 | **DermDense-CBAM-Dual** |
| `bcc` | 0,7121 | 0,6884 | **0,7273** | 0,6971 | **DermDense-CBAM-Dual** |
| `bkl` | 0,4630 | 0,4181 | **0,5146** | 0,4252 | **DermDense-CBAM-Dual** |
| `df` | 0,6596 | 0,6339 | **0,6630** | 0,6000 | **DermDense-CBAM-Dual** |
| `mel` | **0,5920** | 0,5762 | 0,5884 | 0,5732 | ResNet-34 Baseline |
| `nv` | 0,8426 | 0,8425 | **0,8500** | 0,8357 | **DermDense-CBAM-Dual** |
| `scc` | **0,5136** | 0,4444 | 0,4800 | 0,4710 | ResNet-34 Baseline |
| `vasc` | **0,7789** | 0,6824 | 0,7485 | 0,7200 | ResNet-34 Baseline |

### 3.5.3. Đối chiếu dự đoán theo cặp (`Pairwise Agreement`) và Lỗi độ tự tin cao (`Confidence ≥ 0,80`)

**Bảng 3.8.** Đối chiếu dự đoán đúng/sai theo cặp trên tập Test (4.288 ảnh).

| Cặp mô hình (A vs B) | Cả hai đúng | Chỉ A đúng | Chỉ B đúng | Cả hai sai |
| :--- | :-: | :-: | :-: | :-: |
| `ResNet-34 Baseline` vs `DermDense-CBAM-Dual` | 2.750 | 244 | **326** | 968 |
| `ResNet-34 + CBAM` vs `DermDense-CBAM-Dual` | 2.761 | 227 | **315** | 985 |
| `DermDense-CBAM-Dual` vs `EfficientNet-B0 + CA` | 2.778 | **298** | 206 | 1.006 |
| `ResNet-34 Baseline` vs `EfficientNet-B0 + CA` | 2.672 | 322 | 312 | 982 |

**Bảng 3.9.** Phân tích rủi ro dự đoán sai ở độ tự tin cao (`Confidence ≥ 0,80`) — Hiệu chuẩn an toàn y khoa.

| Mô hình | Tổng số ca `Conf ≥ 0,80` | Dự đoán Đúng | Dự đoán Sai | **Tỷ lệ lỗi tự tin cao (%)** |
| :--- | :-: | :-: | :-: | :-: |
| `ResNet-34 Baseline` (CE) | 2.246 | 1.942 | 304 | 13,54% *(quá tự tin)* |
| `ResNet-34 + CBAM` (Focal) | 1.224 | 1.151 | 73 | **5,96%** *(giảm 2,3×)* |
| **`DermDense-CBAM-Dual`** (Focal) | 1.082 | 1.031 | 51 | **4,71%** *(giảm 2,9×)* |
| **`EfficientNet-B0 + CA`** (Focal) | 866 | 841 | 25 | **2,89%** *(giảm 4,7×)* |

![Hình 3.1. Đường cong Validation Loss và Validation Macro F1 của 4 mô hình qua 90 epochs](../outputs/figures/eval/eval_learning_curves.png)
![Hình 3.7. Biểu đồ so sánh hiệu năng toàn diện giữa Mô hình gốc và 3 Mô hình biến đổi](../outputs/figures/eval/model_before_after_bar_comparison.png)

### 3.5.4. Phân tích độ phức tạp mô hình

**Bảng 3.10.** Độ phức tạp, kích thước tệp trọng số và thời gian huấn luyện trên GPU P100 (Version 11).

| Mô hình | Tổng số tham số | Tỷ lệ so với Baseline | Kích thước `best_model.pt` | Thời gian train (P100) |
| :--- | :---: | :---: | :---: | :---: |
| `ResNet-34 Baseline` | 21.288.776 (21,29M) | 1,00× | 81,3 MB | 78,77 phút |
| `ResNet-34 + CBAM` | 21.594.734 (21,59M) | 1,01× | 82,5 MB | 89,99 phút |
| **`DermDense-CBAM-Dual`** | **8.142.826 (8,14M)** | **0,38× (nhẹ hơn 2,6×)** | **31,7 MB** | 138,89 phút |
| **`EfficientNet-B0 + CA`** | **5.155.796 (5,16M)** | **0,24× (nhẹ hơn 4,1×)** | **20,0 MB** | 84,19 phút |

### 3.5.5. Tổng kết nhận xét so sánh
1. **`DermDense-CBAM-Dual` là mô hình đơn mạnh nhất toàn diện:** Nhẹ hơn mô hình gốc **2,6 lần** nhưng thắng ròng **+82 ảnh** so với `ResNet-34 Baseline`, dẫn đầu trên **5/8 lớp** (`akiec`, `bcc`, `bkl`, `df`, `nv`), đạt **72,46% Top-1 Acc**, **63,06% Macro F1** và **0,9292 AUC** với 4-view TTA.
2. **Hiệu quả rõ rệt của EMA + MixUp/CutMix + 90 epochs:** Giúp toàn bộ 4 mô hình tăng thêm **+2,5% đến +3,5%** Accuracy và Macro F1 so với vòng 65 epochs trước đó; kết hợp **Soft-Voting Ensemble 4 mô hình + 4-view TTA** đẩy kết quả lên mức cao nhất: **72,69% Top-1 Acc**, **94,52% Top-3 Acc**, **63,85% Macro F1**, **0,9360 Macro AUC** và **55,75% Recall `mel`**.
3. **An toàn hiệu chuẩn xác suất vượt trội cho y khoa:** Trong khi `ResNet-34 Baseline` (Cross-Entropy) bị lỗi quá tự tin tới **13,54%** ở ngưỡng `Conf ≥ 0,80`, các mô hình tùy biến với Focal Loss + Attention giảm tỷ lệ lỗi tự tin cao xuống chỉ còn **4,71%** (`DermDense`) và **2,89%** (`EfficientNet-B0 + CA`) — an toàn hơn gấp **3 đến 4,7 lần** khi trình bày kết quả hỗ trợ tham khảo!

---

# CHƯƠNG 4: TRIỂN KHAI ỨNG DỤNG

## 4.1. Ứng dụng Web nhận diện bệnh về da (Streamlit + Grad-CAM)

Để hiện thực hóa kết quả nghiên cứu thành sản phẩm trực quan phục vụ trình diễn và kiểm thử, đề tài xây dựng ứng dụng Web chạy cục bộ bằng **Streamlit** ([app/streamlit_app.py](../app/streamlit_app.py)), nạp trực tiếp các tệp trọng số `best_model.pt` đã huấn luyện từ Kaggle mà không cần chuyển đổi trung gian, hỗ trợ suy luận mượt trên cả CPU lẫn GPU (NVIDIA GTX 1650).

### 4.1.1. Các tính năng chính của ứng dụng
- **Chuyển đổi linh hoạt giữa 4 mô hình:** Thanh công cụ bên trái cho phép chọn trực tiếp bất kỳ kiến trúc nào trong 4 mô hình (`DermDense-CBAM-Dual`, `ResNet-34 + CBAM`, `EfficientNet-B0 + CA`, `ResNet-34 Baseline`) để so sánh kết quả trên cùng một ảnh đầu vào.
- **Tùy chọn tiền xử lý ảnh da liễu trực tiếp:** Bật/tắt **Border Crop**, **Shades of Gray Color Constancy**, **DullRazor Hair Removal** và thanh trượt điều chỉnh độ đậm bản đồ nhiệt Grad-CAM.
- **Hiển thị trực quan 3 khung song song:** `[1. Ảnh gốc tải lên] | [2. Ảnh sau tiền xử lý 224×224] | [3. Bản đồ nhiệt Grad-CAM]`.
- **Trả về Top-3 chẩn đoán xác suất & Cảnh báo nguy cơ:** Hiển thị thanh tiến trình xác suất Softmax Top-3, tên tiếng Việt/tiếng Anh và cảnh báo đỏ nổi bật khi mô hình dự đoán thuộc nhóm 4 bệnh ác tính/tiền ung thư (`mel`, `bcc`, `scc`, `akiec`).
- **Tuyên bố miễn trừ trách nhiệm y tế:** Hiển thị rõ ràng ngay đầu giao diện để người dùng nắm đúng giới hạn học thuật của hệ thống.

### 4.1.2. Lợi ích
- Tái sử dụng trực tiếp tệp trọng số `best_model.pt` gọn nhẹ (20–32 MB cho hai mô hình tối ưu).
- Hỗ trợ giải thích trực quan bằng Grad-CAM ngay trên trình duyệt, giúp giảng viên và người dùng kiểm chứng mô hình đang nhìn vào vùng tổn thương da chứ không phải nhiễu nền.

### 4.1.3. Giao diện Web
Ứng dụng khởi chạy bằng lệnh `streamlit run app/streamlit_app.py` tại địa chỉ `http://localhost:8501`, đi kèm 3 ảnh soi da mẫu thực tế (`mel`, `scc`, `vasc`) tại `outputs/demo_samples/images/` để kiểm thử nhanh. *(Chèn ảnh chụp màn hình giao diện Streamlit khi chạy thử thực tế.)*

---

# CHƯƠNG 5: KẾT LUẬN

## 5.1. Đánh giá sản phẩm

**Bảng 5.1.** Bảng đánh giá mức độ hoàn thành các hạng mục của đồ án.

| STT | Mục tiêu ban đầu | Mức độ hoàn thành | Kết quả đạt được chi tiết |
| :-: | :--- | :-: | :--- |
| 1 | Thu thập, mở rộng & kiểm toán dữ liệu | **100%** | Hợp nhất 3 nguồn (HAM10000 + ISIC 2019 + ISIC API v2), lọc 255 ảnh trùng `pHash` → **29.016 ảnh sạch (8 lớp)**; chia 70/15/15 theo `lesion_id` (`0` rò rỉ) |
| 2 | Custom dữ liệu, biến ngoại sinh, Encode & Giảm chiều | **100%** | Thêm `uv_exposure_risk`, `age_risk_group`, 15 đặc trưng ABCD; Encode/Scale chỉ fit Train; xuất đủ 11 biểu đồ EDA, Preprocessing & PCA/t-SNE/UMAP 300 DPI |
| 3 | Thiết kế & huấn luyện 4 mô hình 100% From Scratch | **100%** | Huấn luyện công bằng 4 kiến trúc (`65 epochs`, `seed = 42`) trên Kaggle P100; **`DermDense-CBAM-Dual`** thắng toàn diện Baseline (**Macro F1 60,27%**, **AUC 0,9206**) |
| 4 | Đánh giá chuyên sâu, Grad-CAM & Ứng dụng Demo | **100%** | Xuất đủ Learning Curves, CM, ROC-AUC, Error Analysis, UMAP sau train, Grad-CAM so sánh Baseline vs Custom và ứng dụng Web Demo Streamlit |

## 5.2. Hướng phát triển

### 5.2.1. Cải thiện và mở rộng dữ liệu (Data-centric AI)
- Tiếp tục mở rộng dữ liệu cho các lớp có Recall còn khiêm tốn như `akiec`, `scc` và cặp dễ nhầm `mel`–`nv` thông qua thu thập thêm ảnh có sinh thiết xác nhận và bổ sung ảnh chụp lâm sàng (smartphone) để tăng khả năng ứng dụng ngoài thực tế.
- Kiểm tra chéo chất lượng nhãn trên các mẫu bị dự đoán sai với độ tự tin cao (*Error Analysis*).

### 5.2.2. Nâng cấp mô hình và thuật toán
- **Hợp nhất đa phương thức (Multimodal Fusion):** Kết hợp trực tiếp nhánh CNN xử lý ảnh với nhánh MLP xử lý bảng biến ngoại sinh (`uv_exposure_risk`, `age`, `sex`, `localization`) và 15 đặc trưng ABCD đã mã hóa.
- **Tăng độ ổn định suy luận:** Áp dụng **Test-Time Augmentation (TTA)** 4 góc lật, huấn luyện lặp trên nhiều hạt giống ngẫu nhiên (`seed = 42, 123, 2026`) và kết hợp **Ensemble** giữa `DermDense-CBAM-Dual` và `EfficientNet-B0 + CA`.
- **Tối ưu triển khai thực tế:** Áp dụng **Knowledge Distillation** từ `DermDense-CBAM-Dual` sang `EfficientNet-B0 + CA` kèm **Quantization (INT8 / ONNX)** để chạy thời gian thực trên thiết bị di động.

---

# TÀI LIỆU THAM KHẢO

[1] Tschandl, P., Rosendahl, C., & Kittler, H. (2018). *The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions*. Scientific Data, 5, 180161.  
[2] Combalia, M., Codella, N. C., Rotemberg, V., et al. (2019). *BCN20000: Dermoscopic Lesions in the Wild* & *ISIC 2019 Challenge Dataset*. arXiv:1908.02288.  
[3] He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. IEEE/CVF CVPR.  
[4] Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). *Densely Connected Convolutional Networks*. IEEE/CVF CVPR.  
[5] Tan, M., & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.  
[6] Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). *CBAM: Convolutional Block Attention Module*. ECCV.  
[7] Hou, Q., Zhou, D., & Feng, J. (2021). *Coordinate Attention for Efficient Mobile Network Design*. IEEE/CVF CVPR.  
[8] Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection*. IEEE/CVF ICCV.  
[9] Cui, Y., Jia, M., Lin, T.-Y., Song, Y., & Belongie, S. (2019). *Class-Balanced Loss Based on Effective Number of Samples*. IEEE/CVF CVPR.  
[10] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. IEEE/CVF ICCV.  
[11] Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization (AdamW)*. ICLR.  
[12] PyTorch, timm & Albumentations Official Documentation: https://pytorch.org/docs/stable/ ; https://huggingface.co/docs/timm/ ; https://albumentations.ai/.

