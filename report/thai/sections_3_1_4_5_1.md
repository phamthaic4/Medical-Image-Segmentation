# Nháp Báo cáo cuối (phần Thành viên A — Thái)

Phạm vi theo phân công §10.4 (`KeHoach_BTL_PhanDoanAnhYTe_Final.md`, mục tiêu ~2,4 trang ACL hai cột + BibTeX References):
- **§3.1.** Kiến trúc nhánh CNN: U-Net tự cài (M1) và U-Net-ResNet34 (M2)
- **§4.1–4.2.** Dữ liệu, thiết lập thực nghiệm và Bảng kết quả chính (Bảng 2×2)
- **§5.1.** Phân tích nhánh CNN, hiệu quả theo kích thước polyp và ca lỗi điển hình
- **References (BibTeX)** sẵn sàng ghép vào template ACL

Mọi số liệu trong tài liệu này được trích trực tiếp từ `results/eda_stats.csv`, `results/results.csv`, `results/lr_search_unet.csv`, `results/lr_search_unet_r34.csv`, `results/a_track/tables.md`, `results/a_track/worst10_cnn.csv` và đối chiếu với `results/c_track/tables.md`, `report/long/error_analysis.md`.

---

## 3.1. Nhánh CNN: U-Net tự cài (M1) và U-Net-ResNet34 (M2)

Để khảo sát tác động của trọng số tiền huấn luyện (ImageNet) trên cùng họ kiến trúc tích chập (CNN), chúng tôi xây dựng hai mô hình thuộc họ U-Net \citep{ronneberger2015unet} dùng chung giao diện đầu vào/ra: tensor ảnh chuẩn hóa kích thước $B \times 3 \times 256 \times 256$ và đầu ra logit thô $B \times 1 \times 256 \times 256$ (chưa qua hàm sigmoid để kết hợp ổn định với `BCEWithLogitsLoss`).

### M1: U-Net tự cài từ đầu (`src/models/unet.py`)
Khối cơ sở `DoubleConv` gồm hai tầng tích chập $3 \times 3$ (`padding=1`, `bias=False`), mỗi tầng nối tiếp bằng `BatchNorm2d` và `ReLU`. Nhánh encoder có 4 tầng với số kênh tăng gấp đôi sau mỗi bước giảm độ phân giải bằng `MaxPool2d(2, 2)`: $64 \rightarrow 128 \rightarrow 256 \rightarrow 512$, tương ứng kích thước không gian $256^2 \rightarrow 128^2 \rightarrow 64^2 \rightarrow 32^2$. Nút cổ chai (bottleneck) ở độ phân giải $16 \times 16$ có 1.024 kênh kèm `Dropout2d(0.3)` để giảm quá khớp trên tập dữ liệu nhỏ. Nhánh decoder gồm 4 tầng giải mã dùng tích chập chuyển vị `ConvTranspose2d(kernel=2, stride=2)` tăng gấp đôi kích thước, ghép nối theo chiều kênh (`torch.cat`) với đặc trưng đối xứng từ encoder qua skip connection rồi đi qua `DoubleConv` ($512 \rightarrow 256 \rightarrow 128 \rightarrow 64$). Cuối cùng, một lớp `Conv2d(64, 1, kernel=1)` chiếu về 1 kênh logit. Toàn bộ mạng được tự cài bằng PyTorch thuần và khởi tạo ngẫu nhiên, gồm **31.037.633 tham số** (~31,04M).

### M2: U-Net-ResNet34 tiền huấn luyện (`src/models/unet_r34.py`)
Để tách riêng vai trò của đặc trưng tiền huấn luyện trên ảnh tự nhiên, chúng tôi giữ cấu trúc giải mã dạng U-Net và thay encoder bằng mạng ResNet-34 \citep{he2016resnet} đã tiền huấn luyện trên ImageNet, cài đặt qua thư viện `segmentation-models-pytorch` \citep{iakubovskii2019smp} (`encoder_weights="imagenet"`, `activation=None`). Decoder vẫn được khởi tạo ngẫu nhiên và huấn luyện cùng encoder trên Kvasir-SEG. M2 có tổng cộng **24.436.369 tham số** (~24,44M), ít hơn M1 khoảng 21% nhờ các khối residual và nút cổ chai 512 kênh thay vì 1.024 kênh.

| Mô hình | Nguồn cài đặt | Khởi tạo encoder | Đầu vào → Bottleneck → Đầu ra | Tham số |
| --- | --- | --- | --- | ---: |
| M1: U-Net | Tự cài (`src/models/unet.py`) | Ngẫu nhiên (Scratch) | $3\times256^2 \rightarrow 1024\times16^2 \rightarrow 1\times256^2$ | 31,04M |
| M2: U-Net-R34 | `smp.Unet` (`src/models/unet_r34.py`) | ImageNet (`resnet34`) | $3\times256^2 \rightarrow 512\times8^2 \rightarrow 1\times256^2$ | 24,44M |

*(Ghi rõ phạm vi đóng góp theo yêu cầu môn học: M1, pipeline dữ liệu/augmentation, các hàm loss, metric và module suy luận `src/infer.py` được tự cài đặt; M2 sử dụng encoder ResNet-34 từ `segmentation-models-pytorch`, M3/M4 từ Hugging Face `transformers`, và E6 từ `facebook/sam-vit-base`.)*

---

## 4. Thực nghiệm

### 4.1. Tập dữ liệu, tiền xử lý và giao thức huấn luyện

**Tập dữ liệu Kvasir-SEG.** Toàn bộ thí nghiệm được thực hiện trên bộ Kvasir-SEG \citep{jha2020kvasirseg} gồm 1.000 cặp ảnh nội soi đại trực tràng và mặt nạ polyp nhị phân, không có ảnh rỗng (`0/1.000`). Độ phân giải gốc biến thiên rộng: chiều rộng 332–1.920 px (trung vị 621 px) và chiều cao 352–1.072 px (trung vị 530 px), tập trung quanh $622 \times 530$ đến $626 \times 547$ px. Tỉ lệ diện tích polyp dao động từ **0,47% đến 81,18%** diện tích khung hình (trung vị 11,40%, trung bình 15,39%), trong đó 820 ảnh có 1 vùng polyp đơn và 180 ảnh (18,0%) chứa 2–10 vùng rời nhau.

**Chia tập cố định.** Mọi mô hình và nhánh thực nghiệm dùng chung tệp `data/splits/splits.csv` (seed 42, chia ngẫu nhiên theo ảnh theo tỉ lệ **800 / 100 / 100** cho `train` / `val` / `test`). Tập `test` được giữ kín và chỉ đánh giá đúng một lần trên checkpoint có `val Dice` cao nhất. Phân bố 3 nhóm kích thước polyp theo tỉ lệ diện tích trên từng tập được trình bày ở Bảng 1.

**Bảng 1.** Phân bố nhóm kích thước polyp (tỉ lệ diện tích mặt nạ trên toàn ảnh) theo tập chia cố định.

| Tập | Nhỏ (< 5%) | Vừa (5–20%) | Lớn (> 20%) | Tổng |
| --- | ---: | ---: | ---: | ---: |
| `train` | 172 (21,5%) | 423 (52,9%) | 205 (25,6%) | 800 |
| `val` | 10 (10,0%) | 54 (54,0%) | 36 (36,0%) | 100 |
| `test` | 18 (18,0%) | 57 (57,0%) | 25 (25,0%) | 100 |
| **Tổng** | **200 (20,0%)** | **534 (53,4%)** | **266 (26,6%)** | **1.000** |

**Tiền xử lý và tăng cường dữ liệu.** Mặt nạ gốc dạng JPEG được nhị phân hóa bằng ngưỡng `> 127` trước khi biến đổi, kiểm tra hậu điều kiện chỉ còn `{0, 1}`. Ảnh được đưa về kích thước cố định $256 \times 256$ bằng nội suy song tuyến (`INTER_LINEAR`), còn mặt nạ bắt buộc dùng nội suy láng giềng gần (`INTER_NEAREST`) để không tạo giá trị trung gian tại biên; ảnh sau đó được chuẩn hóa theo phân bố ImageNet ($\mu=(0{,}485, 0{,}456, 0{,}406)$, $\sigma=(0{,}229, 0{,}224, 0{,}225)$). Trong `src/transforms.py`, nhóm định nghĩa ba mức augmentation (chỉ áp dụng cho `train`; `val`/`test` giữ xác định):
- `none`: chỉ resize và chuẩn hóa;
- `basic` (mặc định cho E1–E5): lật ngang/dọc ($p=0{,}5$), biến đổi affine xoay $\pm 30^\circ$, co giãn $0{,}9\text{–}1{,}1$, dịch chuyển $\pm 6\%$ ($p=0{,}5$, biên 0, mask dùng `INTER_NEAREST`), và chỉnh độ sáng/tương phản $\pm 0{,}2$ ($p=0{,}5$);
- `strong` (dùng trong ablation E7): bổ sung `GaussianBlur` hoặc `GaussNoise` ($p=0{,}5$).

**Siêu tham số, dò learning rate và phần cứng.** Mọi run huấn luyện có giám sát dùng optimizer AdamW \citep{loshchilov2019adamw} (`weight_decay = 1e-4`), lịch cosine warmup 3 epoch, mixed precision FP16 (`AMP`), dừng sớm (`early stopping`) với `patience = 15` theo `val Dice` và hàm mất mát mặc định $0{,}5\,\mathrm{BCEWithLogits} + 0{,}5\,\mathrm{Dice}$. Với mỗi cấu hình kiến trúc, nhóm dò learning rate trên tập `val` trong 40 epoch (seed 0, không nhìn tập `test`) rồi chạy đủ **3 seed** (`0, 1, 2`) tối đa 100 epoch (riêng E3 dùng lịch 40 epoch đã chốt qua validation; E3 và E4 dùng batch size 4, còn E1, E2, E5, E7 dùng batch size 16).
- **Dò LR E1 (U-Net scratch):** `1e-3` $\rightarrow$ 0,8407; **`3e-4` $\rightarrow$ 0,8433**; `1e-4` $\rightarrow$ 0,8377 $\Rightarrow$ chọn `lr = 3e-4`.
- **Dò LR E2 (U-Net-R34 pretrained):** `3e-4` $\rightarrow$ 0,8959; **`1e-4` $\rightarrow$ 0,8975**; `3e-5` $\rightarrow$ 0,8607 $\Rightarrow$ chọn `lr = 1e-4`.

E1 và E2 được huấn luyện trên GPU Kaggle (T4/P100); E3 trên GPU Windows local; E4 trên Colab T4 (và đánh giá phục hồi artifact trên CPU FP32); E5–E7 trên RTX 4060 Laptop 8 GB. Do khác biệt phần cứng đánh giá (GPU FP16 ở E1/E2 so với CPU FP32 ở artifact E3/E4), thời gian suy luận `ms/ảnh` trong các file log không dùng để so sánh trực tiếp tốc độ giữa CNN và Transformer.

### 4.2. Bảng kết quả chính (Bảng 2×2 và đối chiếu toàn bộ thực nghiệm)

Bảng 2 tổng hợp ma trận so sánh trọng tâm $2 \times 2$ (Kiến trúc $\times$ Tiền huấn luyện) trên 100 ảnh `test` Kvasir-SEG (trung bình $\pm$ độ lệch chuẩn mẫu qua 3 seed, ngưỡng 0,5). Bảng 3 đặt kết quả các nhánh mở rộng (E5 hàm mất mát, E7 augmentation, E6 SAM zero-shot) cạnh mốc E2 để có bức tranh toàn cục.

**Bảng 2.** Bảng $2 \times 2$ so sánh CNN (E1, E2) và Transformer (E3, E4) trên tập `test` Kvasir-SEG (mean $\pm$ std qua 3 seed, loss `BCE+Dice`, augmentation `basic`).

| Thí nghiệm / Mô hình | Tiền huấn luyện | LR | Test Dice ↑ | Test IoU ↑ | Precision ↑ | Recall ↑ | Tham số |
| --- | --- | :---: | :---: | :---: | :---: | :---: | ---: |
| **E1:** U-Net scratch (M1) | Không | `3e-4` | 0,862 ± 0,021 | 0,784 ± 0,027 | 0,879 ± 0,015 | 0,891 ± 0,025 | 31,04M |
| **E2:** U-Net-R34 (M2) | ImageNet | `1e-4` | **0,898 ± 0,015** | **0,838 ± 0,020** | 0,893 ± 0,015 | **0,932 ± 0,017** | 24,44M |
| **E4:** SegFormer-B2 scratch (M4) | Không | `1e-4` | 0,795 ± 0,016 | 0,702 ± 0,020 | 0,819 ± 0,013 | 0,835 ± 0,011 | 27,35M |
| **E3:** SegFormer-B2 (M3) | ImageNet | `3e-4` | 0,892 ± 0,015 | 0,828 ± 0,021 | **0,900 ± 0,004** | 0,917 ± 0,030 | 27,35M |

**Bảng 3.** Tóm tắt các thực nghiệm mở rộng (E5, E7 trên nền U-Net-R34; E6 SAM zero-shot) so với mốc E2.

| Nhóm | Cấu hình | Số seed | Test Dice ↑ | Test IoU ↑ | Precision ↑ | Recall ↑ |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **Mốc E2** | U-Net-R34 + `BCE+Dice`, `basic` | 3 | 0,898 ± 0,015 | 0,838 ± 0,020 | 0,893 ± 0,015 | 0,932 ± 0,017 |
| **E5 (Loss)** | U-Net-R34 + `Dice` | 3 | 0,887 ± 0,013 | 0,822 ± 0,018 | 0,892 ± 0,008 | 0,915 ± 0,023 |
| **E5 (Loss)** | U-Net-R34 + `Focal` ($\gamma=2, \alpha=0{,}25$) | 3 | 0,896 ± 0,007 | 0,832 ± 0,010 | **0,939 ± 0,012** | 0,884 ± 0,005 |
| **E5 (Loss)** | U-Net-R34 + `Tversky` ($\alpha=0{,}3, \beta=0{,}7$) | 3 | **0,901 ± 0,007** | **0,840 ± 0,005** | 0,889 ± 0,006 | **0,942 ± 0,011** |
| **E7 (Aug)** | U-Net-R34 + `none` / `basic` / `strong` (s0) | 1 | 0,885 / 0,884 / 0,878 | 0,825 / 0,819 / 0,808 | 0,913 / 0,892 / 0,871 | 0,893 / 0,912 / 0,921 |
| **E6 (SAM)** | Hộp GT / Hộp nhiễu $\pm 10\%$ / 1 điểm *(cận trên)* | 1 / 3 / 1 | 0,916 / 0,873 / 0,576 | 0,856 / 0,802 / 0,496 | 0,967 / 0,949 / 0,883 | 0,876 / 0,825 / 0,602 |

*(Hình minh họa tham chiếu: `results/figures/a_track/table_2x2_and_sizes.png`. Toàn bộ số trong Bảng 2–4 lấy từ `results/results_final.csv`, sinh bằng `python scripts/build_results_final.py`. Lưu ý từ kiểm định theo cặp: không loss nào trong E5 khác mốc BCE+Dice có ý nghĩa sau hiệu chỉnh Holm; SAM hộp GT có Dice trung bình cao hơn E2 (+0,018) nhưng chỉ thắng 42/100 ảnh, tức ưu thế đến từ ít ca thất bại nặng hơn chứ không phải tốt hơn trên đa số ảnh.)*

---

## 5.1. Phân tích nhánh CNN: M1 vs M2, kích thước polyp và ca lỗi điển hình

### So sánh M1 (U-Net scratch) và M2 (U-Net-R34 pretrained)
1. **Tác động của tiền huấn luyện và tốc độ hội tụ.** Chuyển từ U-Net khởi tạo ngẫu nhiên (E1: Test Dice **0,862 ± 0,021**, Test IoU **0,784**) sang U-Net-ResNet34 tiền huấn luyện ImageNet (E2: Test Dice **0,898 ± 0,015**, Test IoU **0,838**) cải thiện trung bình **+0,035 Dice** và **+0,053 IoU**, đồng thời giảm phương sai giữa các seed (`val Dice` std chỉ **0,0022** ở E2 so với **0,0155** ở E1). Trên đường cong học tập (`results/figures/a_track/e1_e2_curves.png`), E2 hội tụ rất nhanh — vượt mốc 0,88 `val Dice` ngay quanh epoch 15–20 và dừng sớm trung bình ở epoch **47,7** (6,7 phút/run GPU), trong khi E1 tăng chậm và dao động hơn, cần trung bình **73,0** epoch (29,6 phút/run GPU).
2. **Thiên kiến quy nạp của CNN trên tập dữ liệu nhỏ.** Khi đặt trong Bảng 2×2 (Bảng 2), ưu thế lớn nhất của CNN bộc lộ ở chế độ **train từ đầu**: trên chỉ 800 ảnh huấn luyện, M1 (0,862) vượt M4 SegFormer-B2 scratch (0,795) tới **+0,068 Dice**. Ngược lại, khi nạp trọng số ImageNet, mức tăng của Transformer (+0,098 Dice) gần gấp ba lần CNN (+0,035 Dice), đưa hai họ kiến trúc về sát nhau (E2: 0,898 vs E3: 0,892). Kiểm định Wilcoxon theo cặp trên Dice từng ảnh (100 ảnh test, Dice trung bình qua 3 seed, hiệu chỉnh Holm cho 10 so sánh; `results/stats_paired.md`) xác nhận bức tranh này: hiệu ứng pretrain là có ý nghĩa ở cả CNN (+0,035, CI 95% [+0,017; +0,054], $p_{\text{Holm}} < 10^{-4}$) lẫn Transformer (+0,098, [+0,069; +0,131], $p_{\text{Holm}} < 10^{-12}$), và CNN scratch vượt Transformer scratch có ý nghĩa (+0,068, [+0,042; +0,098]); trong khi chênh lệch E2 − E3 (+0,006, [−0,005; +0,016], $p_{\text{Holm}} = 0{,}29$) **chưa đủ bằng chứng** để nói kiến trúc nào tốt hơn khi cùng được pretrain. Kết quả này nhất quán với giả thuyết lý thuyết rằng tích chập cục bộ và bất biến tịnh tiến giúp CNN học ổn định hơn nhiều khi thiếu dữ liệu tiền huấn luyện.

### Hiệu quả theo kích thước polyp
Bảng 4 tách Test Dice (3 seed) theo ba nhóm diện tích mặt nạ GT trên 100 ảnh `test` và đặt đối chiếu với E3/E4 để làm rõ điểm mạnh–yếu của từng mô hình.

**Bảng 4.** Test Dice (mean $\pm$ std qua 3 seed) theo nhóm diện tích polyp trên 100 ảnh `test`.

| Mô hình | Nhỏ (< 5%, $n=18$) | Vừa (5–20%, $n=57$) | Lớn (> 20%, $n=25$) |
| --- | :---: | :---: | :---: |
| **E1:** U-Net scratch | 0,858 ± 0,043 | 0,873 ± 0,014 | 0,843 ± 0,037 |
| **E2:** U-Net-R34 pretrained | 0,858 ± 0,028 | **0,904 ± 0,013** | **0,914 ± 0,014** |
| *E4: SegFormer-B2 scratch (tham chiếu B)* | *0,688 ± 0,045* | *0,843 ± 0,014* | *0,762 ± 0,014* |
| *E3: SegFormer-B2 pre (tham chiếu B)* | *0,871 ± 0,021* | *0,898 ± 0,003* | *0,895 ± 0,038* |

Hai phát hiện đáng chú ý từ Bảng 4 (`results/figures/a_track/table_2x2_and_sizes.png`):
- **Pretrain cải thiện mạnh nhất ở polyp vừa và lớn, nhưng không tăng điểm ở polyp nhỏ.** Từ E1 lên E2, Dice nhóm polyp vừa tăng **+0,031** (`0,873` $\rightarrow$ `0,904`) và nhóm polyp lớn tăng mạnh **+0,071** (`0,843` $\rightarrow$ `0,914`). Với polyp chiếm hơn 20% ảnh, encoder ResNet-34 tiền huấn luyện cung cấp ngữ cảnh ngữ nghĩa rộng hơn để giữ trọn khối tổn thương, trong khi U-Net scratch dễ bị đứt mảng. Trái lại, ở nhóm polyp nhỏ (< 5%), cả E1 và E2 đều dừng ở **0,858** (chỉ giảm std từ 0,043 xuống 0,028). Điều này giải thích trực tiếp vì sao thay đổi hàm mất mát sang Tversky ($\beta=0{,}7$) ở E5 giúp nâng Dice polyp nhỏ lên **0,878** — một đóng góp bổ sung mà riêng pretraining không giải quyết hết.
- **Lợi thế của CNN scratch nổi bật nhất ở polyp nhỏ:** E1 (0,858) vượt E4 (0,688) tới **+0,170 Dice**, cho thấy các tầng tích chập độ phân giải cao và skip connection ngay từ tầng 1 giúp bảo toàn chi tiết nhỏ tốt hơn nhiều so với patch embedding $4 \times 4$ chưa tiền huấn luyện.

### Phân tích định tính các ca lỗi điển hình của CNN
Từ bảng top-10 ảnh Dice thấp nhất trung bình qua 3 seed (`results/a_track/worst10_cnn.csv`) và lưới trực quan TP/FP/FN (`results/figures/a_track/e1_e2_qualitative.png`), các lỗi nặng nhất của nhánh CNN tập trung vào ba nhóm chính:

1. **Polyp siêu nhỏ sát mép kèm vùng lóa sáng (FP chiếm ưu thế):** Ca khó nhất của E2 là `cju1dg44i4z3w0801nyz4p6zf` (diện tích chỉ **0,87%**, nằm sát khung đen góc trái): E2 chỉ đạt **0,083 ± 0,077** và E1 đạt **0,350 ± 0,291**. Cả hai gần như bỏ sót vùng GT nhỏ và dự đoán nhầm một vùng niêm mạc sáng lân cận thành polyp (FP lớn hơn nhiều so với GT). Đáng chú ý, đây cũng chính là ca thất bại nặng nhất của SegFormer (E3 seed 0: 0,052; E4: 0,000 trong phân tích của B), cho thấy đây là ca cực khó do dữ liệu hơn là nhược điểm riêng của CNN.
2. **Nhầm nếp gấp niêm mạc / cuống polyp lân cận:** Trên `cju1ewnoh5z030855vpex9uzt` (diện tích 10,18%, E2: 0,335; E1: 0,487) và `cju34uhepd3dd0799hs8782ad` (2,47%, E2: 0,654 ± 0,439; E1: 0,356), bề mặt niêm mạc lồi có kết cấu và màu sắc rất giống polyp khiến cả E1 và E2 tô tràn rộng (FP lớn) sang các nếp gấp xung quanh.
3. **Bỏ sót một thùy ở tổn thương đa thùy / ranh giới phẳng (FN cục bộ):** Trên `cju2uzabhs6er0993x3aaf87p` (10,14%, E1: 0,472; E2: 0,513) và `cju7dxffn2eam0817qxosfwch` (17,45%, E1: 0,781; E2: 0,615), mặt nạ GT gồm hai thùy nối nhau; cả CNN lẫn SegFormer đều khoanh tốt phần thùy lồi rõ nhưng bỏ sót phần thùy phẳng hơn có màu sát niêm mạc nền.

Ngược lại, với các polyp có hình khối rõ và tương phản bề mặt tốt (ví dụ `cju5i5oh2efg...`, `cju7ajnbo1gv...` ở hai hàng cuối `e1_e2_qualitative.png`), cả E1 và E2 đều đạt Dice **0,986–0,992** với đường biên bám rất sát GT.

---

## References (BibTeX chuẩn ACL — để ghép vào `custom.bib`)

```bibtex
@inproceedings{ronneberger2015unet,
  title     = {U-Net: Convolutional Networks for Biomedical Image Segmentation},
  author    = {Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas},
  booktitle = {Medical Image Computing and Computer-Assisted Intervention (MICCAI)},
  pages     = {234--241},
  year      = {2015},
  publisher = {Springer}
}

@inproceedings{he2016resnet,
  title     = {Deep Residual Learning for Image Recognition},
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@inproceedings{long2015fcn,
  title     = {Fully Convolutional Networks for Semantic Segmentation},
  author    = {Long, Jonathan and Shelhamer, Evan and Darrell, Trevor},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {3431--3440},
  year      = {2015}
}

@inproceedings{jha2020kvasirseg,
  title     = {Kvasir-SEG: A Segmented Polyp Dataset},
  author    = {Jha, Debesh and Smedsrud, Pia H. and Riegler, Michael A. and Halvorsen, P{\aa}l and de Lange, Thomas and Johansen, Dag and Johansen, H{\aa}vard D.},
  booktitle = {MultiMedia Modeling (MMM)},
  pages     = {451--462},
  year      = {2020},
  publisher = {Springer}
}

@inproceedings{dosovitskiy2021vit,
  title     = {An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale},
  author    = {Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and Weissenborn, Dirk and Zhai, Xiaohua and Unterthiner, Thomas and Dehghani, Mostafa and Minderer, Matthias and Heigold, Georg and Gelly, Sylvain and Uszkoreit, Jakob and Houlsby, Neil},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021}
}

@inproceedings{xie2021segformer,
  title     = {SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author    = {Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M. and Luo, Ping},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {34},
  pages     = {12077--12090},
  year      = {2021}
}

@inproceedings{kirillov2023sam,
  title     = {Segment Anything},
  author    = {Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {4015--4026},
  year      = {2023}
}

@inproceedings{lin2017focal,
  title     = {Focal Loss for Dense Object Detection},
  author    = {Lin, Tsung-Yi and Goyal, Priya and Girshick, Ross and He, Kaiming and Doll{\'a}r, Piotr},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  pages     = {2980--2988},
  year      = {2017}
}

@inproceedings{salehi2017tversky,
  title     = {Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks},
  author    = {Salehi, Seyed Sadegh Mohseni and Erdogmus, Deniz and Gholipour, Ali},
  booktitle = {Machine Learning in Medical Imaging (MLMI)},
  pages     = {379--387},
  year      = {2017},
  publisher = {Springer}
}

@inproceedings{loshchilov2019adamw,
  title     = {Decoupled Weight Decay Regularization},
  author    = {Loshchilov, Ilya and Hutter, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}

@misc{iakubovskii2019smp,
  title        = {Segmentation Models PyTorch},
  author       = {Iakubovskii, Pavel},
  year         = {2019},
  howpublished = {\url{https://github.com/qubvel/segmentation_models.pytorch}}
}
```
