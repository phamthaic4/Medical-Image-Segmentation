# Milestone (bản nháp ghép) — So sánh CNN và Transformer cho phân đoạn polyp nội soi trên Kvasir-SEG

> **Ghi chú ghép (C, 27/11):** ≤ 4 trang ACL. Mục có nhãn **[A]**, **[B]** là chỗ để A, B dán phần của mình (theo §10.3 của kế hoạch). Phần **[C]** đã viết xong, kể cả kết quả E5/E7 (§6, cập nhật 27/11 sau khi 11 run chạy xong). Bảng số liệu của C tự sinh bằng `python scripts/summarize_c.py` → `results/c_track/tables.md`; khi A có E2 thì chạy lại script để điền dòng mốc BCE+Dice / `basic`. B chép sang template ACL và biên dịch XeLaTeX như proposal.
>
> Nhóm: A · B · C — Lớp: … — Repo: …

---

## 1. Tóm tắt tiến độ **[C]**

Sau tuần 2, nhóm đã có pipeline huấn luyện và đánh giá chung (`train.py`, `losses.py`, `metrics.py`, `evaluate.py`), đủ bốn mô hình (U-Net tự cài, U-Net-ResNet34, SegFormer-B2 pretrained/scratch) và các kết quả sau trên 100 ảnh test Kvasir-SEG (metric tính theo từng ảnh ở 256×256, ngưỡng 0,5):

- **E3 SegFormer-B2 pretrained:** Dice **0,892 ± 0,015** (3 seed). **E4 SegFormer-B2 scratch:** Dice **0,795 ± 0,016** (3 seed). Pretrain tăng khoảng 0,10 Dice cho Transformer.
- **E6 SAM ViT-B zero-shot:** với hộp lấy từ ground truth, Dice **0,916**. Hộp bị nhiễu ±10% còn **0,873 ± 0,014**. Một điểm dương chỉ còn **0,576**.
- **E1, E2 (U-Net):** **E1 U-Net scratch** đạt Dice **0,862 ± 0,021** (3 seed, `lr = 3e-4`); **E2 U-Net-ResNet34 pretrained** đạt Dice **0,898 ± 0,015** (3 seed, `lr = 1e-4`). Pretrain tăng +0,035 Dice cho CNN (nhỏ hơn nhiều so với +0,098 của SegFormer), và khi train từ đầu CNN vượt Transformer +0,068 Dice. Xem §4.1.
- **E5 (loss, U-Net-R34, 3 seed):** Tversky (β = 0,7) cho Test Dice **0,901 ± 0,007**, Recall **0,942** và Dice polyp nhỏ **0,878**, cao nhất trong ba loss. Focal cho Precision cao nhất (0,939) nhưng Recall thấp nhất (0,884). Dice 0,887 ± 0,013.
- **E7 (augmentation, 1 seed):** `none` 0,885, `basic` (E2 seed 0) 0,884, `strong` 0,878 Test Dice. Cả ba chênh nhau nhỏ hơn std giữa seed của E2 (0,015), nên chưa thấy augmentation tạo khác biệt rõ trên test. Xem §6.

## 2. Dữ liệu và thiết lập **[A]**

**Tập dữ liệu Kvasir-SEG.** Nhóm sử dụng bộ Kvasir-SEG gồm 1.000 cặp ảnh–mask nội soi đại trực tràng, không có mask rỗng (`0/1.000`). Độ phân giải gốc biến thiên mạnh: chiều rộng 332–1.920 px (trung vị 621 px), chiều cao 352–1.072 px (trung vị 530 px), phổ biến quanh 622×530–626×547 px. Diện tích polyp dao động từ **0,47% đến 81,18%** diện tích ảnh (trung vị 11,40%, trung bình 15,39%); trong đó 820 ảnh chứa 1 polyp và **180 ảnh (18%)** chứa 2–10 vùng polyp rời nhau. Sự mất cân bằng lớn về kích thước là động lực để nhóm phân tích kết quả theo 3 nhóm diện tích và thử nghiệm hàm loss Tversky.

**Chia tập cố định.** Toàn bộ thí nghiệm dùng chung `data/splits/splits.csv` (chia ngẫu nhiên theo seed 42 tỉ lệ 800/100/100 cho `train`/`val`/`test`, chỉ dùng `test` một lần cuối). Phân bố nhóm kích thước polyp trên ba tập được tổng hợp ở bảng dưới đây (tập `val` có ít mẫu polyp nhỏ hơn `test`, nên mọi so sánh theo kích thước được đánh giá trên 100 ảnh `test`):

| Tập dữ liệu | Nhỏ (< 5%) | Vừa (5–20%) | Lớn (> 20%) | Tổng |
| --- | --- | --- | --- | --- |
| `train` | 172 (21,5%) | 423 (52,9%) | 205 (25,6%) | 800 |
| `val` | 10 (10,0%) | 54 (54,0%) | 36 (36,0%) | 100 |
| `test` | 18 (18,0%) | 57 (57,0%) | 25 (25,0%) | 100 |
| **Toàn bộ** | **200 (20,0%)** | **534 (53,4%)** | **266 (26,6%)** | **1.000** |

**Tiền xử lý và tăng cường dữ liệu.** Mask gốc được nhị phân hóa bằng ngưỡng `> 127` trước khi biến đổi và kiểm tra hậu điều kiện chỉ còn `{0, 1}`. Ảnh được resize về 256×256 bằng nội suy song tuyến (`INTER_LINEAR`), còn mask bắt buộc dùng láng giềng gần (`INTER_NEAREST`) để tránh tạo giá trị xám ở biên polyp; sau đó chuẩn hóa theo mean/std ImageNet. Nhóm cài đặt 3 mức augmentation trong `src/transforms.py` (chỉ áp cho `train`; `val`/`test` giữ cố định): `none` (chỉ resize + chuẩn hóa), `basic` (mặc định cho E1–E5: lật ngang/dọc $p=0{,}5$, biến đổi affine xoay $\pm 30^\circ$, co giãn $0{,}9\text{–}1{,}1$, dịch chuyển $\pm 6\%$ với `INTER_NEAREST` cho mask, và chỉnh sáng/tương phản $\pm 0{,}2$), và `strong` (E7: thêm `GaussianBlur` hoặc `GaussNoise`, $p=0{,}5$). Toàn bộ phép biến đổi đã được kiểm chứng trực quan trên 16 cặp ảnh–mask (`results/figures/aug_check.png`, `notebooks/check_aug.ipynb`).

**Mô hình CNN và hạ tầng suy luận.** Thành viên A cài đặt hai mô hình nhánh CNN trong `src/models/`: (i) **M1 (U-Net scratch, `unet.py`)** tự cài 4 tầng encoder–decoder (`64→128→256→512`, bottleneck 1024 ở 16×16 có `Dropout2d(0.3)`, upsample bằng `ConvTranspose2d`, **31,04M tham số**); (ii) **M2 (U-Net-ResNet34 pretrained, `unet_r34.py`)** dùng encoder ResNet34 pretrained ImageNet (`segmentation-models-pytorch`, **24,44M tham số**). Song song đó, A đã hoàn thiện module suy luận dùng chung `src/infer.py` và backend FastAPI (`server/app.py`, `server/registry.py`, endpoint `/health`, `/models`, `/predict` kèm unit test) để chạy thử local trước khi nạp checkpoint thật.

## 3. Phương pháp **[B]**

*(B: M1–M4; giao thức huấn luyện §4.2: AdamW, cosine warmup 3 epoch, AMP, dừng sớm theo val Dice, chọn LR trên val; metric §6.5. Có thể dùng lại `report/long/sections_2_3_2_4_3.md`.)*

## 4. Kết quả baseline

### 4.1. U-Net scratch và U-Net-R34 (E1, E2) **[A]**

**Dò learning rate (40 epoch, seed 0, chọn theo val Dice).**
- **E1 (U-Net scratch, `results/lr_search_unet.csv`):** `1e-3` → 0,8407; **`3e-4` → 0,8433**; `1e-4` → 0,8377 ⇒ chốt `lr = 3e-4`.
- **E2 (U-Net-R34 pretrained, `results/lr_search_unet_r34.csv`):** `3e-4` → 0,8959; **`1e-4` → 0,8975**; `3e-5` → 0,8607 ⇒ chốt `lr = 1e-4` (đồng nhất với E5 và E7).

**Kết quả 3 seed trên 100 ảnh test (mean ± std qua seed, `results/a_track/tables.md`):**

| Mô hình | Pretrain | LR | Test Dice | Test IoU | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| U-Net scratch (E1) | Không | 3e-4 | 0,862 ± 0,021 | 0,784 ± 0,027 | 0,879 ± 0,015 | 0,891 ± 0,025 |
| U-Net-R34 (E2) | ImageNet | 1e-4 | **0,898 ± 0,015** | **0,838 ± 0,020** | **0,893 ± 0,015** | **0,932 ± 0,017** |

**Theo nhóm kích thước polyp (test, 3 seed):** E1 đạt **0,858 ± 0,043** (nhỏ) / **0,873 ± 0,014** (vừa) / **0,843 ± 0,037** (lớn); E2 đạt **0,858 ± 0,028** (nhỏ) / **0,904 ± 0,013** (vừa) / **0,914 ± 0,014** (lớn). Pretrain cải thiện rõ rệt ở polyp vừa (+0,031) và lớn (+0,071), nhưng gần như không đổi ở nhóm polyp nhỏ (< 5% diện tích) — củng cố động lực thử nghiệm hàm loss Tversky ở E5. Kết hợp với §4.2, **Bảng 2×2** cho thấy: (i) khi train từ đầu trên tập nhỏ (800 ảnh), U-Net vượt SegFormer +0,068 Dice nhờ thiên kiến quy nạp cục bộ; (ii) pretrain ImageNet giúp Transformer nhảy vọt +0,098 Dice so với +0,035 của CNN; (iii) khi cùng pretrain, U-Net-R34 (0,898) và SegFormer-B2 (0,892) gần như ngang nhau, nhưng U-Net-R34 nhẹ hơn (24,44M so với 27,35M tham số). Thời gian suy luận (~2,4 ms/ảnh của E2) đo trên GPU Kaggle, còn số của SegFormer đo trên CPU, nên không dùng để so tốc độ giữa hai kiến trúc.

### 4.2. SegFormer-B2 (E3, E4) **[B]**

| Mô hình | Pretrain | LR | Test Dice | Test IoU | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| SegFormer-B2 (E3) | ImageNet | 3e-4 | 0,892 ± 0,015 | 0,828 ± 0,021 | 0,900 ± 0,004 | 0,917 ± 0,030 |
| SegFormer-B2 (E4) | Không | 1e-4 | 0,795 ± 0,016 | 0,702 ± 0,020 | 0,819 ± 0,013 | 0,835 ± 0,011 |

*(Số lấy từ `results/results.csv`; B kiểm tra lại và viết phân tích lỗi sơ bộ, xem `report/long/error_analysis.md`.)*

## 5. E6 — SAM zero-shot **[C]**

**Thiết lập.** SAM ViT-B (`facebook/sam-vit-base`), không fine-tune, `multimask_output=False`. Prompt lấy từ mask thật: (i) hộp bao từng thành phần liên thông; (ii) hộp đó bị dịch tâm và co giãn ngẫu nhiên ±10% kích thước (3 seed nhiễu); (iii) một điểm dương ở vị trí sâu nhất trong polyp (cực đại distance transform, luôn nằm trong polyp kể cả polyp hình chữ C). Polyp có nhiều vùng thì mỗi vùng một prompt, mask cuối là hợp các mask. SAM chạy trên ảnh gốc; mask dự đoán và mask thật cùng được đưa về 256×256 bằng nearest rồi tính metric như các mô hình khác. Ảnh chỉ được mã hoá một lần, mọi loại prompt dùng chung embedding.

**Lưu ý quan trọng:** prompt lấy từ ground truth nên SAM đã được "chỉ chỗ" polyp. Đây là **cận trên lạc quan**, không so ngang hàng với U-Net/SegFormer (hai mô hình này phải tự tìm polyp).

**Bảng 1.** SAM ViT-B zero-shot trên 100 ảnh test (std của hộp nhiễu là std giữa 3 seed nhiễu).

| Prompt | Dice | IoU | Precision | Recall | Dice nhỏ / vừa / lớn |
| --- | --- | --- | --- | --- | --- |
| Hộp GT | **0,916** | 0,856 | 0,967 | 0,876 | 0,936 / 0,923 / 0,884 |
| Hộp GT nhiễu ±10% | 0,873 ± 0,014 | 0,802 ± 0,011 | 0,949 ± 0,014 | 0,825 ± 0,012 | 0,934 / 0,897 / 0,775 |
| Điểm trong polyp | 0,576 | 0,496 | 0,883 | 0,602 | 0,491 / 0,593 / 0,596 |
| *SegFormer-B2 pre (E3), không prompt* | 0,892 ± 0,015 | 0,828 ± 0,021 | 0,900 | 0,917 | — |

Nhóm kích thước: nhỏ < 5% diện tích ảnh (18 ảnh), vừa 5–20% (57), lớn > 20% (25). Tốc độ: khoảng 300 ms/ảnh trên RTX 4060 Laptop, gần như toàn bộ là image encoder ViT-B (94M tham số).

**Nhận xét sơ bộ.**

1. **Chất lượng prompt quyết định kết quả.** Từ hộp GT sang hộp nhiễu, Dice giảm 0,04. Từ hộp sang điểm, Dice giảm 0,34. Có hộp GT, SAM nhỉnh hơn SegFormer pretrained (E3) trung bình 0,023 Dice, nhưng chỉ thắng trên 52/100 ảnh. Với hộp nhiễu, SAM thua E3 (thắng 37/100 ảnh). Nghĩa là một mô hình được huấn luyện có giám sát trên Kvasir đã gần bằng SAM được cho sẵn hộp đúng.
2. **Prompt điểm cho kết quả hai cực:** 38 ảnh có Dice > 0,85 nhưng 26 ảnh có Dice < 0,1. Một điểm không cho biết đối tượng to đến đâu. Với `multimask_output=False`, SAM thường chỉ chọn một phần nhỏ quanh điểm, ví dụ một thuỳ của polyp hay một vùng phản quang. Precision vẫn cao (0,88) nhưng Recall thấp (0,60).
3. **Polyp lớn khó nhất với prompt hộp** (0,884 so với 0,936 ở nhóm nhỏ). Ca tệ nhất (`cju2oi8sq0…`, polyp chiếm 76% ảnh, Dice 0,03): hộp GT trùng gần hết khung hình nên không còn mang thông tin vị trí. SAM chọn một nếp niêm mạc nhỏ. Khi bật multimask, mask có điểm tự tin cao nhất còn tệ hơn (Dice 0,001), nên lỗi này do prompt mơ hồ chứ không phải do cách chọn mask.
4. **Hộp nhiễu đôi khi làm SAM "lật" đối tượng.** Khi hộp bị co lại và cạnh hộp cắt ngang polyp, SAM có lúc tô phần nền hoặc gần như không tô gì (Dice ≈ 0 ở 2–3 ảnh mỗi seed). Std giữa ảnh vì thế tăng từ 0,11 lên 0,16–0,21.
5. **Khác miền dữ liệu:** biên polyp mờ và phản quang trắng (ví dụ `cju5xjn5mm…`) làm SAM tách polyp thành nhiều phần. SAM học trên ảnh tự nhiên, nơi biên thường rõ hơn ảnh nội soi.

Hình định tính: `results/sam/figures/E6_sam_overlays.png`, gồm 6 ca tệ nhất và 2 ca tốt nhất (TP xanh lá, FP đỏ, FN vàng, prompt xanh dương).

## 6. E5, E7 — Ablation hàm loss và augmentation trên U-Net-R34 **[C]**

**Thiết lập.** Giữ nguyên mọi thứ của E2 (U-Net-ResNet34 pretrained, LR 1e-4, AdamW, tối đa 100 epoch, dừng sớm theo val Dice với patience 15, augmentation `basic`), chỉ đổi **đúng một yếu tố**. E5 đổi hàm loss: Dice, Focal (γ = 2, α = 0,25), Tversky (α = 0,3 phạt FP, β = 0,7 phạt FN), mỗi loss 3 seed. E7 đổi mức augmentation: `none` và `strong`, loss BCE+Dice, 1 seed. Metric trên 100 ảnh test; Dice polyp nhỏ tính trên 18 ảnh có polyp < 5% diện tích (từ CSV từng ảnh của `evaluate.py`).

**Bảng 2.** E5 — so sánh hàm loss (mean ± std qua 3 seed).

| Loss | Test Dice | Test IoU | Dice polyp nhỏ | Recall | Precision | Số epoch |
| --- | --- | --- | --- | --- | --- | --- |
| BCE+Dice (mốc E2) | 0,898 ± 0,015 | 0,838 | 0,858 ± 0,028 | 0,932 ± 0,017 | 0,893 ± 0,015 | 48 ± 15 |
| Dice | 0,887 ± 0,013 | 0,822 | 0,856 ± 0,027 | 0,915 ± 0,023 | 0,892 ± 0,008 | 42 ± 16 |
| Focal | 0,896 ± 0,007 | 0,832 | 0,849 ± 0,013 | 0,884 ± 0,005 | **0,939 ± 0,012** | 72 ± 25 |
| Tversky | **0,901 ± 0,007** | **0,840** | **0,878 ± 0,035** | **0,942 ± 0,011** | 0,889 ± 0,006 | 85 ± 17 |

**Bảng 3.** E7 — ablation augmentation (BCE+Dice, seed 0).

| Augmentation | Val Dice | Test Dice | Test IoU | Precision | Recall | Số ảnh Dice < 0,5 |
| --- | --- | --- | --- | --- | --- | --- |
| `none` | 0,875 | 0,885 | 0,825 | 0,913 | 0,893 | 6 |
| `basic` (E2, seed 0) | 0,897 | 0,884 | 0,819 | 0,892 | 0,912 | 4 |
| `strong` | 0,889 | 0,878 | 0,808 | 0,871 | 0,921 | 4 |

**Nhận xét.**

1. **Tversky làm đúng điều nó được thiết kế để làm.** Với β = 0,7, mô hình bị phạt bỏ sót nặng hơn tô nhầm nên Recall tăng rõ: 0,942 so với 0,915 (Dice) và 0,884 (Focal), chênh lệch lớn hơn nhiều so với std giữa seed. Đổi lại Precision giảm nhẹ (0,889). Dice polyp nhỏ cũng cao nhất (0,878), nhưng std lớn (0,035) vì nhóm này chỉ có 18 ảnh, nên cần thận trọng khi kết luận.
2. **Focal là trường hợp ngược lại.** α = 0,25 giảm trọng số của lớp polyp, nên mô hình "thận trọng": Precision cao nhất (0,939) nhưng Recall thấp nhất. Với bài toán nội soi, bỏ sót polyp nguy hiểm hơn báo nhầm, nên lựa chọn này kém phù hợp.
3. **Về Dice tổng, ba loss gần như ngang nhau** (0,887–0,901, chênh tối đa khoảng 1–2 std). Khác biệt thật nằm ở cân bằng Precision/Recall, không phải ở Dice tổng.
4. **Dice loss thuần kém ổn định nhất:** std Test Dice lớn nhất (0,013); seed 2 đạt val Dice tốt nhất ngay ở epoch 10 rồi dừng sớm ở epoch 25, Test Dice chỉ 0,875. Tversky ngược lại học chậm và lâu hơn (85 epoch trung bình, 1 seed chạy hết 100 epoch), tức tốn gấp đôi thời gian GPU so với Dice.
5. **E7: chưa kết luận được.** `strong` có val Dice cao hơn `none` (0,889 so với 0,875) nhưng Test Dice thấp hơn (0,878 so với 0,885); cả hai chênh lệch đều nhỏ hơn mức dao động giữa seed quan sát ở E5 (≈ 0,01), và chỉ có 1 seed. `strong` dịch cân bằng sang Recall (0,921) và giảm số ảnh hỏng nặng (4 so với 6), nhưng biên kém chính xác hơn (IoU 0,808). `strong` dừng sớm ở epoch 30 (tốt nhất ở epoch 15): augmentation mạnh làm val Dice dao động, nên patience 15 có thể cắt ngắn quá trình học. Với mốc `basic` của E2 (seed 0: val 0,897, test 0,884, 4 ảnh Dice < 0,5), ba mức augmentation cho Test Dice trong khoảng 0,878–0,885, nhỏ hơn std giữa seed của E2 (0,015). `basic` có val Dice cao nhất, nhưng với 1 seed chưa đủ để khẳng định mức nào tốt hơn trên test.
6. **So với mốc BCE+Dice (E2) và các mô hình khác:** Tversky gần như ngang E2 về Dice tổng (0,901 so với 0,898), nhưng nhỉnh hơn về Recall (0,942 so với 0,932) và Dice polyp nhỏ (0,878 so với 0,858; nhóm chỉ 18 ảnh nên cần thận trọng). U-Net-R34 + Tversky cũng nhỉnh hơn SegFormer-B2 pretrained E3 (0,892 ± 0,015, lưu ý E3 chạy 40 epoch) và chỉ kém SAM được cho hộp GT (0,916) 0,015 Dice, trong khi không cần prompt.

## 7. Tiến độ so với kế hoạch **[C]**

| Hạng mục | Người | Hạn | Trạng thái (02/12) |
| --- | --- | --- | --- |
| `train.py`, `losses.py`, W&B | C | 20/11 | ✅ Xong, 6/6 + 10/10 test; W&B project `btl-medseg` đã log |
| `dataset.py`, `transforms.py`, `splits.csv` | A | 20/11 | ✅ Xong |
| U-Net, U-Net-R34, `build_model` | A | 22/11 | ✅ Xong (có test) |
| `metrics.py`, `evaluate.py`, `visualize.py` | B | 24/11 | ✅ Xong (có test) |
| E1, E2 (dò LR + 3 seed) | A | 27/11 | ✅ Xong đủ dò LR + 3 seed trên Kaggle GPU (`results/a_track/tables.md`, `results/results.csv`) |
| E3 SegFormer pretrained (3 seed) | B | 30/11 | ✅ Xong |
| E4 SegFormer scratch (3 seed) | B | 01/12 | ✅ Xong sớm |
| E6 SAM: hộp, hộp nhiễu, điểm | C | 29/11 | ✅ Xong cả 3 biến thể (hộp nhiễu chạy 3 seed) |
| E5 loss (Dice, Focal, Tversky × 3 seed) | C | 01/12 | ✅ Xong đủ cả 4 loss (đã ghép mốc E2) |
| E7 aug (`none`, `strong`) | C | 01/12 | ✅ Xong đủ 3 mức (`none`, `basic` từ E2, `strong`) |
| API FastAPI + frontend lõi | A, B | 30/11 | ✅ A đã xong `src/infer.py` + FastAPI local nạp checkpoint thật `unet_best.pth`, `unet_r34_best.pth`; **[B cập nhật frontend]** |

Toàn bộ 36 unit test của repo (`tests/` và `tracks/long/tests/`) đều qua sau khi gộp code của ba người vào `dev` (chạy lại ngày 02/12).

## 8. Khó khăn **[C]**

- **Phụ thuộc LR của E2.** E5 và E7 phải dùng LR tốt nhất của U-Net-R34. Đến 27/11 chưa có số này. Để không chặn tiến độ, C dò LR theo đúng giao thức §4.3 (`{3e-4, 1e-4, 3e-5}`, 40 epoch, seed 0, chọn theo val Dice, không nhìn test) bằng `scripts/run_c_queue.py`. Kết quả val Dice: 3e-4 → 0,896; **1e-4 → 0,898**; 3e-5 → 0,861, nên chọn 1e-4 (khớp với giá trị mặc định trong `base.yaml`). A dùng đúng LR 1e-4 này cho E2, nên E5/E7 không phải chạy lại.
- **Tài nguyên GPU.** Trên RTX 4060 Laptop 8 GB, U-Net-R34 mất khoảng 16–18 s/epoch, nên một run tối đa khoảng 30 phút. 11 run E5/E7 thực tế tốn 3,4 giờ GPU, cộng khoảng 35 phút dò LR. Script hàng đợi chạy tiếp được khi bị ngắt (`--resume` từ `last.pth`) và bỏ qua run đã xong.
- **SAM nhạy với prompt.** Kết quả SAM đổi mạnh theo loại prompt (0,58–0,92). Vì vậy nhóm phải báo cáo đủ 3 biến thể và ghi rõ đây là cận trên. Chỉ báo cáo hộp GT sẽ làm SAM trông tốt hơn thực tế.
- **Tích hợp code giữa các nhánh.** Mỗi người làm trên nhánh riêng nên phải gộp `dev` vào nhánh của C để có `build_model` và `metrics.py` thật. Trên Windows, phải đặt `PYTHONIOENCODING=utf-8` để in được tiếng Việt và `PYTHONPATH=.` khi chạy test.
- **Tài nguyên huấn luyện phần CNN (A).** Máy cá nhân của A chỉ có CPU (không có GPU NVIDIA), nên không thể huấn luyện trực tiếp 6 run chính + 3 run dò LR của E1/E2 tại local. A phải chuyển toàn bộ hàng đợi sang Kaggle GPU (`scripts/run_a_queue.py`, `notebooks/run_e1_e2_kaggle.ipynb`) có cơ chế `--resume` phòng ngắt phiên và tận dụng kết quả dò LR `1e-4` của C cho E2 để rút ngắn thời gian GPU.
- **Đồng nhất tiền xử lý giữa train/eval và suy luận demo (A).** Khi xây dựng `src/infer.py` và backend FastAPI (`server/`), cần đảm bảo bước resize, chuẩn hóa ImageNet và ngưỡng xác suất $\tau$ khớp với `src/dataset.py` và `src/evaluate.py`, đồng thời tách cơ chế fallback không trọng số để nhóm test được API local trước khi có checkpoint cuối.
- **[B bổ sung khó khăn của mình.]**

## 9. Kế hoạch còn lại (01–07/12) **[C]**

| Ngày | Việc chính |
| --- | --- |
| 30/11 | Họp M2: chốt bảng v1 (E1–E4, E6) và quyết định có chạy ISIC không. Nộp Milestone |
| 01/12 | Ghép mốc E2 của A vào bảng **E5** và **E7** (`basic`). Nếu còn GPU: chạy thêm seed 1, 2 cho E7 để kết luận chắc hơn. A, B chạy ISIC nếu được duyệt. Làm trang Benchmark tĩnh trên web |
| 02/12 | Chạy API FastAPI local với checkpoint thật (M1, M2, M3). Frontend: chế độ so sánh 2–3 mô hình và thư viện ảnh mẫu. Xuất toàn bộ hình |
| 03/12 | **Code freeze**: khoá bảng số và hình. Viết README |
| 04–05/12 | Viết báo cáo cuối theo phân công §10.4. Deploy Vercel, quay video demo dự phòng, làm slide |
| 06–07/12 | Đọc chéo, tập thuyết trình bấm giờ, mock vấn đáp. Nộp |

Câu hỏi phân tích cho phần còn lại: (a) Tversky có còn hơn BCE+Dice (E2) về Recall và Dice polyp nhỏ không — so với Dice/Focal thì đã có (§6); (b) `strong` có hơn `basic` không, khi có đủ seed; (c) SAM có hộp GT so với mô hình có giám sát tốt nhất (hiện là U-Net-R34 + Tversky), xét theo nhóm kích thước polyp.
