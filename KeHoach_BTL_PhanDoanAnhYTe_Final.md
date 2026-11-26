# KẾ HOẠCH BÀI TẬP LỚN HỌC SÂU — ĐỀ TÀI 2: PHÂN ĐOẠN ẢNH Y TẾ (BẢN CÂN BẰNG)

> **Viết và phân tích B — 23/11/2026:** Đã có [nháp Related Work §2, SegFormer §3.2, Metric §4.3](report/long/sections_2_3_2_4_3.md) theo cấu hình/kết quả thật, [phân tích 60 dòng worst-10 / 25 ảnh duy nhất](report/long/error_analysis.md) và [8 Grad-CAM trên 4 ca tốt/xấu](report/long/gradcam.md), chạy Colab từ checkpoint, không train lại. Phân biệt nhiều thùy với nhiều thành phần mask; ghi rõ giới hạn GT-ROI và khác ngân sách train E3/E4. Chưa ghép ACL, chưa có phân tích/bảng 2×2 toàn nhóm hoặc slide.

> **Cập nhật thực thi của B — 22/11/2026:** E3 đã thử LR `{0.0001, 0.0003, 0.0005, 0.001}` (tạm bỏ `0.00003`), chọn `0.0003`; hoàn tất seed 0/1/2 cho cả lịch 100 và 40 epoch, hiện chọn lịch 40 theo validation, patience 15. Dùng trainer riêng `tracks/long/train.py`; BCE+Dice và các chuẩn dữ liệu/metric giữ theo kế hoạch. Chưa đánh giá test hoặc xuất CSV kết quả chung; chưa W&B. Xem [tổng quan điều chỉnh và tiến độ B](README.md#7-phần-việc-riêng-theo-thành-viên) và [bằng chứng E3](tracks/long/PLAN_PROPOSAL.md). Các mục bên dưới giữ giao thức gốc để đối chiếu; điều chỉnh riêng E3 chưa áp dụng cho CNN/E4 và cần thống nhất với nhóm trước so sánh cuối.

> **Cập nhật E4 của B — 23/11/2026:** Đã hoàn tất tìm 3 LR và train scratch seed 0/1/2 trên **Google Colab (Tesla T4)**; chọn LR `0.0001`, ngân sách run chính 100 epoch, patience 15. Validation Dice **0.784359 ± 0.008648** (std mẫu qua 3 seed); đã evaluate và visualize validation, chưa đánh giá test. **Phần E4 này phải chạy Colab trong môi trường hiện tại vì Windows Application Control chặn DLL khi import SegFormer qua sklearn (`_cython_blas`, trước đó có torchaudio).** Đây là lỗi môi trường máy hiện tại, không phải yêu cầu chung của mô hình. Chi tiết giao thức, môi trường và kết quả ở [nhật ký E4](tracks/long/README.md#e4-hoàn-tất-trên-colab--23112026).

> **Hoàn tất test E3/E4 của B — 23/11/2026:** Đủ seed 0/1/2 × 100 ảnh test cố định, ngưỡng 0.5, ảnh 256×256. Lượt GPU đã hoàn tất; runtime kết thúc trước tải ZIP nên tái tạo artifact bằng cùng checkpoint trên CPU FP32, không train/tune lại. Artifact CPU đã xác minh: E3 Dice **0.892351 ± 0.015054**, E4 **0.794714 ± 0.015704**. Số GPU gốc lưu riêng, chênh mean nhỏ; độ trễ CSV hiện là CPU. Đã có `results/results.csv` sáu run B và bảng tổng hợp riêng E3/E4; chưa phải bảng 2×2 toàn nhóm. Xem [kết quả và provenance](results/long/test_20261123/README.md), [việc B còn lại sau đối chiếu toàn bộ kế hoạch](tracks/long/README.md#đối-chiếu-toàn-bộ-kế-hoạch-việc-b-còn-lại--23112026).

**Nhóm 3 người: A · B · C** · Thời gian: **18/11/2026 → 07/12/2026** (08/12 chỉ để dự phòng)
**Mục tiêu:** tối đa điểm số. Làm chắc **mức khá** (yêu cầu tối thiểu) trước, rồi **mức giỏi** (phần mở rộng), kèm **demo web Next.js + FastAPI**.

> **Cách dùng file này:** đọc §1–§3 trong buổi kick-off để mỗi người nắm rõ scope của mình và của bạn cùng nhóm; §4–§6 khi bắt đầu train; §7–§8 khi code và làm web; §9 khi chạy theo lịch; §10–§11 khi viết báo cáo và ôn vấn đáp. Tick `[x]` vào checklist mỗi khi xong việc.

---

## 0. Mục lục

1. Đối chiếu đề bài và chốt scope
2. Bản đồ điểm số (rubric → việc phải làm)
3. Phân vai A · B · C (đã cân bằng lại tải và làm rõ scope từng người)
4. Giao thức thí nghiệm (cố định, không ai tự đổi)
5. Danh sách thí nghiệm
6. Đặc tả kỹ thuật (mô hình, loss, metric, SAM)
7. Cấu trúc repo và interface code
8. Demo web (Next.js + FastAPI)
9. Lịch chi tiết theo ngày
10. Giấy tờ: proposal, milestone, báo cáo ACL, slide
11. Vấn đáp (30% điểm)
12. Quy ước làm việc
13. Rủi ro và thứ tự cắt giảm
14. Checklist nộp bài
15. Điểm cần xác nhận

---

## 1. Đối chiếu đề bài và chốt scope

### 1.1. Đề tài 2 nói gì

- **Mô tả:** phân đoạn vùng tổn thương ở mức điểm ảnh, **so sánh encoder–decoder CNN với kiến trúc dựa trên Transformer**.
- **Dữ liệu:** VinDr-CXR, ISIC, hoặc Kvasir-SEG.
- **Yêu cầu tối thiểu (đủ mức khá):** cài U-Net từ đầu; so sánh với U-Net dùng pretrained encoder; đánh giá bằng Dice và IoU.
- **Mở rộng (cần cho mức giỏi):** thử SegFormer hoặc TransUNet; so sánh hàm loss (Dice, Focal, Tversky); đánh giá zero-shot với SAM.
- **Phân công gợi ý của đề:** (1) U-Net baseline; (2) mô hình Transformer; (3) thí nghiệm loss và trực quan hóa.

### 1.2. Quyết định của nhóm

| Hạng mục | Quyết định |
| --- | --- |
| Dữ liệu chính | **Kvasir-SEG** (1000 ảnh polyp nội soi kèm mask). Tránh VinDr-CXR vì cần xin quyền truy cập |
| Dữ liệu mở rộng | **ISIC 2018 Task 1** (tùy chọn, chỉ chạy 3 cấu hình then chốt để kiểm chứng kết luận khi kịp tiến độ) |
| Tầng 1 (khá) | U-Net tự cài (M1) + U-Net-ResNet34 pretrained (M2), Dice và IoU, 3 seed |
| Tầng 2 (giỏi) | SegFormer-B2 (pretrained và scratch), so sánh loss + augmentation, SAM zero-shot, phân tích sâu |
| Chọn SegFormer, bỏ TransUNet | SegFormer có sẵn pretrained và dễ dùng; TransUNet cần cài đặt nhiều hơn mà đề chỉ yêu cầu "SegFormer **hoặc** TransUNet" |
| Câu hỏi nghiên cứu cốt lõi | **CNN và Transformer khác nhau thế nào, khi có pretrain và khi không có pretrain?** (bảng 2×2 ở §5) |
| Demo | Next.js (Vercel) gọi API FastAPI (Hugging Face Spaces) |

### 1.3. Vì sao so sánh chính phải dùng pretrained

Đề không nói rõ train từ đầu hay pretrained cho phần Transformer. Transformer train từ đầu trên 800 ảnh gần như chắc chắn kém vì thiếu inductive bias, nên kết quả đó chỉ cho thấy "Transformer cần nhiều dữ liệu". Vì vậy:

- So sánh công bằng **CNN pretrained với Transformer pretrained**: U-Net-ResNet34 (ImageNet) và SegFormer-B2 (MiT ImageNet). Số tham số gần nhau (khoảng 24M và 27M, in số thật từ code).
- Thêm bản **scratch** của cả hai để thành **bảng 2×2** `{U-Net, SegFormer} × {từ đầu, pretrained}`. Từ bảng này trả lời được pretrain giúp mỗi loại bao nhiêu, và khi không pretrain thì loại nào chịu dữ liệu ít tốt hơn.
- Chỉ **U-Net bắt buộc tự cài**. SegFormer, `segmentation-models-pytorch`, SAM là thư viện hoặc mô hình có sẵn: phải trích dẫn và ghi rõ trong mục Method.

---

## 2. Bản đồ điểm số

| Thành phần | Tỉ trọng | Đề chấm gì | Nhóm làm gì |
| --- | --- | --- | --- |
| Kỹ thuật và thí nghiệm | 25% (nhóm) | Cài đặt đúng, phần tự cài đạt yêu cầu, thí nghiệm có kiểm soát. **Không chấm theo độ chính xác cao hay thấp** | Giao thức §4 cố định; 3 seed; chọn mô hình theo val; test chỉ một lần |
| Phân tích và báo cáo | 25% (nhóm) | Ablation, phân tích lỗi, giải thích kết quả, đúng format ACL, trích dẫn đúng | Bảng 2×2, loss, SAM, Dice theo kích thước polyp, attention map; ACL ≤8 trang |
| Quá trình | 10% (nhóm) | Proposal và milestone đúng hạn; lịch sử commit và log huấn luyện đều đặn trong suốt thời gian làm | Mời giảng viên vào repo ngay; W&B chia sẻ; commit mỗi ngày |
| Thuyết trình và demo | 10% (nhóm) | Trình bày rõ, demo chạy được | Web §8 + video dự phòng |
| **Vấn đáp** | **30% (cá nhân)** | 5–7 phút/người; hỏi phần mình, ít nhất một câu phần bạn khác; có thể chọn ngẫu nhiên đoạn code. **Dưới 4/10 thì tổng điểm không vượt 5/10** | Mọi người chạy lại và giải thích được toàn bộ pipeline (§11) |

Ghi nhớ: kết quả không vượt baseline vẫn được điểm tốt nếu thí nghiệm đúng và phân tích được nguyên nhân. Đừng "tune cho đẹp" bằng cách dùng test.

---

## 3. Phân vai A · B · C (đã cân bằng tải)

### 3.1. Nguyên tắc cân bằng

1. **Mỗi người đều có phần Train, Data/Eval, Web, Báo cáo và Slide** với khối lượng tương đương nhau (khoảng 11–12 run chính, ~2.4 trang viết, 4 slide).
2. **Ai chạy thí nghiệm nào thì viết Method và Analysis cho đúng thí nghiệm đó** (thay vì dồn toàn bộ 2.5 trang Analysis cho B như trước). Điều này giúp lúc vấn đáp ai cũng nắm chắc câu hỏi *"Vì sao mô hình của em sai ở ca này?"*.
3. **Chia đều các module chặn đường găng (critical path)** ở tuần 1 (`dataset.py`, `metrics.py`, `train.py`) và gắn kèm dữ liệu/mô hình giả để không ai phải ngồi chờ nhau.

### 3.2. Bảng tổng hợp phân vai

| Hạng mục | **Thành viên A (Track CNN & Backend)** | **Thành viên B (Track Transformer & Eval)** | **Thành viên C (Track Loss, SAM & Training Loop)** |
| --- | --- | --- | --- |
| **Run huấn luyện** | **12 run chính** (+2 ISIC nếu làm):<br>• E1: U-Net scratch (3 LR + 3 seed)<br>• E2: U-Net-R34 pretrained (3 LR + 3 seed)<br>• ISIC: chạy M1, M2 (1 seed) | **12 run chính** (+1 ISIC nếu làm):<br>• E3: SegFormer-B2 pretrained (3 LR + 3 seed)<br>• E4: SegFormer-B2 scratch (3 LR + 3 seed)<br>• ISIC: chạy M3 (1 seed) | **11 run chính + SAM**:<br>• E5: 3 hàm loss đơn/mới (`Dice`, `Focal`, `Tversky`) × 3 seed (9 run, so với mốc `BCE+Dice` của E2)<br>• E7: Ablation augmentation `none` & `strong` (2 run)<br>• E6: SAM zero-shot (suy luận 100 ảnh test) |
| **Code Data / Eval / Core** | • EDA (`eda.ipynb`), chia `splits.csv`<br>• `dataset.py` (Kvasir), `transforms.py`<br>• `models/unet.py` (tự cài), `unet_r34.py`<br>• `infer.py` (dùng chung cho web & eval) | • `metrics.py` + unit test<br>• `evaluate.py` (xuất CSV từng ảnh)<br>• `models/segformer.py` (wrapper)<br>• `scripts/visualize.py` (overlay, lưới ảnh, curve)<br>• `ISICDataset` (nếu mở ISIC) | • `train.py` (AMP, AdamW, cosine, early stop, W&B)<br>• `losses.py` (BCE, Dice, BCE+Dice, Focal+Dice, Tversky)<br>• `sam_eval.py` (box GT, box nhiễu, điểm) |
| **Demo Web** | **Backend:** FastAPI (`server/`), nạp checkpoint từ HF Hub, Dockerfile, deploy lên Hugging Face Spaces | **Frontend lõi (`web/`):** khung Next.js, upload ảnh, chọn mô hình, thanh trượt τ, vẽ overlay mask & heatmap | **Frontend phụ & Vận hành:** chế độ so sánh cạnh nhau 2–3 mô hình, thư viện ảnh mẫu, trang Benchmark tĩnh, deploy Vercel, quay video demo dự phòng |
| **Viết Báo cáo ACL** *(~2.4 trang/người)* | **~2.4 trang + ghép tổng:**<br>• §3.1 Method: U-Net & U-Net-R34 (0.5 tr)<br>• §4 Experiments: Dataset, Setup, Bảng chính (1.2 tr)<br>• §5.1 Analysis: kết quả CNN, lỗi theo kích thước polyp (0.7 tr)<br>• References + ghép file LaTeX cuối | **~2.4 trang + dựng khung LaTeX:**<br>• §2 Related Work (0.5 tr)<br>• §3.2 Method: SegFormer (0.4 tr)<br>• §4.3 Metric (0.3 tr)<br>• §5.2 Analysis: Bảng 2×2 CNN vs Transformer, attention map, lưới định tính (1.2 tr)<br>• Ghép mục §5 Analysis | **~2.4 trang:**<br>• Abstract + §1 Introduction (0.9 tr)<br>• §3.3–3.4 Method: Hàm loss & SAM (0.6 tr)<br>• §5.3 Analysis: Ablation loss, augmentation (E7), SAM zero-shot (0.6 tr)<br>• §6 Conclusion (0.3 tr)<br>• *(Limitations, Đóng góp, AI: cả nhóm viết chung)* |
| **Slide & Thuyết trình** | **4 slide:** Dữ liệu & EDA (2), U-Net tự cài & kết quả baseline E1–E2 (2) | **4 slide:** SegFormer & Bảng 2×2 (2), Phân tích lỗi/attention (1), Demo trực tiếp (1) | **4 slide:** Bài toán & Động lực (2), Ablation Loss/Aug & SAM zero-shot (2)<br>*(2 slide Kết luận & Q&A: cả nhóm)* |
| **Đọc code chéo (PR)** | Duyệt PR của B | Duyệt PR của C | Duyệt PR của A |

### 3.3. Tóm tắt trách nhiệm từng người ("Bản đồ hiểu việc" cho mỗi thành viên)

#### Thành viên A — Phụ trách Dữ liệu Kvasir, Kiến trúc CNN và Backend API
- **Đầu vào nhận từ nhóm:** `train.py` và `losses.py` từ C (20/11); `evaluate.py` từ B (24/11); `ISICDataset` từ B (30/11, nếu mở ISIC).
- **Đầu ra bàn giao cho nhóm:**
  1. `splits.csv`, `dataset.py`, `transforms.py` (trước **20/11 tối**) để B và C chạy code thật.
  2. `unet.py` và `unet_r34.py` (trước **22/11**).
  3. **Learning rate tốt nhất của E2 (U-Net-R34)** (chốt tối **25/11**, muộn nhất sáng **26/11**) để C bắt đầu chạy E5 và E7 đúng hạn.
  4. API FastAPI sống trên Hugging Face Spaces + `infer.py` (trước **02/12**) để B và C nối vào giao diện Next.js.
- **Điểm phải nắm chắc khi vấn đáp:** tại sao mask dùng nội suy nearest; cấu trúc tensor qua từng tầng U-Net (`DoubleConv`, `ConvTranspose2d`, skip connection); sự khác nhau giữa train từ đầu và fine-tune ResNet34.

#### Thành viên B — Phụ trách Đánh giá, Kiến trúc Transformer, Trực quan hóa và Giao diện Web lõi
- **Đầu vào nhận từ nhóm:** `dataset.py` từ A (20/11); `train.py` từ C (20/11); API `/predict` từ A (28/11–02/12); checkpoint và CSV từ A và C để vẽ hình.
- **Đầu ra bàn giao cho nhóm:**
  1. Template ACL tiếng Việt biên dịch được trên XeLaTeX/Overleaf + `metrics.py` có unit test (trước **19/11 tối**).
  2. Wrapper `segformer.py` (trước **20/11**) và `evaluate.py` + `visualize.py` (trước **24/11**) để cả nhóm dùng chung một chuẩn tính điểm và vẽ hình.
  3. Giao diện Next.js lõi (upload, chọn model, vẽ mask overlay, trượt ngưỡng τ) + `ISICDataset` nếu nhóm quyết định mở ISIC (trước **30/11**) để ngày 01/12 A chạy được ISIC ngay và C ghép phần so sánh web.
  4. Kết quả E3, E4 (Bảng 2×2) và `results_final.csv` tổng hợp toàn nhóm (trước **02/12**).
- **Điểm phải nắm chắc khi vấn đáp:** công thức và bẫy của Dice/IoU so với Pixel Accuracy; cơ chế self-attention phân tầng và MLP decoder của SegFormer; vì sao phải upsample logits từ `H/4×W/4` lên `H×W`; giải thích Bảng 2×2 và attention map.

#### Thành viên C — Phụ trách Vòng lặp Huấn luyện, Hàm Loss, SAM Zero-shot và Hoàn thiện Web
- **Đầu vào nhận từ nhóm:** `dataset.py` từ A (20/11); `metrics.py` từ B (19/11); LR tốt nhất của U-Net-R34 từ A (26/11); khung Next.js từ B (30/11).
- **Đầu ra bàn giao cho nhóm:**
  1. `train.py` + `losses.py` + kết nối W&B chạy thông suốt trên dữ liệu giả (trước **20/11 tối**) — đây là đường găng để A và B bắt đầu train.
  2. Ghép và nộp **Proposal 2 trang** (22/11) và nháp phần mở đầu **Milestone 4 trang** (30/11).
  3. Kết quả **E6 (SAM zero-shot)** (trước **29/11**) và **E5 (Loss) + E7 (Augmentation)** (trước **01/12**).
  4. Chế độ so sánh 2–3 mô hình cạnh nhau, thư viện ảnh mẫu, deploy Vercel và **video demo dự phòng** (trước **05/12**).
- **Điểm phải nắm chắc khi vấn đáp:** từng dòng trong `train.py` (AMP `GradScaler`, cosine warmup, early stopping); đạo hàm và ý nghĩa của BCE, Dice, Focal, Tversky (vai trò của $\alpha=0.3, \beta=0.7$ với polyp nhỏ); cơ chế prompt của SAM và vì sao hộp lấy từ Ground Truth chỉ là cận trên lạc quan.

---

## 4. Giao thức thí nghiệm (cố định)

### 4.1. Dữ liệu

- **Kvasir-SEG:** 1000 ảnh JPG + 1000 mask JPG, kích thước không đồng nhất (khoảng 332×487 đến 1920×1072).
- **Chia tập:** Train/Val/Test = **800/100/100**, ngẫu nhiên theo ảnh, **seed 42**, lưu cố định vào `data/splits/splits.csv` (cột: `id`, `split`). Không ai chia lại. Có thể phân tầng theo nhóm kích thước polyp nếu làm được.
- **Hạn chế cần ghi trong Limitations:** không có ID bệnh nhân nên không chia theo bệnh nhân; có thể có ảnh gần giống nhau giữa các tập.
- **Tiền xử lý:** ảnh resize **256×256** (bilinear), mask resize bằng **nearest**, nhị phân hóa `mask > 127`, chuẩn hóa mean/std ImageNet `(0.485, 0.456, 0.406)/(0.229, 0.224, 0.225)`. Kiểm tra bằng `assert` mask chỉ chứa `{0, 1}`.
- **Augmentation (chỉ tập train), 3 mức:**
  - `none`: không biến đổi ngoài resize và chuẩn hóa.
  - `basic` (mặc định): lật ngang và lật dọc (p=0.5), xoay/dịch/scale nhẹ (±30°, scale 0.9–1.1, dịch ±6%, p=0.5), độ sáng/tương phản ±0.2 (p=0.5).
  - `strong`: basic + GaussianBlur hoặc GaussNoise. Biến đổi hình học áp đồng thời cho ảnh và mask; biến đổi màu chỉ cho ảnh.

### 4.2. Huấn luyện

| Tham số | Giá trị |
| --- | --- |
| Optimizer | AdamW, weight decay 1e-4 |
| Scheduler | Cosine, warmup 3 epoch |
| Epoch tối đa | 100; dừng sớm patience 15 theo **val Dice** |
| Batch size | 16 (giảm 8 nếu thiếu VRAM; SegFormer có thể 4–8) |
| Mixed precision | Bật (`torch.autocast` + `GradScaler`) |
| Loss mặc định (so sánh kiến trúc) | BCEWithLogits + Dice, trọng số 0.5/0.5 |
| Checkpoint | `best.pth` theo val Dice, và `last.pth` |
| Seed | 0, 1, 2 cho kết quả cuối; seed 0 cho tìm LR. Cố định `torch`, `numpy`, `random`, cudnn |

### 4.3. Chọn learning rate (trên val, mỗi cấu hình)

Không ép chung một LR cho mọi mô hình. Mỗi cấu hình thử 3 giá trị, **40 epoch, seed 0, đánh giá bằng val Dice**, rồi lấy LR tốt nhất để chạy 3 seed đầy đủ.

- Mô hình train từ đầu (U-Net scratch, SegFormer scratch): `{1e-3, 3e-4, 1e-4}`.
- Mô hình pretrained (U-Net-R34, SegFormer pretrained): `{3e-4, 1e-4, 3e-5}`.

Ghi bảng LR vào báo cáo (phụ lục hoặc Experiments). Test **không** được dùng để chọn LR.

### 4.4. Đánh giá

- Mọi metric tính **theo từng ảnh** rồi lấy trung bình; báo cáo **mean ± std qua 3 seed** (std giữa các seed, trung bình theo ảnh trong mỗi seed).
- Ngưỡng dự đoán 0.5 (có thể dò τ trên val, không dò trên test).
- Metric tính ở **256×256**, ghi rõ trong báo cáo. (Demo web có thể trả mask ở kích thước ảnh gốc.)
- **Test chỉ chạy một lần cho mỗi checkpoint cuối.** Chọn mô hình tốt nhất theo val.
- Quy tắc công bằng khi so sánh kiến trúc: cùng split, cùng augmentation, cùng loss, cùng epoch tối đa và tiêu chí dừng sớm, chỉ khác yếu tố đang thử.

### 4.5. Đặt tên và lưu trữ

- Tên run: `{mã}_{mô hình}_{loss}_s{seed}`, ví dụ `E2_unet_r34_bcedice_s1`.
- Mỗi run lưu `runs/{tên run}/config.yaml`, `log.csv`, `best.pth`, `last.pth` (không commit; chia sẻ qua Google Drive hoặc HF Hub).
- Mỗi run ghi thêm 1 dòng vào `results/results.csv`: `run, model, loss, aug, img_size, lr, seed, epochs, best_val_dice, test_dice, test_iou, precision, recall, params, train_minutes, ms_per_image`.
- Một project W&B chung tên `btl-medseg`, mời giảng viên.

---

## 5. Danh sách thí nghiệm

### 5.1. Bảng tổng

| Mã | Mô hình | Biến thay đổi | Cố định | Owner | Số run | Hạn |
| --- | --- | --- | --- | --- | --- | --- |
| **E1** | M1 U-Net scratch | LR (tìm 3 mức), 3 seed | BCE+Dice, aug basic | **A** | 6 | 27/11 |
| **E2** | M2 U-Net-R34 pretrained | LR (tìm 3 mức), 3 seed | BCE+Dice, aug basic | **A** | 6 | 27/11 |
| **E3** | M3 SegFormer-B2 pretrained | LR (tìm 3 mức), 3 seed | BCE+Dice, aug basic | **B** | 6 | 30/11 |
| **E4** | M4 SegFormer-B2 scratch | LR (tìm 3 mức), 3 seed | BCE+Dice, aug basic | **B** | 6 | 01/12 |
| **E5** | U-Net-R34 | Loss: `Dice`, `Focal`, `Tversky` (3 seed; so với mốc `BCE+Dice` của E2) | LR của E2, aug basic | **C** | 9 | 01/12 |
| **E6** | SAM ViT-B | Prompt: hộp GT, hộp GT nhiễu, điểm | Suy luận trên 100 ảnh test | **C** | Suy luận | 29/11 |
| **E7** | U-Net-R34 | Augmentation: `none`, `strong` (`basic` lấy từ E2) | LR của E2, BCE+Dice, 1 seed | **C** | 2 | 01/12 |
| **ISIC** *(tùy chọn)* | M1, M2, M3 | Dataset ISIC 2018 (kiểm chứng chéo miền) | Cấu hình tốt nhất từ Kvasir, 1 seed | **B** (loader 30/11 + M3), **A** (M1, M2) | 3 | 02/12 |

Tổng số run huấn luyện: **A = 12 run (+2 ISIC)**, **B = 12 run (+1 ISIC)**, **C = 11 run + SAM evaluation** (tổng 35 run chính). Mỗi run khoảng 20–40 phút trên GPU cỡ T4 (đo lại bằng run thử đầu tiên). Nếu thiếu thời gian, E5 có thể giảm xuống 1–2 seed.

### 5.2. Bảng 2×2 (trọng tâm phân tích — A và B phối hợp)

| | Train từ đầu | Pretrained (ImageNet) |
| --- | --- | --- |
| **CNN (U-Net)** | M1 (E1 — A chạy) | M2 (E2 — A chạy) |
| **Transformer (SegFormer)** | M4 (E4 — B chạy) | M3 (E3 — B chạy) |

Câu hỏi để phân tích: (a) pretrain tăng Dice bao nhiêu với mỗi loại; (b) khi không pretrain, loại nào ổn định hơn (std giữa seed, learning curve); (c) lỗi khác nhau thế nào trên polyp nhỏ; (d) chi phí (tham số, thời gian/epoch, ms/ảnh).

### 5.3. Mẫu bảng kết quả trong báo cáo

**Bảng chính (3 seed, test):**

| Mô hình | Pretrain | Dice ↑ | IoU ↑ | Precision | Recall | Tham số | Phút/run | ms/ảnh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net (M1) | Không | … ± … | … ± … | … | … | … M | … | … |
| U-Net-R34 (M2) | ImageNet | | | | | | | |
| SegFormer-B2 (M3) | ImageNet | | | | | | | |
| SegFormer-B2 (M4) | Không | | | | | | | |

**Bảng loss & aug (E5, E7 — C phụ trách):**
- Loss `{BCE+Dice (mốc E2), Dice, Focal, Tversky}` × `{Dice tổng, Dice nhóm polyp nhỏ, Recall, Precision}` (đúng 3 hàm loss trong yêu cầu mở rộng của đề).
- Augmentation `{none, basic, strong}` × `{Val Dice, Test Dice, Test IoU}`.

**Bảng SAM (E6 — C phụ trách):** Prompt `{hộp GT, hộp GT có nhiễu, điểm}` so với U-Net-R34 và SegFormer `{Dice, IoU}`.

**Bảng theo kích thước polyp (A & B phụ trách):** nhóm nhỏ (<5% diện tích ảnh), vừa (5–20%), lớn (>20%), Dice từng mô hình.

---

## 6. Đặc tả kỹ thuật

### 6.1. M1: U-Net tự cài (A cài trong `src/models/unet.py`)

- Đầu vào `B×3×256×256`, đầu ra logits `B×1×256×256` (không áp sigmoid trong model).
- Khối `DoubleConv = (Conv3×3, padding=1 → BatchNorm → ReLU) × 2`.
- Encoder 4 tầng: `64 → 128 → 256 → 512`, sau mỗi tầng `MaxPool 2×2`. Bottleneck `1024` ở 16×16 (có thể thêm Dropout 0.3).
- Decoder: `ConvTranspose2d(k=2, s=2)` → concat với đặc trưng encoder cùng tầng → `DoubleConv`; kênh `512 → 64`. Đầu ra `Conv 1×1`.
- Kích thước ảnh phải chia hết cho 16.

| Tầng | Đầu ra (C×H×W) |
| --- | --- |
| Enc1 | 64×256×256 |
| Enc2 | 128×128×128 |
| Enc3 | 256×64×64 |
| Enc4 | 512×32×32 |
| Bottleneck | 1024×16×16 |
| Dec4 | 512×32×32 |
| Dec3 | 256×64×64 |
| Dec2 | 128×128×128 |
| Dec1 | 64×256×256 |
| Head (1×1) | 1×256×256 |

- Số tham số khoảng 31M (base 64). In số thật bằng `sum(p.numel() for p in model.parameters())` và ghi vào bảng. Nếu thiếu VRAM, dùng `base_ch=32` (khoảng 8M) nhưng phải dùng thống nhất và ghi rõ.
- **Test bắt buộc:** input `2×3×256×256` → output `2×1×256×256`; overfit 1 batch (Dice → gần 1.0).

### 6.2. M2: U-Net-ResNet34 pretrained (A cài trong `src/models/unet_r34.py`)

- `segmentation_models_pytorch.Unet(encoder_name="resnet34", encoder_weights="imagenet", classes=1)`. Khoảng 24M tham số.
- Chuẩn hóa ImageNet là bắt buộc. LR nhỏ hơn M1 (lưới ở §4.3).
- Đây là mô hình thư viện: ghi rõ trong Method. Phần tự cài là M1.

### 6.3. M3 và M4: SegFormer-B2 (B cài trong `src/models/segformer.py`)

- Dùng Hugging Face `transformers`:
  - **Pretrained (M3):** `SegformerForSemanticSegmentation.from_pretrained("nvidia/mit-b2", num_labels=1)`. Phần decoder head khởi tạo ngẫu nhiên, encoder lấy từ ImageNet.
  - **Scratch (M4):** tạo model từ `SegformerConfig` (cùng cấu hình B2) với trọng số ngẫu nhiên.
  - Nên kiểm tra tên checkpoint và tính khả dụng trên HF trước khi dùng. Nếu train trên Kaggle (cần bật internet), tải checkpoint trước rồi upload thành Kaggle Dataset.
- Logits của SegFormer có kích thước 1/4 ảnh vào, nên cần wrapper upsample về H×W:

```python
class SegFormerWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):                       # x: B×3×H×W
        out = self.m(pixel_values=x).logits     # B×1×H/4×W/4
        return F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)
```

- Cỡ ảnh 256 chia hết cho 32, phù hợp. Nếu thiếu VRAM: batch 4–8 và bật AMP.
- Số tham số khoảng 27M; in số thật.

### 6.4. Hàm loss (C cài trong `src/losses.py`)

- `BCE`: BCEWithLogits trên từng pixel (cài sẵn để kết hợp).
- `Dice loss = 1 − (2·Σ p·g + ε) / (Σ p + Σ g + ε)`, ε = 1 (**1 trong 3 loss đề yêu cầu**).
- `Focal loss`: Focal trên từng pixel với γ = 2, α = 0.25 (**1 trong 3 loss đề yêu cầu**, tập trung vào pixel khó/biên polyp). Có thể cài thêm biến thể `Focal+Dice` (0.5/0.5) nếu cần.
- `Tversky loss`: `TI = TP / (TP + α·FP + β·FN)`, loss = `1 − TI`, với **α = 0.3, β = 0.7** (**1 trong 3 loss đề yêu cầu**, phạt bỏ sót FN nặng hơn báo nhầm FP, hợp với polyp nhỏ).
- `BCE+Dice` (mặc định cho E1–E4, E7): `0.5·BCE + 0.5·Dice`, dùng làm mốc tham chiếu trong E5.
- Chọn loss qua config: `loss: bce | dice | focal | tversky | bce_dice | focal_dice`.

### 6.5. Metric (B cài trong `src/metrics.py`)

Với `P` là mask dự đoán, `G` là mask thật, trên từng ảnh:

- `Dice = 2·|P∩G| / (|P| + |G|)`
- `IoU = |P∩G| / |P∪G|` (quan hệ: `Dice = 2·IoU / (1 + IoU)`)
- `Precision = TP / (TP + FP)`, `Recall = TP / (TP + FN)`
- Xử lý chia 0 bằng ε. Kvasir-SEG ảnh nào cũng có polyp, nhưng vẫn phải xử lý trường hợp mask rỗng.
- **Unit test bắt buộc:** TP = 800, FP = 100, FN = 200 → IoU = 800/1100 ≈ 0.727, Dice ≈ 0.842; dự đoán trùng khớp hoàn toàn → Dice = 1.
- Tùy chọn: `Pixel accuracy` (để minh họa vì sao số này cao giả tạo khi nền chiếm đa số) và `HD95` (qua `monai.metrics`).

### 6.6. E6: SAM zero-shot (C cài trong `src/sam_eval.py`)

- Mô hình: SAM ViT-B (checkpoint công bố của Meta hoặc bản `facebook/sam-vit-base` trên HF). Không fine-tune.
- **Prompt (cần ghi rõ là cận trên lạc quan):**
  - *Hộp GT:* hộp bao quanh từ ground truth (nếu nhiều polyp rời nhau thì dùng hộp cho từng thành phần liên thông hoặc hộp bao tất cả; chọn một cách và dùng thống nhất).
  - *Hộp GT có nhiễu:* dịch/giãn hộp ngẫu nhiên khoảng 10% để sát thực tế hơn.
  - *Điểm (tùy chọn):* tâm của mask GT làm điểm dương.
- Tắt multimask (`multimask_output=False`), đo Dice/IoU trên 100 ảnh test sau khi đưa mask về 256×256 bằng nearest để khớp các mô hình khác.
- Nội dung phân tích: SAM khác miền dữ liệu (ảnh tự nhiên so với nội soi), ảnh hưởng của chất lượng prompt, các ca SAM sai (phản quang, biên mờ). Nếu còn thời gian, thử MedSAM làm mốc tham khảo (tùy chọn).

### 6.7. Trực quan hóa và phân tích lỗi (B viết script `scripts/visualize.py`, cả nhóm cùng phân tích)

- Overlay 3 màu: TP xanh lá, FP đỏ, FN vàng.
- Lưới định tính 4–6 ảnh × các mô hình (cùng ảnh, cùng thứ tự). Chọn cả ca tốt và ca xấu.
- 10 ảnh có Dice thấp nhất, phân loại lỗi: polyp nhỏ, phản quang, biên mờ, nhiều polyp, che khuất.
- Learning curve (train/val loss, val Dice) từ log.
- Attention map hoặc Grad-CAM cho SegFormer (B làm). Với U-Net-R34 có thể dùng Grad-CAM trên encoder cho đối chiếu (tùy chọn).
- Dice theo nhóm kích thước polyp cho mọi mô hình chính.

---

## 7. Cấu trúc repo và interface code

### 7.1. Monorepo

```
medseg/
├── configs/            # base.yaml, e1_unet.yaml, e2_unet_r34.yaml, e3_segformer_pre.yaml, ...
├── data/
│   ├── raw/            # không commit (README ghi cách tải Kvasir-SEG, ISIC)
│   └── splits/         # splits.csv (commit)
├── src/
│   ├── dataset.py      # KvasirDataset, get_dataloaders (A); ISICDataset (B)
│   ├── transforms.py   # get_train_tf(level), get_eval_tf()                     (A)
│   ├── models/
│   │   ├── __init__.py # build_model(name)                                      (A, B)
│   │   ├── unet.py     # U-Net tự cài                                           (A)
│   │   ├── unet_r34.py # smp.Unet resnet34                                      (A)
│   │   └── segformer.py# wrapper + build pretrained/scratch                     (B)
│   ├── losses.py       # build_loss(name)                                       (C)
│   ├── metrics.py      # compute_metrics(...)                                   (B)
│   ├── train.py        # python train.py --config configs/xxx.yaml              (C)
│   ├── evaluate.py     # python evaluate.py --run <tên run> --split test        (B)
│   ├── sam_eval.py     # E6                                                     (C)
│   ├── infer.py        # suy luận 1 ảnh, dùng chung tiền xử lý với evaluate     (A)
│   └── utils/seed.py
├── scripts/visualize.py                                                         (B)
├── notebooks/          # eda.ipynb (A), error_analysis.ipynb (B)
├── results/            # results.csv, per_image_<run>.csv, figures/
├── server/             # FastAPI + Dockerfile                                   (A)
├── web/                # Next.js (B làm lõi, C làm so sánh & benchmark)
├── report/             # template ACL + bib
├── requirements.txt
└── README.md           # cài đặt, tải data, train, eval, demo, link checkpoint
```

### 7.2. Chữ ký hàm (chốt ngày 18/11, không đổi nếu chưa báo nhóm)

```python
# src/dataset.py (A: Kvasir, B: ISIC)
def get_dataloaders(cfg) -> tuple[DataLoader, DataLoader, DataLoader]:
    # mỗi batch là dict:
    #   "image": FloatTensor B×3×H×W   (đã chuẩn hóa)
    #   "mask" : FloatTensor B×1×H×W   (giá trị {0., 1.})
    #   "id"   : list[str]             (tên file, để truy vết ảnh lỗi)

# src/models/__init__.py (A, B)
def build_model(name: str, **kw) -> nn.Module:
    # name in {"unet", "unet_r34", "segformer_b2_pre", "segformer_b2_scratch"}
    # forward(x: B×3×H×W) -> logits B×1×H×W   (KHÔNG áp sigmoid)

# src/losses.py (C)
def build_loss(name: str) -> nn.Module:
    # name in {"bce", "dice", "focal", "tversky", "bce_dice", "focal_dice"}
    # forward(logits, mask) -> scalar

# src/metrics.py (B)
def compute_metrics(logits, mask, thr=0.5) -> dict[str, torch.Tensor]:
    # trả {"dice", "iou", "precision", "recall"} theo từng ảnh (tensor độ dài B)
```

### 7.3. Mẫu `config.yaml`

```yaml
exp: E2_unet_r34_bcedice
seed: 0
data: {name: kvasir, img_size: 256, aug: basic, splits: data/splits/splits.csv}
model: {name: unet_r34}
loss: bce_dice
optim: {name: adamw, lr: 1.0e-4, weight_decay: 1.0e-4}
sched: {name: cosine, warmup_epochs: 3}
train: {epochs: 100, batch_size: 16, amp: true, early_stop_patience: 15}
log: {wandb_project: btl-medseg}
```

---

## 8. Demo web: Next.js (Vercel) + FastAPI (Hugging Face Spaces)

### 8.1. Vì sao tách hai phần

Vercel không chạy được suy luận PyTorch (gói serverless bị giới hạn dung lượng, không có GPU, thời gian chạy ngắn, body request giới hạn khoảng 4.5 MB; nên kiểm tra lại các giới hạn này trên tài liệu Vercel). Vì vậy:

```
Trình duyệt (Next.js trên Vercel)  ──HTTPS, CORS──►  FastAPI (Docker, HF Space, CPU)
                                                          │ nạp checkpoint từ HF Hub
```

### 8.2. API (hợp đồng, chốt tuần 1)

| Endpoint | Chức năng |
| --- | --- |
| `GET /health` | Kiểm tra server còn sống (dùng để đánh thức Space) |
| `GET /models` | Danh sách mô hình khả dụng, số tham số, Dice test của từng mô hình |
| `POST /predict` | `multipart/form-data`: `file`, `model` ∈ {`unet`, `unet_r34`, `segformer`}, `threshold` (mặc định 0.5) |

Phản hồi của `/predict` (JSON):

```json
{
  "model": "unet_r34",
  "threshold": 0.5,
  "width": 1920, "height": 1072,
  "mask_png_b64": "...",
  "heatmap_png_b64": "...",
  "area_pct": 7.4,
  "latency_ms": 312
}
```

Mask và heatmap trả về ở **kích thước ảnh gốc** (resize xác suất bằng bilinear rồi mới ngưỡng).

### 8.3. Backend (A phụ trách)

- FastAPI + PyTorch bản CPU, đóng gói Docker; Space chạy ở cổng 7860 (cấu hình `app_port` nếu cần).
- Lúc khởi động nạp checkpoint từ HF Hub bằng `huggingface_hub` (không commit `.pth` vào repo). Các mô hình nạp sẵn, dùng `torch.inference_mode()`.
- Tiền xử lý và hậu xử lý **import lại từ `get_eval_tf` và `infer.py`** để số liệu khớp báo cáo.
- Giới hạn tải lên (ví dụ 10 MB), kiểm tra định dạng ảnh, CORS chỉ cho phép domain Vercel và `localhost`.
- SAM **không** đưa vào demo trực tiếp (CPU chậm); chỉ trình bày kết quả tính sẵn.

### 8.4. Frontend (B làm lõi, C làm phần phụ)

- Next.js (App Router) + TypeScript + Tailwind. Biến môi trường `NEXT_PUBLIC_API_URL`.
- Gọi API **trực tiếp từ trình duyệt**, không qua route của Vercel; resize ảnh phía client xuống ≤1024 px trước khi gửi.
- **Lõi (B):** kéo thả ảnh, dropdown chọn mô hình, thanh trượt ngưỡng τ, overlay mask lên ảnh với thanh trượt độ trong suốt, hiển thị heatmap, `area_pct`, `latency_ms`, trạng thái đang tải và lỗi.
- **Phụ (C):** chế độ so sánh cạnh nhau 2–3 mô hình trên cùng ảnh, thư viện 6–8 ảnh test mẫu (kèm công tắc hiển thị ground truth), trang Benchmark (bảng kết quả E1–E7 tĩnh và vài ca SAM tính sẵn).
- Dòng cảnh báo cố định: *"Sản phẩm học tập, không dùng để chẩn đoán y khoa."* Không khuyến khích tải ảnh bệnh nhân thật.

### 8.5. Triển khai và dự phòng

- [ ] Space miễn phí **ngủ khi không có truy cập**: gọi `/health` trước giờ thuyết trình ít nhất 10 phút.
- [ ] Quay **video demo dự phòng** (C phụ trách, chốt 05/12).
- [ ] Có sẵn `docker-compose up` chạy local (backend + frontend) làm phương án cuối.
- [ ] Ghi link demo, link Space và link checkpoint vào README.
- [ ] Nếu còn thời gian dư: thử xuất ONNX và chạy bằng ONNX Runtime Web để demo không cần server (tùy chọn, không bắt buộc).

---

## 9. Lịch chi tiết theo ngày (18/11 → 07/12)

> **Lưu ý khớp khung 6 tuần của môn học:** Đề cương môn học chia 6 tuần với 3 mốc nộp bắt buộc (**Proposal** cuối tuần 1, **Milestone** cuối tuần 3, **Báo cáo cuối** tuần 6). Quỹ thời gian thực tế từ hôm nay (18/11) đến hạn nộp (07–08/12) là **3 tuần cao điểm**, nên lịch dưới đây lồng đủ cả 3 mốc nộp bắt buộc vào cuối mỗi tuần (22/11 · 30/11 · 07/12). Nếu lớp bạn đã nộp Proposal/Milestone trước đó hoặc có ngày hạn khác từ giảng viên, chỉ cần dời đúng ngày nộp giấy tờ, còn đường găng kỹ thuật giữ nguyên.

**Họp:** 18/11 kick-off (45 phút) · 23/11 (20 phút) · 26/11 (15 phút) · 30/11 (20 phút) · 03/12 (30 phút) · 06/12 (60 phút, tập thuyết trình và mock vấn đáp). Mỗi tối: cập nhật 2–3 dòng trong nhóm chat (hôm nay xong gì, mai làm gì, đang kẹt gì).

### Tuần 1 (18–23/11): Nền tảng & Proposal

| Ngày | Thành viên A | Thành viên B | Thành viên C |
| --- | --- | --- | --- |
| **T4 18/11** | Kick-off cả nhóm: chốt §4, §7.2, §8.2. Tạo repo, mời giảng viên. Tải Kvasir-SEG, kiểm tra mỗi ảnh có đúng 1 mask | Tạo project W&B, mời giảng viên. Dựng template ACL tiếng Việt | Khung `train.py`, `configs/base.yaml`. Dùng dữ liệu và mô hình giả |
| **T5 19/11** | EDA (`eda.ipynb`): kích thước ảnh, tỉ lệ diện tích polyp, nhóm kích thước; chia 800/100/100, `splits.csv` | `metrics.py` + unit test (IoU≈0.727). Thử biên dịch template ACL tiếng Việt bằng XeLaTeX | `losses.py`: BCE, Dice, Focal, Tversky, BCE+Dice |
| **T6 20/11** | **Bàn giao `dataset.py`, `get_dataloaders`** (nhị phân hóa mask, resize) trước 20h | Wrapper SegFormer (`segformer.py`) + smoke test (shape, forward, VRAM) | **Bàn giao `train.py`** hoàn chỉnh (AMP, AdamW, cosine, early stop, log CSV & W&B) trước 20h |
| **T7 21/11** | `transforms.py` (3 mức aug); vẽ 16 cặp ảnh–mask sau aug để kiểm tra khớp | Skeleton `evaluate.py`; dựng skeleton Next.js với API giả | Tích hợp `dataset.py` của A vào `train.py`; overfit 1 batch (Dice → ~1) |
| **CN 22/11** | `unet.py` (M1) + test shape, in số tham số; `unet_r34.py`. Viết §Dữ liệu & CNN cho proposal | Viết §Bài toán, §SegFormer & §Đánh giá cho proposal | Viết §Loss/SAM & ghép proposal (≤2 trang). **Nộp Proposal** |
| **T2 23/11** | **Họp M1.** Chạy thử M1 end-to-end; bắt đầu tìm LR cho **E1 và E2** | Bắt đầu tìm LR cho E3 | Thiết lập môi trường SAM (`sam_eval.py`), thử trên 5 ảnh |

**Mốc M1 (23/11):** `train.py` chạy trọn vòng với M1; overfit 1 batch OK; unit test metric qua; 16 ảnh overlay khớp; proposal đã nộp.

### Tuần 2 (24–30/11): Baseline, Mô hình chính & Milestone

| Ngày | Thành viên A | Thành viên B | Thành viên C |
| --- | --- | --- | --- |
| **T3 24/11** | Tìm LR cho **E2 (ưu tiên xong trước để báo C)** và E1; viết `infer.py`, skeleton FastAPI | Tìm LR cho E3; hoàn thiện `evaluate.py` (CSV từng ảnh) và `visualize.py` | Hoàn thiện `sam_eval.py`; chuẩn bị sẵn toàn bộ config cho E5 và E7 |
| **T4 25/11** | **Chốt LR của E2 (báo ngay cho C tối 25/11)**. Bắt đầu chạy E1 (3 seed) | Chốt LR E3, bắt đầu chạy E3 (3 seed) | E6: chạy SAM hộp GT trên 100 ảnh test |
| **T5 26/11** | **Họp ngắn.** Hoàn tất E1, bắt đầu chạy E2 (3 seed) | Chạy tiếp E3 (3 seed) | **Nhận LR E2 từ A**, bắt đầu chạy E5 (`Dice`, `Focal`, `Tversky` × 3 seed) |
| **T6 27/11** | Hoàn tất E2 (3 seed) | Tìm LR cho E4 (SegFormer scratch) | Chạy tiếp E5 |
| **T7 28/11** | Backend FastAPI nạp checkpoint thật (E1, E2), tạo HF Space | Chạy E4 (3 seed); làm frontend lõi Next.js gọi API giả | E6: chạy thêm biến thể hộp nhiễu & điểm. Tiếp tục E5 |
| **CN 29/11** | Chạy `evaluate.py` cho E1, E2; viết §Dữ liệu & Kết quả E1–E2 cho Milestone | Phân tích lỗi sơ bộ (10 ảnh Dice thấp nhất); viết §SegFormer (E3) cho Milestone. Viết sẵn `ISICDataset` (nếu dự kiến mở ISIC) | Hoàn tất E6. Viết §Tiến độ, §Khó khăn, §Kế hoạch E4–E7 và ghép Milestone |
| **T2 30/11** | **Họp M2.** Bảng v1 (E1–E3). **Chốt quyết định có chạy ISIC ngày 01/12 không.** **Nộp Milestone (≤4 trang)** | Như bên | Như bên |

**Mốc M2 (30/11):** `results.csv` có E1, E2, E3 đủ 3 seed và E6 xong; milestone đã nộp; API skeleton và frontend lõi chạy; nếu làm ISIC thì `ISICDataset` đã sẵn sàng.

### Tuần 3 (01–07/12): Mở rộng, Báo cáo cuối, Demo & Nộp bài

| Ngày | Thành viên A | Thành viên B | Thành viên C |
| --- | --- | --- | --- |
| **T3 01/12** | Nếu mở ISIC: dùng `ISICDataset` của B chạy ngay M1, M2 (1 seed). Nếu không: kiểm tra chéo log & chuẩn bị deploy | Hoàn tất E4. Xuất Attention map SegFormer. Nếu mở ISIC: chạy M3 (1 seed) | Hoàn tất E5 và chạy **E7 (aug `none`, `strong`)**. Làm trang Benchmark tĩnh trên web |
| **T4 02/12** | Deploy HF Space với checkpoint thật (M1, M2, M3); kiểm tra số trên web khớp `evaluate.py` | Chạy `visualize.py` xuất toàn bộ lưới định tính & learning curve; xuất `results_final.csv` (mean ± std) | Hoàn thiện frontend: chế độ so sánh cạnh nhau + thư viện ảnh mẫu; cùng B nối API thật |
| **T5 03/12** | **CODE FREEZE** (họp 30 phút): khóa bảng số liệu và hình. Viết README phần data & backend | Khóa toàn bộ hình cho §5 Analysis. Viết README phần eval & SegFormer | Viết README phần train, loss, SAM, frontend |
| **T6 04/12** | Viết §3.1 (U-Net), §4.1–4.2 (Experiments), §5.1 (Analysis CNN & kích thước polyp) | Viết §2 (Related Work), §3.2 (SegFormer), §4.3 (Metric), §5.2 (Bảng 2×2 & attention) | Viết Abstract, §1 (Intro), §3.3–3.4 (Loss, SAM), §5.3 (Analysis Loss/Aug/SAM), §6 (Conclusion) |
| **T7 05/12** | Ghép báo cáo v1 hoàn chỉnh (tối). Làm 4 slide phần Data & CNN | Ghép §5 Analysis. Làm 4 slide phần SegFormer, Bảng 2×2 & Demo | Deploy Vercel; quay **video demo dự phòng**; làm 4 slide phần Intro, Loss/Aug & SAM |
| **CN 06/12** | Đọc chéo báo cáo, viết chung Limitations/Đóng góp/AI. Họp 60 phút: tập thuyết trình bấm giờ, mock vấn đáp | Như bên | Như bên |
| **T2 07/12** | Kiểm tra lần cuối (§14). **Nộp sáng.** Thuyết trình | Như bên | Như bên |
| T3 08/12 | Chỉ dùng khi có sự cố. Không lên kế hoạch việc mới | | |

**Mốc M3 (03/12):** không thêm thí nghiệm mới sau code freeze.
**Mốc M4 (05/12 tối):** báo cáo v1, slide v1, video demo dự phòng.

> Nếu hạn thật là 08/12, mốc code freeze vẫn giữ 03/12 hoặc lùi nhiều nhất 1 ngày; dùng thêm ngày cho đọc chéo và tập thuyết trình, không dùng để thêm thí nghiệm.

---

## 10. Giấy tờ (đã chia đều phần viết và slide)

### 10.1. Việc cần làm sớm nhất

- [ ] Mời giảng viên vào repo GitHub (ngay hôm nay).
- [ ] Bật W&B (hoặc TensorBoard) và chia sẻ với giảng viên.
- [ ] Nộp proposal đúng hạn; nộp milestone đúng hạn (hai mốc này được chấm ở mục "Quá trình").
- [ ] Commit mỗi ngày (cả ba người), log huấn luyện đều đặn.

### 10.2. Proposal (≤2 trang, ACL)

Bài toán; đầu vào/đầu ra; dữ liệu (Kvasir-SEG, ISIC tùy chọn, cách chia); baseline dự kiến (U-Net scratch, U-Net-R34); mô hình Transformer dự kiến (SegFormer); cách đánh giá (Dice, IoU, 3 seed, test một lần); phân công A/B/C; lịch tóm tắt. *(A viết dữ liệu & CNN, B viết bài toán, SegFormer & đánh giá, C viết loss/SAM & ghép nộp).*

### 10.3. Milestone (≤4 trang, ACL)

Kết quả baseline (E1, E2, E3 kèm bảng tìm LR); kết quả bước đầu của E6 (SAM); tiến độ so với kế hoạch; khó khăn gặp phải; kế hoạch còn lại (E4, E5, E7, demo). *(Chia đều ngày 29/11: A viết dữ liệu + bảng kết quả E1–E2; B viết phương pháp + kết quả E3 & phân tích lỗi sơ bộ; C viết kết quả E6, tiến độ, khó khăn, kế hoạch còn lại và ghép nộp).*

### 10.4. Báo cáo cuối (ACL, ≤8 trang nội dung — mỗi người ~2.4 trang)

**Định dạng:** template ACL chính thức, `\usepackage[final]{acl}`, ghi họ tên và MSSV của 3 người, A4 hai cột, giữ nguyên font, cỡ chữ và lề; tiếng Việt, biên dịch XeLaTeX hoặc LuaLaTeX (thử từ 19/11, thường phải chỉnh font; nếu lỗi dùng Overleaf); trích dẫn kiểu tác giả–năm (`\citet`, `\citep`) bằng BibTeX.

| Mục | Nội dung chi tiết | Độ dài | Người viết chính |
| --- | --- | --- | --- |
| **Abstract** (150–250 từ) | Bài toán, phương pháp, **con số chính** | ~0.2 tr | **C** *(cả nhóm duyệt)* |
| **1. Introduction** | Ung thư đại trực tràng và nội soi; phát biểu bài toán (input/output); câu hỏi nghiên cứu; đóng góp | 0.7 tr | **C** |
| **2. Related Work** | FCN, U-Net, SegFormer/ViT, SAM; chỉ trích dẫn bài đã đọc | 0.5 tr | **B** |
| **3. Method** *(1.5 tr)* | • **§3.1:** Kiến trúc U-Net tự cài (M1) và U-Net-ResNet34 (M2), hình kiến trúc<br>• **§3.2:** Kiến trúc SegFormer-B2 (M3, M4) và wrapper upsample<br>• **§3.3–3.4:** Các hàm loss (BCE, Dice, Focal, Tversky) và cơ chế prompt SAM zero-shot<br>*(Ghi rõ phần tự cài là M1 + hàm loss/metric, phần dùng thư viện là smp, HF, SAM)* | 0.5 tr<br>0.4 tr<br>0.6 tr | **A**<br>**B**<br>**C** |
| **4. Experiments** *(1.5 tr)* | • **§4.1–4.2:** Dữ liệu Kvasir-SEG (và ISIC), chia tập, augmentation, siêu tham số, phần cứng, bảng kết quả chính<br>• **§4.3:** Định nghĩa các chỉ số đánh giá (Dice, IoU, Precision, Recall) | 1.2 tr<br>0.3 tr | **A**<br>**B** |
| **5. Analysis** *(2.5 tr — chia 3 phần)* | • **§5.1 (CNN & Kích thước polyp):** M1 vs M2, hiệu quả theo 3 nhóm kích thước polyp (nhỏ/vừa/lớn), các ca lỗi điển hình của CNN<br>• **§5.2 (Bảng 2×2 & Trực quan hóa):** So sánh CNN vs Transformer × Scratch vs Pretrained, attention map, lưới so sánh định tính (và ISIC nếu có)<br>• **§5.3 (Loss, Aug & SAM):** Bảng so sánh 4 hàm loss (đặc biệt trên polyp nhỏ), ablation augmentation (E7), phân tích SAM zero-shot | 0.7 tr<br><br>1.2 tr<br><br>0.6 tr | **A**<br><br>**B** *(kiêm ghép §5)*<br><br>**C** |
| **6. Conclusion** | Kết quả chính và hướng phát triển | 0.3 tr | **C** |
| **Limitations** *(bắt buộc, ngoài 8 tr)* | Không chia theo bệnh nhân; một nguồn dữ liệu nhỏ; hộp SAM lấy từ GT (cận trên); metric ở 256×256; chưa kiểm định lâm sàng | – | **Cả nhóm** |
| **Đóng góp & AI** *(bắt buộc, ngoài 8 tr)* | Bảng đóng góp từng người (33.3% mỗi người) và khai báo công cụ AI | – | **Cả nhóm** |
| **References** *(ngoài 8 tr)* | Ronneberger 2015, He 2016, Xie 2021, Kirillov 2023, Jha 2020, Lin 2017, Salehi 2017, Dosovitskiy 2021… + ghép file LaTeX | – | **A** |

Phần vượt 8 trang **không được chấm**, và phụ lục có thể không được đọc, nên mọi kết quả chính phải nằm trong 8 trang. Kiểm tra: mọi số trong báo cáo khớp `results_final.csv`; hình và bảng có số thứ tự, chú thích, và được nhắc đến trong bài.

### 10.5. Slide (10–12 phút, 14 slide — mỗi người 4 slide riêng + 2 slide chung)

| Slide | Nội dung | Người làm & trình bày |
| --- | --- | --- |
| 1–2 | Tiêu đề, bài toán phân đoạn polyp, động lực lâm sàng, câu hỏi nghiên cứu | **C** (2 slide) |
| 3–4 | Dữ liệu Kvasir-SEG, EDA, tiền xử lý, giao thức thí nghiệm có kiểm soát | **A** (2 slide) |
| 5–6 | Kiến trúc U-Net tự cài (M1) vs U-Net-R34 (M2), kết quả baseline & phân tích theo kích thước polyp | **A** (2 slide) |
| 7–8 | Kiến trúc SegFormer, **Bảng 2×2 (CNN vs Transformer × Scratch vs Pretrained)** | **B** (2 slide) |
| 9 | Trực quan hóa Attention map, lưới định tính & các ca lỗi khó (phản quang, biên mờ) | **B** (1 slide) |
| 10–11 | Ablation hàm Loss (BCE, Dice, Focal, Tversky), Augmentation (E7) và đánh giá SAM zero-shot | **C** (2 slide) |
| 12 | **Demo hệ thống Web Next.js + FastAPI** (trực tiếp, kèm video dự phòng của C) | **B** (1 slide) |
| 13–14 | Kết luận, Limitations, đóng góp thành viên & Q&A | **Cả nhóm** (2 slide chung) |

Tổng cộng: **A = 4 slide**, **B = 4 slide**, **C = 4 slide**, **Chung = 2 slide**. Tập có bấm giờ ít nhất một lần (06/12).

---

## 11. Vấn đáp (30% điểm, cá nhân)

Mỗi người được hỏi 5–7 phút, gồm câu về phần mình, ít nhất một câu về phần của bạn khác; có thể bị chọn ngẫu nhiên một đoạn code (kể cả đoạn do AI viết) và yêu cầu sửa nhanh tại chỗ. **Dưới 4/10 thì tổng điểm bài tập lớn bị chặn ở 5/10.**

### 11.1. Ai cũng phải làm được (kiến thức nền tảng chung)

- [ ] Clone repo mới về máy khác, cài theo README, chạy được `train.py`, `evaluate.py`, `infer.py`.
- [ ] Giải thích luồng dữ liệu từ ảnh nội soi JPG → tensor `B×3×256×256` → logits `B×1×256×256` → xác suất → mask nhị phân → chỉ số Dice/IoU.
- [ ] Giải thích vì sao dùng Dice và IoU thay vì pixel accuracy (nền chiếm >85% ảnh nên đoán toàn nền vẫn đạt accuracy >85% nhưng Dice = 0).
- [ ] Giải thích Bảng 2×2 và kết luận chính của nhóm.

### 11.2. Câu hỏi chuyên sâu theo từng thành viên (và để 2 bạn còn lại đọc hiểu chéo)

**Thành viên A (Data, U-Net tự cài, U-Net-R34, FastAPI Backend):**
- Vì sao mask resize bằng `nearest` mà ảnh bằng `bilinear`? *(Tránh tạo ra giá trị trung gian như 0.3, 0.7 ở biên mask).* Vì sao phải nhị phân hóa `>127`? *(Mask gốc lưu dạng JPG bị nén lossy nên biên không thuần 0 và 255).*
- Skip connection nối bằng `torch.cat` khác cộng phần tử (`+` trong ResNet) thế nào? Transposed convolution học tham số ra sao và khác nội suy bilinear ở điểm nào? Kích thước ảnh vì sao phải chia hết cho 16 (với 4 lần pool)?
- BatchNorm hoạt động khác nhau thế nào giữa `model.train()` và `model.eval()`?
- Vì sao `infer.py` phải resize xác suất về kích thước ảnh gốc trước khi cắt ngưỡng τ?
- *Sửa tại chỗ:* thêm Dropout vào bottleneck của `unet.py`; đổi số kênh cơ sở từ 64 xuống 32; thêm một trường trả về trong endpoint `/predict`.

**Thành viên B (Metrics, SegFormer, Trực quan hóa, Next.js Frontend lõi):**
- Công thức Dice và IoU, chứng minh `Dice = 2·IoU / (1 + IoU)`; tính nhẩm ví dụ TP=800, FP=100, FN=200. Vì sao tính Dice theo từng ảnh rồi lấy trung bình (macro) thay vì gộp toàn bộ pixel của tập test (micro)?
- Self-attention trong SegFormer giảm chi phí tính toán bằng cách nào? SegFormer khác U-Net ở điểm nào (encoder MiT phân tầng không dùng positional encoding cố định, decoder toàn MLP ghép đa tỉ lệ)? Vì sao logits ra ở `H/4×W/4` và phải `F.interpolate`?
- Vì sao SegFormer train từ đầu (E4) kém hơn U-Net train từ đầu (E1), nhưng khi có pretrain (E3) lại cạnh tranh mạnh với U-Net-R34 (E2)? *(Vai trò của inductive bias cục bộ trong CNN so với receptive field toàn cục của Transformer).*
- *Sửa tại chỗ:* đổi ngưỡng τ trong `evaluate.py`; sửa hàm vẽ overlay trong `visualize.py` để đổi màu FP/FN; chỉnh thanh trượt ngưỡng trên giao diện Next.js.

**Thành viên C (Training loop, Hàm Loss, Ablation Aug, SAM Zero-shot, Web Benchmark):**
- BCE tính theo từng pixel độc lập nên gặp vấn đề gì khi polyp rất nhỏ? Dice loss khắc phục thế nào? Focal loss ($\gamma=2$) hạ trọng số của pixel nào? Tversky loss với $\alpha=0.3, \beta=0.7$ phạt FN nặng hơn FP ra sao, dẫn đến Recall tăng hay Precision tăng?
- Trong `train.py`: vì sao dùng `BCEWithLogitsLoss` thay vì `Sigmoid + BCELoss`? *(Ổn định số học log-sum-exp).* `GradScaler` trong AMP hoạt động thế nào?
- Trong E7: vì sao augmentation quá mạnh (`strong`) đôi khi làm giảm độ chính xác ở biên polyp?
- SAM ViT-B hoạt động theo cơ chế nào (image encoder + prompt encoder + mask decoder)? Vì sao lấy bounding box từ Ground Truth là "cận trên lạc quan" (optimistic upper bound) và khi thêm nhiễu 10% vào box thì Dice giảm?
- *Sửa tại chỗ:* thêm một hàm loss kết hợp `0.3*BCE + 0.7*Tversky` vào `losses.py`; đổi patience của early stopping; đổi cách lấy prompt điểm từ tâm khối sang điểm ngẫu nhiên trên mask GT trong `sam_eval.py`.

### 11.3. Mock vấn đáp

Ngày 06/12: mỗi người đóng vai giảng viên hỏi 2 bạn kia trong 10 phút (5 phút hỏi đúng phần bạn đó làm, 5 phút hỏi chéo sang phần của người khác). Ghi lại câu trả lời còn ngập ngừng để ôn ngay.

---

## 12. Quy ước làm việc

- **Git:** `main` luôn chạy được; mỗi người làm trên nhánh riêng (`a/data`, `b/eval`, `c/train`, `a/server`, `b/web`, …); merge qua Pull Request, người được phân công duyệt trong 24 giờ (A duyệt B, B duyệt C, C duyệt A). Commit nhỏ, thường xuyên, thông điệp rõ ràng.
- **Không commit:** dữ liệu, checkpoint, `runs/`. Dùng Google Drive hoặc HF Hub, ghi link vào README.
- **Interface:** không đổi chữ ký hàm hoặc định dạng API khi chưa báo cả nhóm.
- **Ghi kết quả:** mọi run ghi vào `results/results.csv` ngay khi xong. Báo cáo chỉ lấy số từ file này.
- **Cập nhật mỗi tối:** 2–3 dòng trong nhóm chat.
- **Quy tắc 24 giờ:** kẹt quá nửa ngày phải báo nhóm, không tự ôm.
- **Công cụ AI:** được dùng nhưng phải khai báo (§10.4). Mỗi người phải hiểu mọi đoạn code do AI viết vì vấn đáp có thể hỏi.
- **Kaggle:** mỗi người dùng đúng tài khoản của mình (không tạo tài khoản phụ). Tận dụng song song ba tài khoản.

---

## 13. Rủi ro và thứ tự cắt giảm

| Rủi ro | Dấu hiệu | Xử lý |
| --- | --- | --- |
| Hết quota GPU, Colab ngắt | Kaggle báo hết giờ | Mỗi người dùng GPU và tài khoản của mình, bật AMP, lưu checkpoint mỗi epoch, hạ batch; giảm epoch cho phần tìm LR |
| Không tải được checkpoint trên Kaggle | Lỗi mạng khi `from_pretrained` | Bật internet hoặc tải trước, upload thành Kaggle Dataset |
| Mask lệch ảnh sau augmentation | Dice thấp bất thường | Dùng albumentations với `image` và `mask` cùng lúc; xem `aug_check.png` trước M1 |
| Mô hình không hội tụ, NaN | Loss NaN hoặc đứng yên | Overfit 1 batch; giảm LR; kiểm tra chuẩn hóa; không sigmoid hai lần |
| Overfit vì dataset nhỏ | Train Dice ≫ val Dice | Tăng augmentation, weight decay, dừng sớm, dùng pretrained |
| Rò rỉ test | Test cao bất thường | Chọn mô hình, LR, ngưỡng chỉ trên val; test chạy một lần |
| SegFormer tốn VRAM | OOM | Batch 4–8, AMP, hoặc dùng B1 nếu B2 không chạy được (ghi rõ) |
| Một thành viên chậm | Không cập nhật hai ngày | Người rảnh hơn nhận việc ưu tiên cao nhất; cắt theo thứ tự dưới đây |
| Demo lỗi khi thuyết trình | Space ngủ, mất mạng | Đánh thức Space trước; video dự phòng; chạy local bằng Docker |
| Dồn việc báo cáo cuối | Chưa có nháp 04/12 | Viết nháp Related Work và Method từ tuần 1–2; code freeze cứng 03/12 |

**Thứ tự cắt khi thiếu thời gian (cắt từ trên xuống):**
1. ISIC (giảm đều cho cả A và B).
2. E7 (ablation augmentation) và biến thể SAM điểm hoặc MedSAM (giảm cho C).
3. Giảm số seed của E5 từ 3 xuống 1–2 (giảm cho C) và E4 từ 3 xuống 1–2 (giảm cho B).
4. Chế độ so sánh cạnh nhau và trang Benchmark của web.

**Không cắt:** E1, E2, E3, E4 (ít nhất 1 seed), E5 (ít nhất 1 seed), E6 (hộp GT), báo cáo, slide, demo cơ bản và video dự phòng.

---

## 14. Checklist nộp bài (07/12 sáng)

**Báo cáo:**
- [ ] PDF đặt tên `NhomXX_DeTaiYY.pdf` (theo mẫu của đề), ≤8 trang nội dung, đúng template ACL, `final`, họ tên và MSSV đủ 3 người.
- [ ] Có Limitations, Đóng góp thành viên (kèm tỉ lệ 33.3% đều nhau), Khai báo công cụ AI.
- [ ] Mọi số trong bài khớp `results_final.csv`; hình và bảng đánh số, có chú thích, được nhắc trong bài.
- [ ] Trích dẫn đầy đủ (paper, dataset Kvasir-SEG, SegFormer, SAM, thư viện).

**Mã nguồn:**
- [ ] Repo GitHub công khai hoặc đã mời giảng viên; README có cài đặt, tải dữ liệu, huấn luyện, đánh giá, demo.
- [ ] `requirements.txt` hoặc `environment.yml`; script hoặc notebook tái tạo bảng kết quả chính.
- [ ] Không có dữ liệu hoặc trọng số lớn trong repo; có link tải checkpoint.
- [ ] Log W&B đã chia sẻ với giảng viên.

**Slide và demo:**
- [ ] Slide 10–12 phút (14 slide), đã tập bấm giờ ít nhất một lần.
- [ ] Demo web chạy được; link ghi trong README; video dự phòng; bản chạy local sẵn sàng.

**Người:**
- [ ] Mock vấn đáp đã làm; mỗi người chạy lại được pipeline và sửa nhanh được một đoạn code.

---

## 15. Điểm cần xác nhận (làm ngay trong tuần 1)

- [ ] **Hạn nộp cuối là 07/12 hay 08/12?** Đề ghi 6 tuần với 3 mốc (proposal cuối tuần 1, milestone cuối tuần 3, bản cuối tuần 6); lịch thực tế của lớp có thể khác. Hỏi giảng viên, rồi sửa §9 nếu lệch.
- [ ] Ngày hạn cụ thể của **proposal** và **milestone**.
- [ ] Tên checkpoint SegFormer (`nvidia/mit-b2`) tải được và chạy được trên môi trường train của từng người.
- [ ] GPU và quota thực tế của từng người; kiểm tra thời gian một run thử rồi cập nhật ước lượng ở §5.
- [ ] Giảng viên có yêu cầu thêm về format báo cáo, tên file hay cách nộp demo không.
- [ ] Giấy phép dữ liệu: Kvasir-SEG và ISIC dùng cho học thuật; ghi nguồn và giấy phép trong README.

---

*Gợi ý: khi có thay đổi so với kế hoạch này (đổi mô hình, đổi hạn, cắt thí nghiệm), ghi một dòng vào đầu file kèm ngày và lý do, để cả nhóm cùng bám một bản.*
