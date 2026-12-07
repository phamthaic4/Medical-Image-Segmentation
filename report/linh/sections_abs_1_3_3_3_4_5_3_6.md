# Nháp Báo cáo cuối (phần Thành viên C — Linh)

Phạm vi theo phân công §10.4 (`KeHoach_BTL_PhanDoanAnhYTe_Final.md`, ~2,4 trang ACL hai cột):
- **Abstract** (150–250 từ)
- **§1.** Introduction
- **§3.3.** Hàm loss · **§3.4.** SAM zero-shot với prompt
- **§5.3.** Phân tích Loss (E5), Augmentation (E7) và SAM (E6)
- **§6.** Conclusion
- BibTeX bổ sung (Milletari 2016) — các khoá khác đã có trong `report/thai/sections_3_1_4_5_1.md`

Mọi số liệu lấy từ `results/c_track/tables.md` (sinh bởi `scripts/summarize_c.py`), `results/a_track/tables.md`, `results/sam/summary_E6.csv` và các file `per_image.csv` trong `results/c_track/test/`. Số theo nhóm kích thước polyp và số ảnh thắng/thua được tính lại từ `per_image.csv` (trung bình 3 seed cho mỗi ảnh).

---

## Abstract

Phân đoạn polyp trên ảnh nội soi đại tràng giúp bác sĩ không bỏ sót tổn thương tiền ung thư. Chúng tôi so sánh có kiểm soát bốn mô hình trên Kvasir-SEG (1.000 ảnh, chia 800/100/100): U-Net tự cài và U-Net-ResNet34 (CNN), SegFormer-B2 (Transformer), mỗi loại huấn luyện từ đầu và từ trọng số ImageNet. Mọi cấu hình dùng chung một vòng lặp huấn luyện, cùng độ phân giải 256×256, chọn learning rate trên tập validation và báo cáo trung bình ± độ lệch chuẩn qua 3 seed trên tập test, chỉ đánh giá một lần. Pretraining là yếu tố quyết định: U-Net-R34 đạt Dice 0,898 và SegFormer-B2 pretrained đạt 0,892, trong khi bản train từ đầu đạt 0,862 (U-Net) và 0,795 (SegFormer). Thí nghiệm hàm loss cho thấy Dice tổng gần như không đổi (0,887–0,901) nhưng cân bằng Precision/Recall thay đổi rõ: Tversky (α = 0,3, β = 0,7) đẩy Recall lên 0,942, còn Focal đẩy Precision lên 0,939. Ba mức augmentation cho Dice test chênh nhau dưới 0,01, nhỏ hơn dao động giữa các seed. Cuối cùng, SAM ViT-B zero-shot với hộp bao lấy từ ground truth đạt Dice 0,916, nhưng giảm còn 0,873 khi hộp lệch ±10% và 0,576 khi chỉ có một điểm. Vì prompt lấy từ nhãn thật, đây là cận trên lạc quan, không phải kết quả ngang hàng với các mô hình có giám sát. Mã nguồn, cấu hình và demo web được công bố kèm báo cáo.

*(≈ 230 từ)*

---

## 1. Introduction

Ung thư đại trực tràng là một trong những loại ung thư phổ biến nhất, và phần lớn ca bắt đầu từ polyp lành tính phát triển trong nhiều năm. Nội soi đại tràng phát hiện và cắt bỏ polyp sớm, nhưng tỉ lệ bỏ sót polyp vẫn đáng kể, nhất là polyp nhỏ, phẳng hoặc nằm cạnh vùng phản quang. Một hệ thống tự động khoanh vùng polyp có thể đóng vai trò "cặp mắt thứ hai" cho bác sĩ.

**Bài toán.** Đầu vào là một ảnh nội soi RGB; đầu ra là mask nhị phân cùng kích thước, mỗi pixel là polyp (1) hoặc nền (0). Mô hình xuất logits `1×H×W`; qua sigmoid và ngưỡng τ = 0,5 ta được mask. Chất lượng được đo bằng Dice và IoU tính theo từng ảnh rồi lấy trung bình, vì nền chiếm phần lớn ảnh nên pixel accuracy không phản ánh đúng chất lượng (§4.3).

**Câu hỏi nghiên cứu.**
1. *Kiến trúc hay pretraining quan trọng hơn?* Bảng 2×2: CNN (U-Net) so với Transformer (SegFormer), train từ đầu so với khởi tạo ImageNet.
2. *Hàm loss ảnh hưởng thế nào*, đặc biệt với polyp nhỏ? So sánh BCE+Dice, Dice, Focal và Tversky trên cùng U-Net-R34.
3. *Augmentation mạnh có giúp* trên tập dữ liệu chỉ 800 ảnh huấn luyện?
4. *Mô hình nền tảng SAM*, không huấn luyện thêm, làm được tới đâu khi có prompt, và kết quả nhạy thế nào với chất lượng prompt?

**Đóng góp.**
- Một giao thức so sánh có kiểm soát: một vòng lặp huấn luyện chung, cấu hình kế thừa (mỗi thí nghiệm chỉ đổi một yếu tố), chọn LR trên validation, 3 seed, test đánh giá một lần.
- Phân tích hàm loss theo Precision/Recall và theo ba nhóm kích thước polyp, thay vì chỉ một con số Dice.
- Đánh giá SAM zero-shot với ba loại prompt (hộp chuẩn, hộp nhiễu, điểm), nêu rõ giới hạn "cận trên lạc quan".
- Demo web (Next.js + FastAPI) để chạy thử các mô hình trên ảnh mới.

---

## 3.3. Hàm loss (`src/losses.py`)

Ký hiệu cho một ảnh: `p_i ∈ [0, 1]` là xác suất polyp tại pixel i (sigmoid của logits), `g_i ∈ {0, 1}` là nhãn thật. Đặt TP = Σ p·g, FP = Σ p·(1 − g), FN = Σ (1 − p)·g (phiên bản "mềm" trên xác suất, nên khả vi).

- **BCE** (`BCEWithLogitsLoss`): trung bình trên pixel của −[g·log p + (1 − g)·log(1 − p)]. Tính trực tiếp từ logits bằng thủ thuật log-sum-exp nên không tràn số khi p ≈ 0 hoặc 1. Nhược điểm: mỗi pixel đóng góp như nhau, nên khi polyp chỉ chiếm vài phần trăm ảnh, gradient bị nền lấn át.
- **Dice loss** \citep{milletari2016vnet}: L = 1 − (2·TP + ε) / (Σp + Σg + ε), ε = 1. Loss đo độ chồng lấp nên không phụ thuộc tỉ lệ nền/polyp. Chúng tôi tính **theo từng ảnh** rồi lấy trung bình batch, khớp với cách tính metric, để polyp nhỏ không bị polyp lớn cùng batch lấn át.
- **Focal loss** \citep{lin2017focal}: FL = −α_t·(1 − p_t)^γ·log p_t, với p_t là xác suất của nhãn đúng, γ = 2, α = 0,25. Hệ số (1 − p_t)^γ làm pixel dễ (p_t ≈ 1, đa số là nền) gần như không đóng góp, dồn loss vào pixel khó ở biên polyp.
- **Tversky loss** \citep{salehi2017tversky}: L = 1 − (TP + ε) / (TP + α·FP + β·FN + ε), α = 0,3, β = 0,7. Khi α = β = 0,5 thì Tversky trùng Dice. Chọn β > α nghĩa là **bỏ sót (FN) bị phạt nặng hơn tô nhầm (FP)**, nhằm tăng Recall — điều mong muốn khi bỏ sót polyp nguy hiểm hơn báo động giả.
- **BCE+Dice** (mốc mặc định của nhóm): 0,5·BCE + 0,5·Dice. BCE cho gradient ổn định từng pixel, Dice tối ưu trực tiếp độ chồng lấp.

Mọi loss nhận logits chưa qua sigmoid và ép về float32 trước khi tính, để an toàn khi huấn luyện bằng mixed precision (fp16 dễ tràn ở log và sigmoid). Phần tự cài: toàn bộ năm loss và lớp kết hợp `ComboLoss`; được kiểm thử trong `tests/test_losses.py` (ví dụ: Tversky với α = β = 0,5 bằng Dice; loss gần 0 khi dự đoán đúng hoàn toàn).

**Vòng lặp huấn luyện chung (`src/train.py`).** AdamW (weight decay 1e-4), LR tăng tuyến tính 3 epoch đầu rồi giảm theo cosine, cập nhật mỗi bước. Mixed precision (autocast fp16 + `GradScaler`: nhân loss với một hệ số lớn để gradient fp16 không bị làm tròn về 0, rồi chia lại trước khi cập nhật và bỏ qua bước có inf/nan). Tối đa 100 epoch, batch 16, dừng sớm khi val Dice không tăng sau 15 epoch; giữ checkpoint có val Dice cao nhất và chỉ checkpoint này được đánh giá trên test, một lần. Mỗi cấu hình YAML kế thừa `configs/base.yaml` và chỉ ghi phần khác, nên E5 khác mốc E2 đúng một yếu tố là hàm loss.

---

## 3.4. SAM zero-shot với prompt (`src/sam_eval.py`)

SAM \citep{kirillov2023sam} gồm ba phần: (1) **image encoder** ViT-B (pretrain kiểu MAE) biến ảnh 1024×1024 thành embedding 64×64×256 — phần nặng nhất; (2) **prompt encoder** mã hoá điểm hoặc hộp (hộp = hai điểm góc) bằng positional encoding cộng embedding học được; (3) **mask decoder** nhẹ, dùng transformer hai chiều giữa token prompt và embedding ảnh, xuất mask 256×256 cùng điểm IoU dự đoán, rồi phóng về kích thước ảnh gốc. Chúng tôi dùng `facebook/sam-vit-base` qua Hugging Face Transformers, **không fine-tune**.

**Tạo prompt từ mask thật.** Mask được tách thành các thành phần liên thông (8 láng giềng, bỏ vùng < 0,1% ảnh); mỗi thành phần một prompt, mask cuối là hợp các mask SAM trả về. Ba loại prompt:
- **Hộp GT:** hộp bao sát từng thành phần.
- **Hộp nhiễu:** dịch tâm và co giãn mỗi chiều ngẫu nhiên trong ±10% kích thước hộp, mô phỏng người dùng vẽ hộp không chuẩn; chạy 3 seed nhiễu.
- **Điểm:** một điểm dương tại vị trí xa biên nhất (cực đại của distance transform). Không dùng trọng tâm vì với polyp hình chữ C, trọng tâm có thể rơi ra ngoài polyp.

SAM chạy trên ảnh gốc với `multimask_output=False`; mask dự đoán và mask thật cùng được đưa về 256×256 bằng nearest để tính metric giống hệt các mô hình khác. Image encoder chạy một lần mỗi ảnh và embedding được dùng lại cho mọi prompt, nên năm biến thể chỉ tốn gần bằng một lần chạy.

**Giới hạn cần nêu rõ.** Prompt được sinh từ ground truth, tức SAM được "cho biết" polyp nằm ở đâu. Kết quả vì vậy là **cận trên lạc quan** của SAM và không so sánh ngang hàng với U-Net/SegFormer, vốn chỉ nhìn ảnh.

---

## 5.3. Phân tích Loss, Augmentation và SAM

**Bảng 5 — E5: hàm loss** (U-Net-R34, LR 1e-4, aug basic, test 100 ảnh, mean ± std qua 3 seed). Nhỏ/vừa/lớn = polyp chiếm < 5% / 5–20% / ≥ 20% diện tích ảnh (18/57/25 ảnh).

| Loss | Test Dice | Recall | Precision | Dice nhỏ | Dice vừa | Dice lớn | Epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BCE+Dice (E2) | 0,898 ± 0,015 | 0,932 | 0,893 | 0,858 | 0,903 | **0,914** | 48 |
| Dice | 0,887 ± 0,013 | 0,915 | 0,892 | 0,856 | 0,896 | 0,891 | 42 |
| Focal (γ=2, α=0,25) | 0,896 ± 0,007 | 0,884 | **0,939** | 0,849 | **0,913** | 0,893 | 72 |
| Tversky (α=0,3, β=0,7) | **0,901 ± 0,007** | **0,942** | 0,889 | **0,878** | 0,905 | 0,908 | 85 |

*Nhận xét.*
1. **Dice tổng gần như không phân biệt được các loss.** Khoảng chênh 0,887–0,901 nằm trong 1–2 độ lệch chuẩn giữa seed. So từng ảnh (trung bình 3 seed), Tversky chỉ hơn BCE+Dice ở 53/100 ảnh, chênh trung bình +0,003.
2. **Khác biệt thật nằm ở cân bằng Precision/Recall, và đúng như lý thuyết.** Tversky phạt FN gấp 7/3 lần FP nên có Recall cao nhất (0,942). Focal với α = 0,25 giảm trọng số lớp polyp nên mô hình "thận trọng": Precision cao nhất (0,939) nhưng Recall thấp nhất (0,884). Trong bối cảnh sàng lọc, bỏ sót polyp tốn kém hơn báo nhầm, nên Tversky là lựa chọn hợp lý nếu chấp nhận Precision giảm nhẹ.
3. **Polyp nhỏ:** Tversky đạt 0,878, cao hơn mốc 0,858, nhưng chỉ có 18 ảnh và std 0,035, nên chỉ nói được là *có xu hướng* tốt hơn.
4. **Dice loss thuần kém ổn định nhất:** gradient của Dice phụ thuộc tỉ lệ vùng dự đoán/vùng thật nên dao động mạnh; một seed đạt val tốt nhất ở epoch 10 rồi dừng sớm. Thêm BCE (mốc E2) cho gradient từng pixel ổn định hơn.
5. **Chi phí:** Tversky cần trung bình 85 epoch để hội tụ, gần gấp đôi BCE+Dice (48).

**Bảng 6 — E7: augmentation** (U-Net-R34 + BCE+Dice, seed 0).

| Augmentation | Val Dice | Test Dice | Test IoU | Epoch |
| --- | --- | --- | --- | --- |
| none (chỉ resize) | 0,875 | **0,885** | **0,825** | 46 |
| basic (lật, xoay ±30°, co giãn, sáng/tương phản) | **0,897** | 0,884 | 0,819 | 41 |
| strong (basic + làm mờ Gauss hoặc nhiễu Gauss) | 0,889 | 0,878 | 0,808 | 30 |

*Nhận xét.* Ba mức chênh nhau tối đa 0,007 Dice test, nhỏ hơn dao động giữa các seed của E2 (std 0,015), và chỉ có 1 seed, nên **không kết luận được** mức nào tốt hơn trên test. Trên validation, `basic` cao nhất (0,897 so với 0,875 của `none`), phù hợp với việc chọn `basic` làm mặc định. Với `strong`, làm mờ và nhiễu làm biên polyp vốn đã mờ càng khó phân biệt, val Dice dao động và chạm ngưỡng dừng sớm ở epoch 30. Chúng tôi giữ patience 15 cho mọi cấu hình để thí nghiệm chỉ khác một yếu tố.

**Bảng 7 — E6: SAM ViT-B zero-shot** (100 ảnh test; prompt lấy từ ground truth).

| Prompt | Dice | Precision | Recall | Dice nhỏ / vừa / lớn |
| --- | --- | --- | --- | --- |
| Hộp GT | **0,916** | 0,967 | 0,876 | 0,936 / 0,923 / 0,884 |
| Hộp nhiễu ±10% (3 seed) | 0,873 ± 0,014 | 0,949 | 0,825 | 0,934 / 0,897 / 0,775 |
| Một điểm | 0,576 | 0,883 | 0,602 | 0,491 / 0,593 / 0,596 |
| *U-Net-R34 (E2), không prompt* | 0,898 ± 0,015 | 0,893 | 0,932 | 0,858 / 0,903 / 0,914 |

*Nhận xét.*
1. **Prompt càng kém, Dice càng giảm:** hộp → hộp nhiễu giảm 0,04; hộp → điểm giảm 0,34. Ngay cả khi có hộp chuẩn, SAM chỉ hơn U-Net-R34 có giám sát 0,018 — dù SAM đã được cho biết vị trí polyp.
2. **SAM có Precision cao nhưng Recall thấp** (0,967 / 0,876 với hộp): SAM bám theo biên rõ nhất bên trong hộp và thường bỏ phần polyp có biên mờ. Ngược lại, U-Net-R34 có Recall cao hơn Precision.
3. **Một điểm cho kết quả hai cực:** 38 ảnh Dice > 0,85 nhưng 26 ảnh Dice < 0,1. Một điểm không cho biết đối tượng lớn đến đâu, nên SAM thường chỉ chọn một thuỳ polyp hoặc một vùng phản quang.
4. **Polyp lớn là điểm yếu của SAM**, ngược với CNN: hộp của polyp lớn gần bằng cả khung hình nên gần như không còn thông tin vị trí; với hộp nhiễu, Dice nhóm lớn giảm còn 0,775. Ca tệ nhất là polyp chiếm 76% ảnh. Bật `multimask_output` và chọn mask có điểm IoU dự đoán cao nhất còn tệ hơn, nên lỗi đến từ prompt mơ hồ chứ không phải tuỳ chọn này.
5. **Khác miền:** SAM học trên ảnh tự nhiên, trong khi ảnh nội soi có biên mờ và vùng phản quang trắng; đây là lý do fine-tune (ví dụ chỉ mask decoder) là hướng mở rộng tự nhiên.

---

## 6. Conclusion

Trên Kvasir-SEG, **pretraining quan trọng hơn kiến trúc**: U-Net-R34 (0,898) và SegFormer-B2 pretrained (0,892) gần ngang nhau, trong khi bỏ pretraining làm SegFormer giảm 0,10 Dice so với 0,036 ở U-Net. **Hàm loss không đổi được Dice tổng** nhưng điều khiển được cân bằng sai số: Tversky tăng Recall lên 0,942 (phù hợp sàng lọc), Focal tăng Precision lên 0,939. **Augmentation** ba mức cho khác biệt trên test nhỏ hơn nhiễu giữa seed. **SAM zero-shot** chỉ cạnh tranh khi được cho hộp gần chuẩn và tụt mạnh khi prompt kém chính xác, nên chưa thể thay mô hình chuyên biệt nếu không có người vẽ prompt.

Hướng phát triển: (1) kiểm định chéo miền trên tập khác (CVC-ClinicDB, ISIC); (2) dùng mô hình có giám sát sinh hộp làm prompt cho SAM (pipeline hai bước) và fine-tune mask decoder; (3) huấn luyện ở độ phân giải cao hơn 256×256 cho polyp nhỏ; (4) chia dữ liệu theo bệnh nhân khi có thông tin, để tránh rò rỉ giữa train và test.

---

## BibTeX bổ sung (ghép vào `custom.bib`)

```bibtex
@inproceedings{milletari2016vnet,
  title     = {V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation},
  author    = {Milletari, Fausto and Navab, Nassir and Ahmadi, Seyed-Ahmad},
  booktitle = {2016 Fourth International Conference on 3D Vision (3DV)},
  pages     = {565--571},
  year      = {2016}
}
```

Các khoá `lin2017focal`, `salehi2017tversky`, `kirillov2023sam`, `jha2020kvasirseg` đã có trong `report/thai/sections_3_1_4_5_1.md`.
