# Proposal (bản nháp ghép) — So sánh CNN và Transformer cho phân đoạn polyp nội soi trên Kvasir-SEG

> **Ghi chú cho nhóm (xóa trước khi nộp).** Bản này do C ghép theo §10.2 của kế hoạch, giới hạn ≤ 2 trang ACL.
> - Mục **[C]** là phần C viết, đã hoàn chỉnh.
> - Mục **[A]** và **[B]** là bản nháp C soạn sẵn từ kế hoạch. A và B sửa lại theo ý mình, rồi B chép toàn bộ vào template ACL (XeLaTeX).
> - Các chỗ `<...>` cần điền: tên thành viên, mã lớp, link repo, link W&B.
> - Hạn nộp: **22/11/2026**.

**Nhóm:** A: `<họ tên>` · B: `<họ tên>` · C: `<họ tên>` — Lớp `<mã lớp>` — Repo: `<link GitHub>` — W&B: `btl-medseg`

---

## 1. Bài toán **[B]**

Phân đoạn polyp trong ảnh nội soi đại tràng ở mức điểm ảnh. **Đầu vào:** một ảnh nội soi RGB. **Đầu ra:** một mask nhị phân cùng kích thước, đánh dấu pixel thuộc polyp. Tự động khoanh vùng polyp giúp bác sĩ phát hiện và đo tổn thương nhanh hơn, nhưng khó vì polyp có kích thước, hình dạng và màu sắc rất đa dạng, biên thường mờ, ảnh có phản quang.

**Câu hỏi nghiên cứu:** encoder–decoder CNN và mô hình dựa trên Transformer khác nhau thế nào **khi có và khi không có pretrain**? Nhóm trả lời bằng một bảng 2×2 `{U-Net, SegFormer} × {train từ đầu, pretrained ImageNet}`, rồi mở rộng sang ảnh hưởng của hàm loss, augmentation và khả năng zero-shot của SAM.

## 2. Dữ liệu **[A]**

- **Kvasir-SEG** (Jha et al., 2020): 1000 ảnh polyp kèm mask do chuyên gia vẽ, kích thước không đồng nhất (khoảng 332×487 đến 1920×1072).
- **Chia tập** ngẫu nhiên theo ảnh: train/val/test = 800/100/100 (seed 42), lưu cố định trong `splits.csv`, cả nhóm dùng chung. Hạn chế: bộ dữ liệu không có ID bệnh nhân nên không chia được theo bệnh nhân.
- **Tiền xử lý:** resize về 256×256 (ảnh bilinear, mask nearest), nhị phân hóa mask, chuẩn hóa theo ImageNet.
- **Augmentation** chỉ áp cho tập train, 3 mức: `none`, `basic` (lật, xoay/dịch/scale nhẹ, độ sáng/tương phản) và `strong` (`basic` + blur/nhiễu).
- *Tùy chọn:* ISIC 2018 Task 1 (tổn thương da) để kiểm chứng kết luận trên miền khác, nếu kịp tiến độ.

## 3. Mô hình **[A: M1, M2] [B: M3, M4]**

| Mã | Mô hình | Khởi tạo | Ghi chú |
| --- | --- | --- | --- |
| M1 | U-Net (Ronneberger et al., 2015) | từ đầu | **nhóm tự cài** |
| M2 | U-Net, encoder ResNet34 | ImageNet | thư viện `segmentation-models-pytorch` |
| M3 | SegFormer-B2 (Xie et al., 2021) | ImageNet (MiT-B2) | Hugging Face `transformers` |
| M4 | SegFormer-B2 | từ đầu | cùng kiến trúc với M3 |

M2 và M3 có số tham số gần nhau (~24M và ~27M), nên so sánh CNN và Transformer khi cùng được pretrain là công bằng.

## 4. Hàm loss, augmentation và SAM zero-shot **[C]**

**Hàm loss (E5).** Các mô hình M1–M4 cùng dùng một loss mặc định là `0.5·BCE + 0.5·Dice`. Lý do: BCE tính độc lập từng pixel nên cho gradient ổn định, còn Dice đo độ chồng lấp trên cả ảnh nên bù cho mất cân bằng nền/polyp. Trên M2, với learning rate tốt nhất của E2, nhóm thay loss mặc định bằng từng loss đơn sau và chạy mỗi loss 3 seed:

- **Dice loss:** $1 - \frac{2\sum p\,g + 1}{\sum p + \sum g + 1}$. Tối ưu trực tiếp độ chồng lấp, ít bị ảnh hưởng bởi tỉ lệ nền.
- **Focal loss** (Lin et al., 2017), $\gamma = 2$, $\alpha = 0.25$. Giảm trọng số pixel dễ (phần lớn là nền) và dồn gradient vào pixel khó ở biên polyp.
- **Tversky loss** (Salehi et al., 2017), $1 - \frac{TP}{TP + 0.3\,FP + 0.7\,FN}$. Phạt bỏ sót (FN) nặng hơn báo nhầm (FP). Nhóm kỳ vọng Recall tăng, nhất là với polyp nhỏ (< 5% diện tích ảnh).

Nhóm so sánh Dice, Recall và Precision trên toàn tập test và trên nhóm polyp nhỏ. Dice và Tversky được tính theo từng ảnh rồi lấy trung bình, để polyp nhỏ không bị polyp lớn trong cùng batch lấn át.

**Augmentation (E7).** Trên M2, giữ loss mặc định, nhóm so sánh ba mức `none`, `basic` (lấy từ E2) và `strong` để đo augmentation giúp bao nhiêu khi chỉ có 800 ảnh train.

**SAM zero-shot (E6).** Dùng SAM ViT-B (Kirillov et al., 2023), không fine-tune, trên 100 ảnh test, với ba loại prompt:

1. **Hộp bao từ mask thật:** mỗi vùng polyp liên thông một hộp.
2. **Hộp có nhiễu:** dịch hoặc giãn ngẫu nhiên khoảng 10% kích thước hộp.
3. **Một điểm dương:** điểm nằm sâu nhất trong mỗi vùng polyp.

Vì prompt được lấy từ mask thật, kết quả là **cận trên lạc quan** của SAM. Nhóm dùng nó để phân tích khoảng cách miền (ảnh tự nhiên so với ảnh nội soi) và độ nhạy với chất lượng prompt, không coi là đối thủ ngang hàng với M1–M4. Mask của SAM được đưa về 256×256 (nearest) để tính điểm giống các mô hình khác.

## 5. Huấn luyện và đánh giá **[B]**

- **Huấn luyện:** AdamW (weight decay 1e-4), cosine có 3 epoch warmup, tối đa 100 epoch, dừng sớm sau 15 epoch không cải thiện theo val Dice, mixed precision. Các cài đặt này dùng chung cho mọi mô hình. Learning rate được chọn riêng cho từng cấu hình trong 3 giá trị, chạy 40 epoch và chọn **trên tập val**.
- **Đánh giá:** Dice và IoU (bắt buộc), thêm Precision và Recall. Mọi metric tính theo từng ảnh ở 256×256 rồi lấy trung bình. Báo cáo **mean ± std qua 3 seed**.
- **Tập test** chỉ chạy **một lần** cho mỗi checkpoint cuối, được chọn theo val. Ngoài ra nhóm phân tích lỗi theo nhóm kích thước polyp (nhỏ / vừa / lớn) và đo chi phí (số tham số, phút mỗi run, ms mỗi ảnh).

## 6. Phân công và lịch **[C]**

| | A — CNN & Backend | B — Transformer & Đánh giá | C — Loss, SAM & Training loop |
| --- | --- | --- | --- |
| Code | `dataset.py`, `transforms.py`, U-Net, U-Net-R34, API FastAPI | `metrics.py`, SegFormer, `evaluate.py`, trực quan hóa, giao diện web lõi | `train.py`, `losses.py`, `sam_eval.py`, phần so sánh trên web |
| Thí nghiệm | E1, E2 (12 run) | E3, E4 (12 run) | E5, E7 (11 run) + E6 (SAM) |

**Lịch:**
- **Tuần 1 (18–23/11):** nền tảng code, nộp proposal.
- **Tuần 2 (24–30/11):** baseline E1–E3 và E6, nộp milestone 30/11.
- **Tuần 3 (01–07/12):** E4, E5, E7, phân tích, báo cáo cuối, demo web (Next.js + FastAPI), nộp 07/12.

## Tài liệu tham khảo

- Jha, D. et al. 2020. *Kvasir-SEG: A Segmented Polyp Dataset.* MMM 2020.
- Ronneberger, O., Fischer, P., Brox, T. 2015. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- He, K. et al. 2016. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- Xie, E. et al. 2021. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS 2021.
- Lin, T.-Y. et al. 2017. *Focal Loss for Dense Object Detection.* ICCV 2017.
- Salehi, S. S. M., Erdogmus, D., Gholipour, A. 2017. *Tversky Loss Function for Image Segmentation Using 3D Fully Convolutional Deep Networks.* MLMI 2017.
- Milletari, F., Navab, N., Ahmadi, S.-A. 2016. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* 3DV 2016. (Dice loss)
- Kirillov, A. et al. 2023. *Segment Anything.* ICCV 2023.
- Codella, N. et al. 2019. *Skin Lesion Analysis Toward Melanoma Detection 2018 (ISIC).* arXiv:1902.03368. *(nếu dùng ISIC)*
