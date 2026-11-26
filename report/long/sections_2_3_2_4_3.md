# Nháp báo cáo — §2, §3.2 và §4.3

Ngày đối chiếu: 23/11/2026. Các đoạn dưới có thể đưa vào báo cáo; bảng cấu hình phản ánh các run đã thực hiện, không phải cấu hình dự kiến. Kết quả chỉ bao gồm phần SegFormer của B.

## 2. Related Work

### Phân đoạn ảnh và ảnh nội soi

Fully Convolutional Networks đưa bài toán phân đoạn về dự đoán nhãn theo pixel bằng mạng huấn luyện đầu-cuối, đồng thời khai thác trọng số từ mạng phân loại đã học trước ([Long et al., 2015](https://arxiv.org/abs/1411.4038)). Trong ảnh y sinh, U-Net được đề xuất với cấu trúc co–giãn và tăng cường dữ liệu để học phân đoạn từ số lượng ảnh gán nhãn hạn chế ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597)). Hai hướng này tạo cơ sở cho việc so sánh biểu diễn tích chập và biểu diễn Transformer trong dự án.

Kvasir-SEG cung cấp 1.000 ảnh polyp nội soi cùng mặt nạ phân đoạn. Dự án sử dụng dữ liệu này để đánh giá phân đoạn nhị phân polyp/nền, với một phép chia train/validation/test cố định. Kết quả của phép chia riêng này không được coi là trực tiếp tương đương với số liệu của các bài báo sử dụng phép chia hoặc tiền xử lý khác ([Jha et al., 2020, nguồn của tác giả](https://github.com/DebeshJha/Kvasir-SEG)).

### Transformer và tiền huấn luyện

Vision Transformer biểu diễn ảnh bằng chuỗi patch và cho thấy khả năng chuyển giao sau tiền huấn luyện quy mô lớn ([Dosovitskiy et al., 2021](https://arxiv.org/abs/2010.11929)). SegFormer kết hợp encoder Transformer phân cấp, đặc trưng đa tỉ lệ và decoder MLP nhẹ; kiến trúc không cần positional encoding ([Xie et al., 2021](https://arxiv.org/abs/2105.15203)). Dự án chọn SegFormer-B2 để khảo sát hai cách khởi tạo trên cùng kiến trúc: encoder học trước và toàn mạng ngẫu nhiên.

Segment Anything nghiên cứu phân đoạn theo prompt và khả năng chuyển giao zero-shot ([Kirillov et al., 2023](https://arxiv.org/abs/2304.02643)). Đây là hướng liên quan về mô hình nền tảng; các thí nghiệm E3/E4 ở đây là phân đoạn có giám sát, không dùng prompt và không cung cấp kết quả SAM.

### Vị trí của thực nghiệm

Phần B tập trung vào SegFormer pretrained (E3) và scratch (E4), dùng chung split, kích thước ảnh, loss và metric. So sánh hiện có phản ánh các cấu hình thực tế đã chọn qua validation. Do ngân sách epoch và môi trường huấn luyện khác nhau, đây chưa phải phép cô lập hoàn toàn tác động của tiền huấn luyện. Kết luận đầy đủ CNN–Transformer và ma trận kiến trúc × khởi tạo cần kết quả các phần còn lại của nhóm.

## 3.2. SegFormer cho phân đoạn polyp

### Kiến trúc và đầu ra

Implementation dùng `SegformerForSemanticSegmentation`, được bọc tại `tracks/long/models/segformer.py`. Encoder MiT-B2 có bốn stage với độ sâu `[3, 4, 6, 3]`, số chiều đặc trưng `[64, 128, 320, 512]`; decoder có chiều 768. Đầu phân đoạn được cấu hình một kênh (`num_labels=1`). Mạng trả logit; wrapper nội suy bilinear logit về kích thước đầu vào với `align_corners=False`. Xác suất foreground được tính bằng sigmoid khi đánh giá. Hai cấu hình đều có **27.347.393 tham số**.

E3 nạp trọng số encoder từ `nvidia/mit-b2`; decoder phân đoạn được khởi tạo mới. E4 dùng cùng cấu hình kiến trúc nhưng khởi tạo ngẫu nhiên toàn bộ. Vì vậy không mô tả E3 là sử dụng một mô hình phân đoạn polyp đã được huấn luyện sẵn, cũng không mô tả decoder E3 là được nạp sẵn.

### Tiền xử lý và tăng cường dữ liệu

Ảnh được resize về 256 × 256 bằng bilinear, mask bằng nearest-neighbor; mask nguồn được nhị phân hóa ở ngưỡng 127. Ảnh dùng chuẩn hóa ImageNet với mean `(0.485, 0.456, 0.406)` và std `(0.229, 0.224, 0.225)`. Tập train áp dụng augmentation `basic`: lật ngang/dọc với xác suất 0,5 mỗi phép; affine với góc ±30°, scale 0,9–1,1, dịch chuyển ±0,06 và xác suất 0,5; brightness/contrast ±0,2 với xác suất 0,5. Validation/test chỉ tiền xử lý xác định, không augmentation ngẫu nhiên.

### Hàm mất mát

Với logit \(z\), xác suất \(p=\sigma(z)\), mask nhị phân \(g\), loss là:

\[
L=0.5L_{\mathrm{BCEWithLogits}}+0.5L_{\mathrm{Dice}},\qquad
L_{\mathrm{Dice}}=1-\frac{2\sum_jp_jg_j+1}{\sum_jp_j+\sum_jg_j+1}.
\]

BCE được lấy trung bình trên phần tử; Dice mềm tính theo từng ảnh rồi trung bình batch. Hệ số làm trơn bằng 1. Loss được tính bằng mã trainer, không truyền `labels` để lấy loss mặc định của Transformers. Dice loss dùng xác suất liên tục để lan truyền gradient; Dice báo cáo ở §4.3 dùng mask nhị phân.

### Cấu hình đã chạy

| Thuộc tính | E3 pretrained | E4 scratch |
|---|---|---|
| Learning rate được chọn | 0,0003 | 0,0001 |
| Ngân sách epoch tối đa | 40 | 100 |
| Batch size | 4 | 4 |
| Optimizer | AdamW, weight decay 0,0001 | Giống E3 |
| Scheduler | Warmup 3 epoch, cosine | Giống E3 |
| Early stopping | Patience 15 | Patience 15 |
| Seed lặp lại | 0, 1, 2 | 0, 1, 2 |
| Best epoch theo seed 0/1/2 | 24 / 5 / 11 | 78 / 65 / 59 |
| Epoch cuối theo log | 39 / 20 / 26 | 93 / 80 / 74 |
| Môi trường train | Local Windows | Colab T4 |

Chỉ số epoch trên giữ cách đánh số của log, không chuyển thành số epoch đã thực thi. Checkpoint được chọn theo validation Dice. E3 đã thử các LR `0.0001/0.0003/0.0005/0.001`; E4 đã thử `0.001/0.0003/0.0001` ở seed 0, ngân sách 40, rồi mở rộng cấu hình chọn lên ngân sách 100 và ba seed. Grid thực tế đã điều chỉnh so với kế hoạch; không ghi rằng đã chạy LR `0.00003`. Không chọn LR, checkpoint hoặc threshold từ test.

## 4.3. Metric và quy trình đánh giá

### Mask dự đoán và metric theo ảnh

Tại mỗi pixel, \(\hat g=\mathbf1[\sigma(z)\geq0.5]\), còn mask đích được kiểm tra \(g>0.5\). Với TP, FP và FN là số pixel tương ứng trong từng ảnh:

\[
\mathrm{Dice}=\frac{2TP}{2TP+FP+FN},\quad
\mathrm{IoU}=\frac{TP}{TP+FP+FN},\quad
\mathrm{Precision}=\frac{TP}{TP+FP},\quad
\mathrm{Recall}=\frac{TP}{TP+FN}.
\]

Implementation `src/metrics.py` trả 1 khi mẫu số của một metric bằng 0. Cụ thể, dự đoán rỗng có precision bằng 1; nếu GT không rỗng thì recall, Dice và IoU bằng 0. Khi cả dự đoán và GT rỗng, bốn metric bằng 1. Đây là quy ước mã hiện tại, không thay bằng công thức thêm epsilon trong phần báo cáo.

### Tổng hợp và protocol

Metric được tính riêng cho mỗi ảnh rồi lấy trung bình trên 100 ảnh test (macro-average), không gộp TP/FP/FN toàn bộ tập. Với ba seed, báo cáo trung bình và độ lệch chuẩn mẫu (`ddof=1`) của ba kết quả cấp run; độ lệch chuẩn không phải khoảng tin cậy. Split cố định là 800/100/100, seed chia 42, theo ảnh; chưa xác nhận chia độc lập theo bệnh nhân/video. Không suy diễn đây là đánh giá tổng quát hóa liên bệnh nhân hoặc liên trung tâm.

Test dùng checkpoint tốt nhất theo validation, input 256 × 256 và threshold 0,5 cố định, không TTA hay hậu xử lý. GPU đã chạy test lần đầu nhưng phiên Colab mất trước khi tải đủ artifact. Nhóm đã phát lại suy luận CPU FP32 với cùng checkpoint/split/config để phục hồi artifact, không train hoặc tinh chỉnh trên test. Bảng dưới dùng thống nhất bộ CPU có per-image artifact; log GPU được giữ riêng. Chênh lệch Dice trung bình CPU−GPU chỉ khoảng +0,00000516 (E3) và +0,00000288 (E4), không phải hai thí nghiệm độc lập.

| Thí nghiệm | Dice ↑ | IoU ↑ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|
| E3 | 0,89235 ± 0,01505 | 0,82761 ± 0,02104 | 0,90029 ± 0,00393 | 0,91748 ± 0,02971 |
| E4 | 0,79471 ± 0,01570 | 0,70183 ± 0,02010 | 0,81880 ± 0,01324 | 0,83475 ± 0,01095 |

Thời gian suy luận CPU trong artifact đo forward rồi chia batch size, bao gồm batch đầu và không có benchmark warmup riêng. Không dùng số này để kết luận tốc độ GPU, thời gian thực hoặc ưu thế tốc độ giữa kiến trúc.

### Phân tích bổ sung

Kích thước foreground được xác định từ diện tích GT sau resize: nhỏ <5%, vừa từ 5% đến 20%, lớn >20%. Đây là tỷ lệ diện tích ảnh, không phải kích thước polyp theo mm. Phân tích worst-10 và Grad-CAM là hậu kiểm mô tả trên test; không dùng chúng để sửa cấu hình rồi tái báo cáo cùng test như một đánh giá độc lập.

## Ghi chú tích hợp và nguồn số liệu

- Kiến trúc/loss: `tracks/long/models/segformer.py`, `tracks/long/train.py`; metric: `src/metrics.py`.
- Bảng test: `results/long/test_20261123/results_final.csv`, `test.csv`, `provenance.json`.
- Phân tích lỗi: [error_analysis.md](error_analysis.md). Giải thích mô hình: [gradcam.md](gradcam.md).
- E4 phải chạy Colab trong môi trường hiện tại do Windows Application Control chặn dependency native khi import stack Transformers; không thay đổi chính sách bảo mật để chạy local. CPU replay cũng thực hiện trên Colab.
- Chưa có bảng CNN hoặc SAM được xác minh trong tài liệu này. Khi ghép báo cáo cần thống nhất protocol, bổ sung kết quả A/C và định dạng trích dẫn theo template nhóm.
