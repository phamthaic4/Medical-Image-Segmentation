# Grad-CAM SegFormer — phương pháp, hình và giới hạn

Đã chạy trên Colab CPU FP32 ngày 23/11/2026 từ checkpoint seed 0 đã có, **không train lại**. Có 8 cặp model–ảnh, bốn hình so sánh E3/E4, hai hình control và NPZ bản đồ gốc tại `results/long/gradcam_20261123/`. Script: `scripts/segformer_gradcam.py`. Metadata chứa SHA-256 checkpoint, epoch, phiên bản Torch, gradient, logit score và sai lệch xác suất so với artifact test.

## Phương pháp

Grad-CAM dùng gradient của score đích để tạo bản đồ định vị thô ([Selvaraju et al., ICCV 2017](https://arxiv.org/abs/1610.02391)). Implementation ở đây thích nghi ý tưởng đó cho token không gian SegFormer và đầu ra phân đoạn; không phải trích xuất ma trận self-attention.

Layer đích là LayerNorm cuối stage 4 MiT: `model.m.segformer.stages[-1].layer_norm` trong Transformers 5.14.1. Tensor có dạng `[1,64,512]`, được quy về 512 kênh × 8 × 8. Với logit foreground \(z_{uv}\), score cố định là trung bình trên ROI foreground GT:

\[
s=|G|^{-1}\sum_{(u,v)\in G}z_{uv},\quad
\alpha_k=\frac1{64}\sum_{i=1}^{64}\frac{\partial s}{\partial A_{ik}},\quad
C_i=\mathrm{ReLU}\left(\sum_k\alpha_k A_{ik}\right).
\]

Sau đó nội suy bilinear về 256 × 256, chia max riêng từng bản đồ nếu max > 1e-12; nếu không, giữ bản đồ 0. Ảnh đầu vào bật gradient, model ở `eval`, trọng số đóng băng, không có optimizer/update. Có kiểm tra gradient hữu hạn và xác suất khớp artifact đã lưu.

**Đây là Grad-CAM có điều kiện theo GT ROI.** Nó trả lời vùng đặc trưng nào góp phần dương vào logit foreground trung bình tại các pixel GT, không trả lời đầy đủ tại sao model đưa ra toàn bộ mask dự đoán. Dùng chung GT ROI giúp tránh ROI dự đoán rỗng và giữ mục tiêu giống nhau giữa E3/E4, nhưng cần GT nên chỉ phù hợp phân tích hậu kiểm. Không gọi bản đồ là attention, xác suất, mức tin cậy hoặc chứng cứ nhân quả.

## Chọn ảnh

Seed 0 cố định cho cả E3/E4; không lấy seed tốt nhất. Ba ca minh họa được chọn từ phân tích lỗi, ca tốt chọn bằng Dice trung bình cao nhất qua cả sáu run. Việc chọn sau test phục vụ trình bày, không ước lượng tính đại diện và không dùng để chỉnh mô hình.

| Ca / tên file `case_<id>.png` | E3 Dice | E4 Dice |
|---|---:|---:|
| `cju1dg44i4z3w0801nyz4p6zf` — nhỏ sát mép | 0,05222 | 0,00000 |
| `cju2uzabhs6er0993x3aaf87p` — GT nhiều thùy | 0,51563 | 0,46942 |
| `cju5xjn5mm78b09871spyqhhr` — phản quang | 0,85887 | 0,71743 |
| `cju42dwedlmk60871jbgu4ehi` — ca tốt chung | 0,98674 | 0,97405 |

## Đọc hình và kết quả

Mỗi hình có hai hàng E3/E4; các cột là RGB, GT, mask dự đoán threshold 0,5 và Grad-CAM chồng lên RGB. Màu sáng là giá trị tương đối lớn hơn **trong cùng bản đồ**; do chuẩn hóa riêng, không so độ sáng tuyệt đối giữa model hoặc giữa ảnh. Bản đồ thô 8 × 8 không thể giải thích chính xác ranh giới ở độ phân giải pixel.

Ca phản quang: E3 có vùng CAM rộng quanh phần sáng của tổn thương và cả vùng ngoài GT; E4 có một điểm nóng gọn trong lõi. Tuy vậy, cả hai vẫn thiếu phần trên/phải trong mask. Điểm nóng trên tổn thương không đồng nghĩa mask đầy đủ hoặc phản quang đã được xử lý đúng.

Ca nhỏ sát mép: CAM E3 nổi bật ở nếp gấp lớn phía trên, xa GT hẹp ở mép trái, phù hợp với sự sai lệch vị trí quan sát được nhưng không chứng minh cơ chế nhân quả. **CAM E4 sau ReLU bằng 0** trong ca này; Dice cũng bằng 0. Không tạo màu giả để lấp bản đồ rỗng. Giá trị 0 nghĩa tổng đóng góp dương của phép xấp xỉ Grad-CAM này không vượt ngưỡng, không có nghĩa model không có hoạt động hay không nhìn vào ảnh.

Tên role `multiple_GT_components` trong metadata/hình là nhãn chọn ca ban đầu; kiểm tra mask sau đó cho thấy GT sau resize có một thành phần liên thông với hai thùy. Giữ metadata gốc để truy vết, không dùng tên role làm kết luận đếm thành phần.

Ca tốt: cả hai CAM có đáp ứng trong tổn thương, E4 tập trung hơn ở phần trên/phải trong khi mask vẫn phủ gần hết GT. Ca nhiều thùy: cả hai CAM và dự đoán thiên về thùy trên; thùy dưới bị bỏ sót. Các hình dùng để đối chiếu độ phủ GT và vị trí vùng đáp ứng; không suy luận rằng Grad-CAM kiểm đếm được polyp hay chứng minh encoder đã học một khái niệm giải phẫu.

## Kiểm tra số học và control

Tất cả 8 trường hợp đều có gradient hữu hạn; sai lệch xác suất tối đa với file test nhỏ hơn 1,1 × 10⁻⁶, thấp hơn giới hạn kiểm tra 10⁻⁴. Có 7/8 CAM khác 0. Chỉ có 8 ảnh–model này được chạy gradient, không rerun train hoặc toàn bộ test.

Với ca tốt, đã ngẫu nhiên hóa **chỉ trọng số classifier cuối**, giữ bias, encoder và decoder còn lại, dùng seed 20261123 rồi khôi phục trọng số. E3: mean absolute CAM delta 0,26653, tương quan Pearson 0,18731; E4: 0,04293 và 0,45919. Hình tương ứng là `E3_randomization_control.png` và `E4_randomization_control.png`.

Control cho thấy bản đồ thay đổi khi đổi classifier trong ca kiểm tra; không phải kiểm tra randomization toàn mạng, không chứng minh độ trung thực hay tính đúng về lâm sàng. Lý do cần thận trọng với hình giải thích và kiểm tra phụ thuộc mô hình được thảo luận trong [Adebayo et al., 2018](https://arxiv.org/abs/1810.03292).

## Tái lập

Chạy từ gốc repo trong môi trường Colab đã có Torch/Transformers và checkpoint đáng tin cậy:

```bash
python scripts/segformer_gradcam.py \
  --checkpoints-dir runs/long/test_recovery_20261123 \
  --predictions-root runs/long/final_test_20261123 \
  --selection results/long/gradcam_20261123/selection.json \
  --output runs/long/gradcam_reproduction
```

Thư mục checkpoint chứa `E3_s0.pth`, `E4_s0.pth`; thư mục prediction chứa NPZ đã lưu của các ca. Output phải là thư mục mới. Dùng Colab do stack Transformers bị Windows Application Control chặn native dependency ở máy hiện tại; không vô hiệu hóa bảo vệ Windows.

ZIP đã tải có SHA-256 `33e190d1ad4e3b8312d6966c9d17eb73495c7755ef830420454e79548661df52`, kích thước 6.475.227 byte, đã xác minh trước giải nén. Log có cảnh báo PyTorch khi chuyển scalar CAM sang float; scalar chỉ dùng ghi metadata, không cập nhật trọng số hay thay đổi gradient tính trước đó.

## Chú thích hình đề xuất cho báo cáo

“Grad-CAM của SegFormer-B2 tại stage 4 cho cùng ảnh ở cấu hình pretrained (E3) và scratch (E4), seed 0. Score đích là logit foreground trung bình trong GT ROI. Bản đồ 8 × 8 được nội suy và chuẩn hóa riêng; màu nóng biểu thị đóng góp dương tương đối theo phép xấp xỉ Grad-CAM, không phải xác suất hay self-attention. Các ca được chọn minh họa sau test, không dùng để tinh chỉnh.”
