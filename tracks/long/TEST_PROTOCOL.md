# Giao thức test E3/E4 — 23/11/2026

Long yêu cầu chạy test cả hai thí nghiệm sau khi hoàn tất lựa chọn trên validation.

- E3: SegFormer-B2 pretrained, LR đỉnh 0.0003, budget 40 epoch,
  best checkpoint seed 0/1/2 tại epoch 24/5/11.
- E4: SegFormer-B2 scratch, LR đỉnh 0.0001, budget 100 epoch,
  best checkpoint seed 0/1/2 tại epoch 78/65/59.
- Split test cố định: 100 ID trong `data/splits/splits.csv`; ảnh 256×256,
  ngưỡng 0.5, metric theo ảnh rồi lấy mean; báo cáo mean ± std mẫu qua 3 seed.
- Chỉ evaluate, không train lại, đổi LR/ngưỡng hoặc chọn lại checkpoint từ test.
- Chạy evaluator hiện có trên cùng Colab Tesla T4 vì Windows local chặn DLL.
  E3 upload bản chỉ có `model`, `config`, `epoch` lấy nguyên từ checkpoint gốc;
  manifest ghi SHA256 checkpoint gốc và bản suy luận. Không đổi giá trị tensor.
- Lưu CSV từng ảnh, summary có hash, prediction NPZ và hình; xác minh đủ 100 ID
  đúng split cho mỗi lượt và đối chiếu mean CSV với summary trước khi tổng hợp.

Lịch E3/E4 và môi trường train khác nhau phải được công bố khi so sánh.
Test cùng môi trường không loại bỏ sai khác trong quá trình train.

## Sự cố lưu artifact sau lượt test GPU

Lượt test đầu đã hoàn tất 6 checkpoint trên Tesla T4; số tổng hợp được giữ
trong `results/long/test_gpu_logged_20261123.json` và notebook đã tải local.
Runtime cũ kết thúc trước khi tải được ZIP CSV/hình/NPZ; khi kết nối lại Colab
báo hết quota GPU và không còn phiên hoạt động. Đã tái tạo và xác minh artifact trên CPU
bằng nguyên checkpoint, split và threshold đã khóa, không train hoặc tune lại.
Đây là ngoại lệ chạy lại để khôi phục bằng chứng, phải ghi rõ; không trình bày
như một lượt test độc lập hay dùng để chọn cấu hình. CPU dùng FP32 (AMP tắt),
có thể chênh nhỏ so với CUDA AMP; độ trễ CPU không đại diện cho GPU.
