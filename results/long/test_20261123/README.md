# Test E3/E4 — hoàn tất ngày 23/11/2026

Đã test đủ seed 0/1/2 của E3 và E4 trên 100 ảnh test cố định mỗi seed,
256×256, ngưỡng 0.5, best checkpoint chọn trên validation. Không train/tune lại.

| Thí nghiệm | LR / budget train | Dice test | IoU test | Precision | Recall |
| --- | --- | --- | --- | --- | --- |
| E3 pretrained | 0.0003 / 40 epoch | 0.892351 ± 0.015054 | 0.827609 ± 0.021044 | 0.900288 ± 0.003929 | 0.917480 ± 0.029707 |
| E4 scratch | 0.0001 / 100 epoch | 0.794714 ± 0.015704 | 0.701828 ± 0.020098 | 0.818797 ± 0.013238 | 0.834748 ± 0.010955 |

Mean ± std mẫu qua ba seed; mỗi seed lấy trung bình metric theo ảnh.
Số trên lấy từ **artifact CPU FP32 đã khôi phục và xác minh**, không trộn số GPU.
Lượt test đầu trên Tesla T4 đã hoàn tất nhưng runtime kết thúc trước khi tải
ZIP. [Số GPU gốc](../test_gpu_logged_20261123.json) được giữ từ notebook có log:
E3 Dice 0.892346 ± 0.015059; E4 0.794711 ± 0.015694.
Tái tạo bằng nguyên checkpoint/split/ngưỡng trên CPU vì hết quota GPU;
chênh Dice mean CPU−GPU lần lượt khoảng 0.00000516 và 0.00000288.
Đây là khôi phục bằng chứng, không phải thí nghiệm mới để chọn cấu hình.

- [Kết quả từng run](test.csv); [mean/std E3/E4](results_final.csv).
- [Dice theo kích thước](size_groups.csv): nhỏ <5%, vừa 5–20%, lớn >20% diện tích mask ở 256×256.
- [10 ảnh Dice thấp nhất mỗi seed](worst10_review.csv): 60 dòng; cột loại lỗi/chú thích để trống, cần xem ảnh để phân loại.
- [Provenance và đối chiếu CPU/GPU](provenance.json), [giao thức](protocol.json), [môi trường](environment.txt).
- Mỗi thư mục `E3_s{seed}_test` / `E4_s{seed}_test` có CSV 100 ảnh, summary và hình `figures/predictions.png`.
- CSV dùng chung tại `results/results.csv` hiện có sáu run B. Bảng 2×2 và CSV cuối toàn nhóm còn chờ A/C; `results_final.csv` trong thư mục này chỉ tổng hợp E3/E4.

**Độ trễ trong CSV này đo trên CPU**, có overhead batch đầu, không phải benchmark GPU đã warmup.
Thời gian train lấy từ log gốc: E3 local, E4 Colab T4; lịch train/môi trường khác nhau cần ghi khi so sánh.

Full artifact (600 NPZ, CSV, hình) tại `runs/long/final_test_20261123/`;
ZIP, manifest trọng số và notebook GPU/CPU tại `runs/long/test_recovery_20261123/`
(Git ignored). Đã kiểm tra SHA256 ZIP/checkpoint, CRC, đúng 100 ID test gốc/seed,
epoch checkpoint, số prediction và mean CSV khớp summary.

Lệnh nhập/tổng hợp đã dùng:

```powershell
python tracks/long/import_final_test.py runs/long/test_recovery_20261123/CPU_test_full.zip --sha256 d211f555b7cdf22d94a7607bfb50813bf308c81ac4388cc3ec1d7d1c3a312719 --recovery-manifest runs/long/test_recovery_20261123/manifest.json
python tracks/long/analyze_test.py
```

Các lệnh từ chối ghi đè kết quả đã có. Không chạy lại test chỉ để thay số.
