# E4 scratch — kết quả validation ngày 23/11/2026

Chạy trên Google Colab / Tesla T4 vì Windows Application Control trên máy local
chặn DLL khi import SegFormer qua sklearn (`_cython_blas`, trước đó torchaudio).
Đây là giới hạn môi trường local hiện tại. Chi tiết ở
[README của Long](../../../tracks/long/README.md#e4-hoàn-tất-trên-colab--23112026).

Tìm LR 0.001/0.0003/0.0001 trong 40 epoch seed 0; chọn 0.0001, train độc lập
seed 0/1/2 tối đa 100 epoch, patience 15. BCE+Dice, basic augmentation, batch 4,
ảnh 256×256, warmup 3, cosine, AMP. Môi trường ở [environment.txt](environment.txt).

| Seed | Best epoch | Last epoch | Dice | IoU |
| --- | ---: | ---: | ---: | ---: |
| 0 | 78 | 93 | 0.790766 | 0.695866 |
| 1 | 65 | 80 | 0.787789 | 0.691998 |
| 2 | 59 | 74 | 0.774522 | 0.671172 |

Dice **0.784359 ± 0.008648**, IoU **0.686345 ± 0.013282** (mean ± std mẫu qua seed).
Đây là validation 100 ảnh/seed, metric macro từng ảnh, ngưỡng 0.5. **Chưa test.**
Sai khác rất nhỏ giữa metric trong trainer và evaluator được giữ nguyên trong
log nguồn; bảng này lấy evaluator trên best checkpoint.

- [Bảng tổng hợp](validation.csv), [nguồn và checksum](provenance.json).
- [Seed 0 overlay](seed_0/figures/predictions.png), [learning curve](seed_0/figures/curves.png).
- [Seed 1 overlay](seed_1/figures/predictions.png), [learning curve](seed_1/figures/curves.png).
- [Seed 2 overlay](seed_2/figures/predictions.png), [learning curve](seed_2/figures/curves.png).

Full checkpoint/log/predictions và notebook có output đã lưu local tại
`runs/long/colab_e4_20261123/` (Git ignored). Đã xác minh 6 run hoàn tất,
12 checkpoint, 300 hàng validation đúng split gốc, SHA256 gói tải và best checkpoint,
CRC file giải nén; trung bình CSV từng ảnh khớp summary. Không load model lại trên Windows.
