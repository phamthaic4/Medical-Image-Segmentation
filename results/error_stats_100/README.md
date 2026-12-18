# Thống kê lỗi trên 100 ảnh test — 4 mô hình chính × 3 seed

Sinh tự động bởi `scripts/error_stats_100.py` (không train, không infer lại; đọc `per_image.csv` chính thức).
Mẫu số là **toàn bộ 100 ảnh test**, khác bản worst-10 (25 ảnh lỗi) nên các con số dưới đây là **tỷ lệ**.

Quy ước: **lỗi** = Dice < 0,80; **hỏng** = Dice < 0,10. Loại lỗi dùng FN = 1 − R và
FP = R(1 − P)/P (theo diện tích GT); FP > 2·FN → thừa vùng, FN > 2·FP → thiếu vùng, còn lại lẫn lộn.

## 1. Phân bố loại lỗi (số ảnh / 100, trung bình 3 seed)

| Mô hình | Đạt | Thiếu vùng (FN trội) | Thừa vùng (FP trội) | Lẫn lộn | Hỏng (bỏ sót / sai vị trí) |
|---|---|---|---|---|---|
| U-Net | 79,3 | 8,7 | 11,3 | 0,7 | 0,0 |
| U-Net-ResNet34 | 88,7 | 2,7 | 7,0 | 1,0 | 0,7 |
| SegFormer-B2 (pretrain) | 87,7 | 5,3 | 6,0 | 0,0 | 1,0 |
| SegFormer-B2 (từ đầu) | 68,3 | 13,3 | 13,3 | 2,0 | 3,0 |

- Không mô hình nào lỗi: **61** ảnh; ít nhất 1 mô hình lỗi: **39**;
  cả 4 mô hình đều lỗi: **7** ảnh (theo Dice trung bình 3 seed).

## 2. Tỷ lệ ảnh lỗi (%) theo đặc điểm ảnh

Trung bình 3 seed. Phản quang / tương phản / độ sắc biên chia **tam phân vị** trên 100 ảnh (thấp/vừa/cao),
nên mỗi nhóm ~33 ảnh. Nhóm nhỏ (vài ảnh) cho tỷ lệ dao động mạnh, đọc kèm cột “Số ảnh”.

| Đặc điểm | Nhóm | Số ảnh | U-Net | U-Net-ResNet34 | SegFormer-B2 (pretrain) | SegFormer-B2 (từ đầu) |
|---|---|---|---|---|---|---|
| Kích thước | Nhỏ (<5%) | 18 | 16,7 | 13,0 | 7,4 | 40,7 |
| Kích thước | Vừa (5–20%) | 57 | 21,1 | 11,1 | 11,1 | 22,8 |
| Kích thước | Lớn (>20%) | 25 | 22,7 | 10,7 | 18,7 | 45,3 |
| Chạm mép ảnh | Không | 86 | 19,0 | 11,2 | 10,5 | 28,7 |
| Chạm mép ảnh | Có | 14 | 31,0 | 11,9 | 23,8 | 50,0 |
| Số thành phần GT | 1 | 98 | 21,1 | 11,6 | 12,6 | 31,3 |
| Số thành phần GT | ≥2 | 2 | 0,0 | 0,0 | 0,0 | 50,0 |
| Phản quang | Thấp | 34 | 20,6 | 13,7 | 11,8 | 33,3 |
| Phản quang | Vừa | 33 | 22,2 | 12,1 | 16,2 | 28,3 |
| Phản quang | Cao | 33 | 19,2 | 8,1 | 9,1 | 33,3 |
| Tương phản | Thấp | 34 | 17,6 | 9,8 | 8,8 | 28,4 |
| Tương phản | Vừa | 33 | 19,2 | 8,1 | 5,1 | 32,3 |
| Tương phản | Cao | 33 | 25,3 | 16,2 | 23,2 | 34,3 |
| Độ sắc biên | Thấp | 34 | 14,7 | 9,8 | 9,8 | 29,4 |
| Độ sắc biên | Vừa | 33 | 19,2 | 13,1 | 9,1 | 30,3 |
| Độ sắc biên | Cao | 33 | 28,3 | 11,1 | 18,2 | 35,4 |

## 3. Tương quan Spearman giữa đặc điểm (liên tục) và Dice trung bình 3 seed (n = 100)

| attribute | U-Net | U-Net-ResNet34 | SegFormer-B2 (pretrain) | SegFormer-B2 (từ đầu) |
|---|---|---|---|---|
| Diện tích GT | -0,05 | 0,14 | 0,01 | -0,07 |
| Phản quang | 0,02 | 0,15 | 0,01 | 0,00 |
| Tương phản ΔE | 0,03 | 0,22 | 0,00 | 0,02 |
| Độ sắc biên | 0,03 | 0,23 | -0,02 | 0,01 |

p-value đầy đủ ở `spearman_attribute_vs_dice.csv`. Tương quan không chứng minh nhân quả; các đặc điểm còn
tương quan với nhau (vd polyp nhỏ thường có vành mô quanh lớn hơn).

## 4. Tệp

| Tệp | Nội dung |
|---|---|
| `per_run_image_errors.csv` | 1 200 dòng (4 mô hình × 3 seed × 100 ảnh): Dice, P, R, FN/FP theo GT, loại lỗi |
| `per_image_summary.csv` | 100 ảnh: đặc điểm ảnh, Dice TB và loại lỗi đa số của từng mô hình, số mô hình lỗi |
| `error_type_counts.csv` | Số ảnh mỗi loại lỗi, mean ± std qua seed |
| `fail_rate_by_attribute.csv` | Dice và tỷ lệ lỗi theo nhóm đặc điểm, kèm std qua seed |
| `spearman_attribute_vs_dice.csv` | ρ và p-value |
| `fig_error_types.*`, `fig_fail_rate_by_attribute.*` | Hình cho báo cáo/slide |
| `contact_hard_all_models.png`, `contact_hard_any_*.png` | Ảnh + viền GT để rà soát bằng mắt |

## 5. Giới hạn

- Đặc điểm ảnh là **proxy tự động** (ngưỡng HSV cho phản quang, ΔE Lab, gradient Sobel), chưa có bác sĩ xác nhận.
  Các nhãn thị giác như nhầm nếp gấp/cuống vẫn cần rà soát bằng mắt (dùng contact sheet).
- Ngưỡng Dice 0,80 / 0,10 do nhóm chọn để mô tả, không tối ưu trên test.
- SegFormer-B2 pretrain và từ đầu khác ngân sách train (xem ghi chú của B), nên chênh lệch không quy hết cho pretrain.
