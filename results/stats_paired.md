# Kiểm định theo cặp trên Dice từng ảnh (100 ảnh test, tự sinh bởi scripts/build_results_final.py)

Dice mỗi ảnh = trung bình qua các seed của cấu hình. Wilcoxon signed-rank hai phía, hiệu chỉnh Holm cho 10 so sánh; CI 95% bootstrap theo ảnh (10,000 lần). Phân tích hậu kiểm, không dùng để chọn mô hình.

| So sánh (A − B) | Câu hỏi | Dice A | Dice B | Chênh TB [CI 95%] | Trung vị chênh | A thắng / B thắng | p (Holm) | Kết luận |
| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | --- |
| E2 − E1 | Pretrain cho CNN | 0.8979 | 0.8624 | +0.0354 [+0.0165, +0.0544] | +0.0160 | 69 / 31 | 6.9e-05 | Khác biệt rõ (cả trung bình lẫn trung vị) |
| E3 − E4 | Pretrain cho Transformer | 0.8924 | 0.7947 | +0.0976 [+0.0686, +0.1309] | +0.0503 | 92 / 8 | 2.2e-13 | Khác biệt rõ (cả trung bình lẫn trung vị) |
| E1 − E4 | CNN vs Transformer khi train từ đầu | 0.8624 | 0.7947 | +0.0677 [+0.0418, +0.0975] | +0.0411 | 80 / 20 | 1.4e-07 | Khác biệt rõ (cả trung bình lẫn trung vị) |
| E2 − E3 | CNN vs Transformer khi cùng pretrain | 0.8979 | 0.8924 | +0.0055 [-0.0046, +0.0158] | +0.0034 | 64 / 36 | 0.29 | Chưa đủ bằng chứng khác biệt |
| E5_tversky − E2 | Tversky vs BCE+Dice | 0.9005 | 0.8979 | +0.0027 [-0.0090, +0.0147] | +0.0009 | 53 / 47 | 1 | Chưa đủ bằng chứng khác biệt |
| E5_focal − E2 | Focal vs BCE+Dice | 0.8964 | 0.8979 | -0.0014 [-0.0162, +0.0136] | -0.0017 | 47 / 53 | 1 | Chưa đủ bằng chứng khác biệt |
| E5_dice − E2 | Dice vs BCE+Dice | 0.8874 | 0.8979 | -0.0104 [-0.0211, -0.0000] | -0.0030 | 41 / 59 | 0.16 | CI trung bình không chứa 0 nhưng không qua Holm; xem là xu hướng |
| E7_strong − E7_basic | Aug strong vs basic (1 seed) | 0.8776 | 0.8841 | -0.0066 [-0.0312, +0.0168] | -0.0015 | 48 / 52 | 1 | Chưa đủ bằng chứng khác biệt |
| E7_none − E7_basic | Aug none vs basic (1 seed) | 0.8852 | 0.8841 | +0.0011 [-0.0295, +0.0277] | +0.0105 | 67 / 32 | 0.0039 | Trung vị lệch có ý nghĩa nhưng trung bình không khác (nhiều ảnh nhỉnh nhẹ, vài ảnh tệ hẳn) |
| E6_box − E2 | SAM hộp GT (cận trên) vs U-Net-R34 | 0.9158 | 0.8979 | +0.0179 [-0.0122, +0.0493] | -0.0049 | 42 / 58 | 1 | Chưa đủ bằng chứng khác biệt |

Lưu ý: E6 dùng prompt lấy từ ground truth nên là cận trên lạc quan, không so ngang hàng với mô hình tự tìm polyp. E7 chỉ có 1 seed nên phương sai giữa các lần huấn luyện chưa được tính vào kiểm định.
