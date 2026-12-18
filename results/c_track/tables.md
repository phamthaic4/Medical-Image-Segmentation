# Bảng kết quả phần C (tự sinh bởi scripts/summarize_c.py)

## Dò LR U-Net-R34 + BCE+Dice (val Dice, 40 epoch, seed 0)

| lr | epochs | best_val_dice | train_minutes |
| --- | --- | --- | --- |
| 0.0003 | 40 | 0.8959 | 12.42 |
| 0.0001 | 40 | 0.8975 | 15.25 |
| 3e-05 | 40 | 0.8607 | 12.44 |

## E5 — So sánh hàm loss (U-Net-R34, test, mean ± std qua seed)

| Loss | Số seed | Val Dice | Test Dice | Dice polyp nhỏ | Recall | Precision | Epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BCE+Dice (mốc E2) | 3 | 0.8988 ± 0.0022 | 0.8978 ± 0.0147 | 0.8576 ± 0.0282 | 0.9323 ± 0.0174 | 0.8931 ± 0.0149 | 47.7 ± 15.1 |
| Dice | 3 | 0.8860 ± 0.0028 | 0.8874 ± 0.0125 | 0.8562 ± 0.0272 | 0.9150 ± 0.0229 | 0.8924 ± 0.0083 | 42.0 ± 15.7 |
| Focal | 3 | 0.8821 ± 0.0097 | 0.8964 ± 0.0073 | 0.8489 ± 0.0128 | 0.8842 ± 0.0048 | 0.9392 ± 0.0121 | 71.7 ± 24.6 |
| Tversky (α=0.3, β=0.7) | 3 | 0.8955 ± 0.0062 | 0.9005 ± 0.0072 | 0.8780 ± 0.0347 | 0.9417 ± 0.0112 | 0.8888 ± 0.0059 | 85.0 ± 17.3 |

Polyp nhỏ = diện tích < 5% ảnh. Mốc BCE+Dice là E2 của A (chưa có thì ghi 'chưa chạy').

## E7 — Ablation augmentation (U-Net-R34 + BCE+Dice, 1 seed)

| Augmentation | Val Dice | Test Dice | Test IoU | Epoch |
| --- | --- | --- | --- | --- |
| none | 0.8753 | 0.8852 | 0.8252 | 46 |
| basic (E2, seed 0) | 0.8971 | 0.8841 | 0.8187 | 41 |
| strong | 0.8891 | 0.8776 | 0.8080 | 30 |

## E6 — SAM ViT-B zero-shot trên 100 ảnh test (prompt lấy từ GT ⇒ cận trên lạc quan)

| Prompt | Dice | IoU | Precision | Recall | Dice nhỏ / vừa / lớn | ms/ảnh |
| --- | --- | --- | --- | --- | --- | --- |
| Hộp GT | 0.9158 | 0.8564 | 0.9668 | 0.8756 | 0.936 / 0.923 / 0.884 | 331 |
| Hộp GT nhiễu ±10% (3 seed) | 0.8733 ± 0.0143 | 0.8020 ± 0.0112 | 0.9485 ± 0.0137 | 0.8246 ± 0.0115 | 0.934 / 0.897 / 0.775 | 302 |
| Điểm trong polyp | 0.5755 | 0.4957 | 0.8830 | 0.6015 | 0.491 / 0.593 / 0.596 | 303 |
| *U-Net-R34 (E2), không prompt* | 0.8978 ± 0.0147 | 0.8376 ± 0.0197 | 0.8931 ± 0.0149 | 0.9323 ± 0.0174 | — | 2 ± 0 |
| *SegFormer-B2 pre (E3), không prompt* | 0.8924 ± 0.0151 | 0.8276 ± 0.0210 | 0.9003 ± 0.0039 | 0.9175 ± 0.0297 | — | 640 ± 3 |

Số ảnh nhỏ/vừa/lớn: 18/57/25. Std của hộp nhiễu là std giữa 3 seed nhiễu.
