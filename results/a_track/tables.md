# Bảng kết quả phần A (tự sinh bởi scripts/run_a_queue.py)

## Dò LR E1 — U-Net scratch (val Dice, 40 epoch, seed 0)

| lr | epochs | best_val_dice | train_minutes |
| --- | --- | --- | --- |
| 0.001 | 40 | 0.8407 | 16.17 |
| 0.0003 | 40 | 0.8433 | 16.23 |
| 0.0001 | 40 | 0.8377 | 16.28 |

## Dò LR E2 — U-Net-R34 pretrained (từ C, val Dice, 40 epoch, seed 0)

| lr | epochs | best_val_dice | train_minutes |
| --- | --- | --- | --- |
| 0.0003 | 40 | 0.8959 | 12.42 |
| 0.0001 | 40 | 0.8975 | 15.25 |
| 0.0 | 40 | 0.8607 | 12.44 |

## Bảng 2×2 — CNN (E1, E2) vs Transformer (E3, E4)

| Mô hình | Pretrain | Số seed | LR | Val Dice | Test Dice | Test IoU | Precision | Recall | Params | ms/ảnh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 — U-Net scratch (M1) | Không | 3 | 0.0003 | 0.8645 ± 0.0155 | 0.8624 ± 0.0209 | 0.7844 ± 0.0268 | 0.8790 ± 0.0145 | 0.8909 ± 0.0253 | 31.04M | 8.80 ± 0.05 |
| E2 — U-Net-R34 (M2) | ImageNet | 3 | 0.0001 | 0.8988 ± 0.0022 | 0.8978 ± 0.0147 | 0.8376 ± 0.0197 | 0.8931 ± 0.0149 | 0.9323 ± 0.0174 | 24.44M | 2.44 ± 0.39 |
| E4 — SegFormer-B2 scratch (M4) | Không | 3 | 0.0001 | 0.7844 ± 0.0086 | 0.7947 ± 0.0157 | 0.7018 ± 0.0201 | 0.8188 ± 0.0132 | 0.8347 ± 0.0110 | 27.35M | 622.57 ± 1.51 |
| E3 — SegFormer-B2 (M3) | ImageNet | 3 | 0.0003 | 0.9081 ± 0.0151 | 0.8924 ± 0.0151 | 0.8276 ± 0.0210 | 0.9003 ± 0.0039 | 0.9175 ± 0.0297 | 27.35M | 639.85 ± 2.97 |

## E1 & E2 theo nhóm kích thước polyp (test)

| Mô hình | Số seed | Nhỏ (<5%) | Vừa (5–20%) | Lớn (>=20%) |
| --- | --- | --- | --- | --- |
| E1 — U-Net scratch | 3 | 0.8575 ± 0.0432 | 0.8725 ± 0.0143 | 0.8431 ± 0.0371 |
| E2 — U-Net-R34 pretrained | 3 | 0.8576 ± 0.0282 | 0.9035 ± 0.0132 | 0.9140 ± 0.0142 |

