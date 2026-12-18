# SAM nhận hộp từ dự đoán của E2_unet_r34_bcedice (tự sinh bởi scripts/analyze_sam_boxpred.py)

Pipeline tự động hoàn toàn: mô hình dự đoán mask → hộp bao từng vùng (bỏ vùng < 0,1% ảnh) → SAM ViT-B vẽ lại mask trong hộp. So với chính dự đoán của mô hình trên cùng ảnh, cùng seed.

## Theo seed

| seed | sam_dice | src_dice | sam_precision | src_precision | sam_recall | src_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 0.8671 | 0.8972 | 0.8981 | 0.8805 | 0.8631 | 0.9434 |

## Theo nhóm kích thước polyp (Dice mỗi ảnh = trung bình 1 seed)

| nhóm | n | Dice mô hình | Dice SAM (hộp từ mô hình) | chênh SAM − mô hình | SAM tốt hơn / kém hơn (ảnh) |
| --- | --- | --- | --- | --- | --- |
| all | 100 | 0.8972 | 0.8671 | -0.0301 | 26 / 74 |
| small | 18 | 0.842 | 0.8325 | -0.0095 | 8 / 10 |
| medium | 57 | 0.9036 | 0.8857 | -0.0179 | 14 / 43 |
| large | 25 | 0.9224 | 0.8495 | -0.0729 | 4 / 21 |

Chênh trung bình -0.0301 [CI 95% -0.0524, -0.0145], trung vị -0.0171, Wilcoxon p = 1.5e-07.

## 5 ảnh SAM làm tụt nhiều nhất

| id | Dice mô hình | Dice SAM | diện tích polyp |
| --- | --- | --- | --- |
| cju2oi8sq0i2y0801mektzvw8 | 0.895 | 0.0 | 0.763 |
| cju5xjn5mm78b09871spyqhhr | 0.984 | 0.782 | 0.165 |
| cju84dsvaklpx098750hp83x4 | 0.833 | 0.662 | 0.382 |
| cju34uhepd3dd0799hs8782ad | 0.151 | 0.019 | 0.025 |
| cju6xlygpw7bs0818n691jsq4 | 0.918 | 0.805 | 0.311 |
