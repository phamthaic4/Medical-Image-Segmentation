# SAM nhận hộp từ dự đoán của E4_segformer_scratch_bcedice (tự sinh bởi scripts/analyze_sam_boxpred.py)

Pipeline tự động hoàn toàn: mô hình dự đoán mask → hộp bao từng vùng (bỏ vùng < 0,1% ảnh) → SAM ViT-B vẽ lại mask trong hộp. So với chính dự đoán của mô hình trên cùng ảnh, cùng seed.

## Theo seed

| seed | sam_dice | src_dice | sam_precision | src_precision | sam_recall | src_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.7962 | 0.8125 | 0.8806 | 0.8351 | 0.7624 | 0.8376 |

## Theo nhóm kích thước polyp (Dice mỗi ảnh = trung bình 1 seed)

| nhóm | n | Dice mô hình | Dice SAM (hộp từ mô hình) | chênh SAM − mô hình | SAM tốt hơn / kém hơn (ảnh) |
| --- | --- | --- | --- | --- | --- |
| all | 100 | 0.8125 | 0.7962 | -0.0163 | 50 / 50 |
| small | 18 | 0.7277 | 0.7608 | 0.0331 | 13 / 5 |
| medium | 57 | 0.8589 | 0.85 | -0.0088 | 28 / 29 |
| large | 25 | 0.7678 | 0.699 | -0.0688 | 9 / 16 |

Chênh trung bình -0.0163 [CI 95% -0.0414, +0.0064], trung vị -0.0004, Wilcoxon p = 0.62.

## 5 ảnh SAM làm tụt nhiều nhất

| id | Dice mô hình | Dice SAM | diện tích polyp |
| --- | --- | --- | --- |
| cju2hdr06v2bq0799mbm3bks1 | 0.749 | 0.048 | 0.236 |
| cju87nkyrnb970801q84m47yt | 0.495 | 0.0 | 0.092 |
| cju8c2rqzs5t80850d0zky5dy | 0.46 | 0.0 | 0.311 |
| cju1ewnoh5z030855vpex9uzt | 0.309 | 0.003 | 0.102 |
| cju2oi8sq0i2y0801mektzvw8 | 0.809 | 0.516 | 0.763 |
