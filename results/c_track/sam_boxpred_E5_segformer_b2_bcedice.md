# SAM nhận hộp từ dự đoán của E5_segformer_b2_bcedice (tự sinh bởi scripts/analyze_sam_boxpred.py)

Pipeline tự động hoàn toàn: mô hình dự đoán mask → hộp bao từng vùng (bỏ vùng < 0,1% ảnh) → SAM ViT-B vẽ lại mask trong hộp. So với chính dự đoán của mô hình trên cùng ảnh, cùng seed.

## Theo seed

| seed | sam_dice | src_dice | sam_precision | src_precision | sam_recall | src_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.8821 | 0.9139 | 0.9262 | 0.9234 | 0.8713 | 0.9338 |
| 1 | 0.8934 | 0.9251 | 0.9419 | 0.9284 | 0.8698 | 0.9427 |
| 2 | 0.8768 | 0.9158 | 0.9207 | 0.9046 | 0.8653 | 0.9551 |

## Theo nhóm kích thước polyp (Dice mỗi ảnh = trung bình 3 seed)

| nhóm | n | Dice mô hình | Dice SAM (hộp từ mô hình) | chênh SAM − mô hình | SAM tốt hơn / kém hơn (ảnh) |
| --- | --- | --- | --- | --- | --- |
| all | 100 | 0.9183 | 0.8841 | -0.0342 | 18 / 82 |
| small | 18 | 0.9009 | 0.8846 | -0.0163 | 6 / 12 |
| medium | 57 | 0.9144 | 0.8917 | -0.0227 | 9 / 48 |
| large | 25 | 0.9396 | 0.8663 | -0.0733 | 3 / 22 |

Chênh trung bình -0.0342 [CI 95% -0.0571, -0.0197], trung vị -0.0228, Wilcoxon p = 1e-10.

## 5 ảnh SAM làm tụt nhiều nhất

| id | Dice mô hình | Dice SAM | diện tích polyp |
| --- | --- | --- | --- |
| cju2oi8sq0i2y0801mektzvw8 | 0.947 | 0.0 | 0.763 |
| cju84dsvaklpx098750hp83x4 | 0.941 | 0.772 | 0.382 |
| cju77re6fz5bb0817vp9redjg | 0.676 | 0.564 | 0.09 |
| cju5xjn5mm78b09871spyqhhr | 0.831 | 0.722 | 0.165 |
| cju6xlygpw7bs0818n691jsq4 | 0.909 | 0.814 | 0.311 |
