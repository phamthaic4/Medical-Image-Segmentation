# SAM nhận hộp từ dự đoán của E3_segformer_b2_pre_bcedice (tự sinh bởi scripts/analyze_sam_boxpred.py)

Pipeline tự động hoàn toàn: mô hình dự đoán mask → hộp bao từng vùng (bỏ vùng < 0,1% ảnh) → SAM ViT-B vẽ lại mask trong hộp. So với chính dự đoán của mô hình trên cùng ảnh, cùng seed.

## Theo seed

| seed | sam_dice | src_dice | sam_precision | src_precision | sam_recall | src_recall |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.8832 | 0.9105 | 0.9241 | 0.8976 | 0.8733 | 0.9517 |

## Theo nhóm kích thước polyp (Dice mỗi ảnh = trung bình 1 seed)

| nhóm | n | Dice mô hình | Dice SAM (hộp từ mô hình) | chênh SAM − mô hình | SAM tốt hơn / kém hơn (ảnh) |
| --- | --- | --- | --- | --- | --- |
| all | 100 | 0.9105 | 0.8832 | -0.0273 | 27 / 73 |
| small | 18 | 0.8946 | 0.8928 | -0.0018 | 8 / 10 |
| medium | 57 | 0.9032 | 0.8863 | -0.0168 | 15 / 42 |
| large | 25 | 0.9386 | 0.8692 | -0.0694 | 4 / 21 |

Chênh trung bình -0.0273 [CI 95% -0.0506, -0.0114], trung vị -0.0199, Wilcoxon p = 1.3e-06.

## 5 ảnh SAM làm tụt nhiều nhất

| id | Dice mô hình | Dice SAM | diện tích polyp |
| --- | --- | --- | --- |
| cju2oi8sq0i2y0801mektzvw8 | 0.942 | 0.0 | 0.763 |
| cju5xjn5mm78b09871spyqhhr | 0.861 | 0.732 | 0.165 |
| cju6xlygpw7bs0818n691jsq4 | 0.929 | 0.818 | 0.311 |
| cju5ktjwofed70817eg58ef7u | 0.539 | 0.443 | 0.107 |
| cju1ewnoh5z030855vpex9uzt | 0.335 | 0.244 | 0.102 |
