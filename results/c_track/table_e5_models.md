# So sánh hàm loss trên U-Net, U-Net-ResNet34, SegFormer-B2 (tự sinh bởi scripts/analyze_loss_models.py)

Test 100 ảnh, mean ± std qua 3 seed, aug basic, ảnh 256. Chỉ đổi hàm loss, mọi thứ khác giữ như mốc:

- U-Net: train từ đầu, LR 3e-4, tối đa 100 epoch, batch 16
- U-Net-ResNet34: pretrained ImageNet, LR 1e-4, tối đa 100 epoch, batch 16
- SegFormer-B2: pretrained ImageNet, LR 3e-4, 40 epoch, batch 4; mốc BCE+Dice chạy lại bằng src/train.py

Số chính thức của SegFormer-B2 (pretrained) trong bảng 2×2 là 0,892; mốc BCE+Dice ở đây (chạy lại) chỉ để so các loss trên cùng một pipeline.

| Mô hình | Loss | Test Dice | Precision | Recall | Dice nhỏ | Dice lớn | Epoch |
| --- | --- | --- | --- | --- | --- | --- | --- |
| U-Net | BCE+Dice | 0.862 ± 0.021 | 0.879 ± 0.015 | 0.891 ± 0.025 | 0.858 ± 0.043 | 0.843 ± 0.037 | 73.0 |
| U-Net | Dice | 0.841 ± 0.002 | 0.871 ± 0.010 | 0.868 ± 0.012 | 0.859 ± 0.007 | 0.812 ± 0.009 | 94.7 |
| U-Net | Focal | 0.826 ± 0.023 | 0.906 ± 0.016 | 0.810 ± 0.021 | 0.767 ± 0.032 | 0.801 ± 0.024 | 85.3 |
| U-Net | Tversky | 0.844 ± 0.004 | 0.844 ± 0.007 | 0.897 ± 0.005 | 0.846 ± 0.010 | 0.831 ± 0.006 | 98.3 |
| U-Net-ResNet34 | BCE+Dice | 0.898 ± 0.015 | 0.893 ± 0.015 | 0.932 ± 0.017 | 0.858 ± 0.028 | 0.914 ± 0.014 | 47.7 |
| U-Net-ResNet34 | Dice | 0.887 ± 0.012 | 0.892 ± 0.008 | 0.915 ± 0.023 | 0.856 ± 0.027 | 0.891 ± 0.026 | 42.0 |
| U-Net-ResNet34 | Focal | 0.896 ± 0.007 | 0.939 ± 0.012 | 0.884 ± 0.005 | 0.849 ± 0.013 | 0.893 ± 0.025 | 71.7 |
| U-Net-ResNet34 | Tversky | 0.901 ± 0.007 | 0.889 ± 0.006 | 0.942 ± 0.011 | 0.878 ± 0.035 | 0.908 ± 0.019 | 85.0 |
| SegFormer-B2 | BCE+Dice | 0.916 ± 0.006 | 0.916 ± 0.013 | 0.942 ± 0.010 | 0.895 ± 0.007 | 0.939 ± 0.004 | 40.0 |
| SegFormer-B2 | Dice | 0.893 ± 0.006 | 0.897 ± 0.021 | 0.918 ± 0.012 | 0.857 ± 0.008 | 0.898 ± 0.017 | 38.3 |
| SegFormer-B2 | Focal | 0.913 ± 0.004 | 0.941 ± 0.012 | 0.909 ± 0.004 | 0.901 ± 0.006 | 0.935 ± 0.002 | 38.0 |
| SegFormer-B2 | Tversky | 0.892 ± 0.012 | 0.874 ± 0.019 | 0.946 ± 0.008 | 0.861 ± 0.030 | 0.907 ± 0.019 | 40.0 |

## Kiểm định theo cặp (Wilcoxon hai phía trên Dice từng ảnh, Holm cho 13 so sánh)

| So sánh (A − B) | Chênh TB [CI 95%] | Trung vị chênh | A thắng / B thắng | p (Holm) |
| --- | --- | --- | --- | --- |
| U-Net: Dice − BCE+Dice | -0.0210 [-0.0363, -0.0072] | -0.0044 | 40 / 60 | 0.092 |
| U-Net: Focal − BCE+Dice | -0.0367 [-0.0619, -0.0164] | -0.0147 | 30 / 70 | 0.00039 |
| U-Net: Tversky − BCE+Dice | -0.0188 [-0.0315, -0.0069] | -0.0067 | 32 / 68 | 0.0093 |
| U-Net-ResNet34: Dice − BCE+Dice | -0.0104 [-0.0208, +0.0003] | -0.0030 | 41 / 59 | 0.13 |
| U-Net-ResNet34: Focal − BCE+Dice | -0.0014 [-0.0162, +0.0141] | -0.0017 | 47 / 53 | 0.87 |
| U-Net-ResNet34: Tversky − BCE+Dice | +0.0027 [-0.0093, +0.0149] | +0.0009 | 53 / 47 | 0.87 |
| SegFormer-B2: Dice − BCE+Dice | -0.0227 [-0.0372, -0.0101] | -0.0065 | 24 / 76 | 1.1e-05 |
| SegFormer-B2: Focal − BCE+Dice | -0.0031 [-0.0139, +0.0092] | -0.0068 | 36 / 64 | 0.038 |
| SegFormer-B2: Tversky − BCE+Dice | -0.0240 [-0.0369, -0.0129] | -0.0105 | 21 / 79 | 1.5e-06 |
| BCE+Dice: SegFormer-B2 − U-Net-ResNet34 | +0.0181 [+0.0051, +0.0317] | +0.0068 | 72 / 28 | 0.00055 |
| Dice: SegFormer-B2 − U-Net-ResNet34 | +0.0059 [-0.0040, +0.0153] | +0.0028 | 61 / 39 | 0.21 |
| Focal: SegFormer-B2 − U-Net-ResNet34 | +0.0165 [+0.0004, +0.0337] | +0.0053 | 68 / 32 | 0.014 |
| Tversky: SegFormer-B2 − U-Net-ResNet34 | -0.0085 [-0.0227, +0.0048] | -0.0017 | 42 / 58 | 0.22 |
