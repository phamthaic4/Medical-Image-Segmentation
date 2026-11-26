"""M2: U-Net với encoder ResNet34 pretrained trên ImageNet (segmentation-models-pytorch).

Theo đặc tả §6.2:
- Đầu vào: B×3×256×256 (chuẩn hóa ImageNet bắt buộc)
- Đầu ra: logits B×1×256×256 (activation=None, không áp sigmoid)
"""
import segmentation_models_pytorch as smp
import torch.nn as nn


def build_unet_r34(
    in_ch: int = 3,
    out_ch: int = 1,
    encoder_weights: str | None = "imagenet",
) -> nn.Module:
    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=in_ch,
        classes=out_ch,
        activation=None,
    )
