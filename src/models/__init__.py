"""Factory tạo mô hình dùng chung theo chữ ký §7.2.

build_model(name, **kw) -> nn.Module
- name in {"unet", "unet_r34", "segformer_b2_pre", "segformer_b2_scratch"}
- forward(x: B×3×H×W) -> logits B×1×H×W (KHÔNG áp sigmoid)
"""
import torch.nn as nn



def build_model(name: str, **kw) -> nn.Module:
    if name == "unet":
        from .unet import UNet
        return UNet(**kw)
    if name == "unet_r34":
        from .unet_r34 import build_unet_r34
        return build_unet_r34(**kw)
    if name in {"segformer_b2_pre", "segformer_b2_scratch"}:
        from .segformer import build_segformer
        return build_segformer(pretrained=(name == "segformer_b2_pre"), **kw)
    raise ValueError(
        f"Tên mô hình không hợp lệ: {name!r}. "
        "Chọn một trong: unet, unet_r34, segformer_b2_pre, segformer_b2_scratch."
    )
