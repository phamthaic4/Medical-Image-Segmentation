r"""Test shape và số tham số cho M1 (unet) và M2 (unet_r34).

Chạy từ gốc repo: .\medical_venv\Scripts\python tests/test_models.py
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_unet():
    x = torch.randn(2, 3, 256, 256)
    m = build_model("unet")
    m.eval()
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 1, 256, 256), f"Sai shape: {y.shape}"
    print(f"unet (base_ch=64): shape={tuple(y.shape)}, params={count_params(m):,}")

    m32 = build_model("unet", base_ch=32)
    with torch.no_grad():
        y32 = m32(x)
    assert y32.shape == (2, 1, 256, 256)
    print(f"unet (base_ch=32): shape={tuple(y32.shape)}, params={count_params(m32):,}")


def test_unet_r34():
    x = torch.randn(2, 3, 256, 256)
    m = build_model("unet_r34")
    m.eval()
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 1, 256, 256), f"Sai shape: {y.shape}"
    print(f"unet_r34 (imagenet): shape={tuple(y.shape)}, params={count_params(m):,}")


if __name__ == "__main__":
    test_unet()
    test_unet_r34()
    print("OK")
