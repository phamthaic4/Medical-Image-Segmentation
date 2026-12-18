"""Unit test cho src/losses.py. Chạy từ gốc repo: python -m pytest tests/ hoặc python tests/test_losses.py"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.losses import LOSS_NAMES, build_loss

BIG = 20.0  # logit ±20 → sigmoid ≈ 0 hoặc 1


def _mask(b=2, h=32, w=32):
    m = torch.zeros(b, 1, h, w)
    m[:, :, 8:24, 8:24] = 1.0
    return m


def test_all_names_build_and_return_scalar():
    logits, m = torch.randn(2, 1, 32, 32), _mask()
    for name in LOSS_NAMES:
        loss = build_loss(name)(logits, m)
        assert loss.dim() == 0 and torch.isfinite(loss) and loss >= 0, name


def test_perfect_prediction_gives_near_zero():
    m = _mask()
    logits = (m * 2 - 1) * BIG
    for name in LOSS_NAMES:
        assert build_loss(name)(logits, m) < 1e-3, name


def test_wrong_prediction_is_worse_than_right():
    m = _mask()
    right, wrong = (m * 2 - 1) * BIG, (1 - 2 * m) * BIG
    for name in LOSS_NAMES:
        fn = build_loss(name)
        assert fn(wrong, m) > fn(right, m) + 0.1, name


def test_dice_matches_formula():
    # p = 0.5 ở mọi pixel; mask có 256/1024 pixel dương
    m = _mask(b=1)
    p_sum, g_sum, inter = 0.5 * 1024, 256.0, 0.5 * 256
    expected = 1 - (2 * inter + 1) / (p_sum + g_sum + 1)
    got = build_loss("dice")(torch.zeros(1, 1, 32, 32), m)
    assert torch.isclose(got, torch.tensor(expected), atol=1e-6)


def test_tversky_equals_dice_when_alpha_beta_half():
    logits, m = torch.randn(2, 1, 32, 32), _mask()
    # ε đặt rất nhỏ vì hai công thức đặt ε làm trơn ở vị trí khác nhau
    t = build_loss("tversky", alpha=0.5, beta=0.5, eps=1e-7)(logits, m)
    d = build_loss("dice", eps=1e-7)(logits, m)
    assert torch.isclose(t, d, atol=1e-6)


def test_tversky_penalizes_fn_more_than_fp():
    m = _mask(b=1)
    # Bỏ sót 64 pixel dương (FN) so với báo nhầm 64 pixel nền (FP)
    miss = (m * 2 - 1) * BIG
    miss[:, :, 8:12, 8:24] = -BIG
    extra = (m * 2 - 1) * BIG
    extra[:, :, 24:28, 8:24] = BIG
    fn = build_loss("tversky")
    assert fn(miss, m) > fn(extra, m)


def test_focal_gamma0_alpha_off_equals_bce():
    logits, m = torch.randn(2, 1, 32, 32), _mask()
    focal = build_loss("focal", gamma=0.0, alpha=-1)(logits, m)
    assert torch.isclose(focal, F.binary_cross_entropy_with_logits(logits, m), atol=1e-6)


def test_bce_dice_is_half_half():
    logits, m = torch.randn(2, 1, 32, 32), _mask()
    combo = build_loss("bce_dice")(logits, m)
    expected = 0.5 * build_loss("bce")(logits, m) + 0.5 * build_loss("dice")(logits, m)
    assert torch.isclose(combo, expected, atol=1e-6)


def test_gradients_flow_and_fp16_ok():
    m = _mask()
    for name in LOSS_NAMES:
        logits = torch.randn(2, 1, 32, 32, requires_grad=True)
        build_loss(name)(logits.half(), m).backward()  # giả lập logits fp16 dưới AMP
        assert logits.grad is not None and torch.isfinite(logits.grad).all(), name


def test_invalid_name_raises():
    try:
        build_loss("abc")
    except ValueError:
        return
    raise AssertionError("phải báo lỗi với tên loss sai")


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK ", k)
    print("Tất cả test đều qua")
