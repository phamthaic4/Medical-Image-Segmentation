r"""Test cho src/infer.py.

Chạy từ gốc repo: .\medical_venv\Scripts\python tests/test_infer.py
"""
import base64
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.infer import extract_state_dict, load_model, predict_image


def _first_kvasir_image() -> Path:
    img_dir = Path("data/raw/Kvasir-SEG/images")
    imgs = sorted(img_dir.glob("*.jpg"))
    assert imgs, f"Không tìm thấy ảnh trong {img_dir}"
    return imgs[0]


def test_extract_state_dict():
    raw = {"module.conv.weight": torch.ones(2, 2), "bias": torch.zeros(2)}
    for wrapped in ({"model": raw, "epoch": 5}, {"state_dict": raw}, raw):
        sd = extract_state_dict(wrapped)
        assert "conv.weight" in sd and "bias" in sd
        assert torch.equal(sd["conv.weight"], torch.ones(2, 2))


def test_checkpoint_roundtrip():
    m1 = load_model("unet")
    x = torch.randn(1, 3, 256, 256)
    with torch.inference_mode():
        y1 = m1(x)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "unet_best.pth"
        torch.save({"model": m1.state_dict(), "epoch": 1}, ckpt)
        m2 = load_model("unet", checkpoint_path=ckpt, device="cpu")
        with torch.inference_mode():
            y2 = m2(x)
    assert torch.allclose(y1, y2, atol=1e-6)


def test_predict_image_contract():
    img_path = _first_kvasir_image()
    model = load_model("unet")
    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
        res = predict_image(model, im, model_name="unet", threshold=0.5)

        expected_keys = {
            "model",
            "threshold",
            "width",
            "height",
            "mask_png_b64",
            "heatmap_png_b64",
            "area_pct",
            "latency_ms",
        }
        assert set(res.keys()) == expected_keys
        assert res["model"] == "unet"
        assert res["threshold"] == 0.5
        assert (res["width"], res["height"]) == (orig_w, orig_h)
        assert 0.0 <= res["area_pct"] <= 100.0
        assert res["latency_ms"] > 0.0

        mask_img = Image.open(io.BytesIO(base64.b64decode(res["mask_png_b64"])))
        assert mask_img.size == (orig_w, orig_h)
        mask_arr = np.array(mask_img)
        assert set(np.unique(mask_arr).tolist()) <= {0, 255}

        heat_img = Image.open(io.BytesIO(base64.b64decode(res["heatmap_png_b64"])))
        assert heat_img.size == (orig_w, orig_h)
        assert heat_img.mode == "RGB"

        res_all = predict_image(model, im, model_name="unet", threshold=0.0)
        res_none = predict_image(model, im, model_name="unet", threshold=1.0)
        assert res_all["area_pct"] == 100.0
        assert res_none["area_pct"] == 0.0


if __name__ == "__main__":
    test_extract_state_dict()
    test_checkpoint_roundtrip()
    test_predict_image_contract()
    print("OK")
