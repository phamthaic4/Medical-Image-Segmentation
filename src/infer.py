"""Suy luận 1 ảnh dùng chung cho demo web (FastAPI) và đánh giá (§8.2–§8.3).

- Tái sử dụng tiền xử lý `get_eval_tf` từ `src.transforms` và `build_model` từ `src.models`.
- Dùng `torch.inference_mode()`.
- Đưa bản đồ xác suất về kích thước ảnh gốc bằng nội suy bilinear rồi mới áp ngưỡng `threshold`.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import build_model
from src.transforms import get_eval_tf

MODEL_ALIASES = {
    "segformer": "segformer_b2_pre",
}


def resolve_model_name(model_name: str) -> str:
    """Ánh xạ tên model từ API sang tên chuẩn trong `build_model`."""
    return MODEL_ALIASES.get(model_name, model_name)


def extract_state_dict(checkpoint_obj: object) -> dict[str, torch.Tensor]:
    """Trích xuất state_dict từ checkpoint (hỗ trợ dict bọc và tiền tố DDP `module.`)."""
    if isinstance(checkpoint_obj, dict):
        for key in ("model", "model_state_dict", "state_dict"):
            if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                state_dict = checkpoint_obj[key]
                break
        else:
            state_dict = checkpoint_obj
    else:
        raise TypeError(f"Định dạng checkpoint không hợp lệ: {type(checkpoint_obj).__name__}")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        new_k = k[len("module.") :] if k.startswith("module.") else k
        cleaned[new_k] = v
    return cleaned


def load_model(
    model_name: str,
    checkpoint_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    **model_kw,
) -> nn.Module:
    """Khởi tạo mô hình, nạp checkpoint (nếu có) và đặt chế độ `.eval()`."""
    factory_name = resolve_model_name(model_name)
    if factory_name == "unet_r34" and checkpoint_path is not None and "encoder_weights" not in model_kw:
        # Tránh tải trọng số ImageNet thừa khi đã nạp checkpoint riêng.
        model_kw["encoder_weights"] = None

    model = build_model(factory_name, **model_kw)

    if checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict = extract_state_dict(ckpt)
        model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    return model


def predict_proba(
    model: nn.Module,
    image: Image.Image,
    img_size: int = 256,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Chạy suy luận trả về bản đồ xác suất (orig_h, orig_w) float32 trong [0, 1]."""
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size

    tf = get_eval_tf(img_size)
    x = tf(image=np.array(rgb))["image"].unsqueeze(0).float().to(device)

    with torch.inference_mode():
        logits = model(x)
        probs = torch.sigmoid(logits)
        probs_orig = F.interpolate(
            probs,
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )

    prob_map = probs_orig.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
    return np.clip(prob_map, 0.0, 1.0)


def encode_mask_png_b64(mask_bin: np.ndarray) -> str:
    """Mã hóa mask nhị phân {0, 1} thành chuỗi PNG base64 grayscale."""
    mask_u8 = (mask_bin.astype(np.uint8) > 0).astype(np.uint8) * 255
    buf = io.BytesIO()
    Image.fromarray(mask_u8, mode="L").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def encode_heatmap_png_b64(prob_map: np.ndarray) -> str:
    """Mã hóa bản đồ xác suất [0, 1] thành ảnh heatmap JET PNG base64 RGB."""
    gray_u8 = np.clip(prob_map * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(gray_u8, cv2.COLORMAP_JET)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def predict_image(
    model: nn.Module,
    image: Image.Image,
    model_name: str,
    threshold: float = 0.5,
    img_size: int = 256,
    device: str | torch.device = "cpu",
) -> dict:
    """Suy luận 1 ảnh và trả về dict đúng hợp đồng JSON ở §8.2."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Ngưỡng threshold phải nằm trong [0, 1], nhận: {threshold}")

    t0 = time.perf_counter()
    rgb = image.convert("RGB")
    orig_w, orig_h = rgb.size

    prob_map = predict_proba(model, rgb, img_size=img_size, device=device)
    mask_bin = (prob_map >= threshold).astype(np.uint8)
    area_pct = round(float(mask_bin.mean() * 100.0), 2)

    mask_png_b64 = encode_mask_png_b64(mask_bin)
    heatmap_png_b64 = encode_heatmap_png_b64(prob_map)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    return {
        "model": model_name,
        "threshold": float(threshold),
        "width": orig_w,
        "height": orig_h,
        "mask_png_b64": mask_png_b64,
        "heatmap_png_b64": heatmap_png_b64,
        "area_pct": area_pct,
        "latency_ms": latency_ms,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Suy luận 1 ảnh Kvasir-SEG.")
    p.add_argument("--image", required=True, help="Đường dẫn ảnh đầu vào")
    p.add_argument("--model", default="unet_r34", help="unet | unet_r34 | segformer")
    p.add_argument("--checkpoint", default=None, help="Đường dẫn file .pth (tùy chọn)")
    p.add_argument("--threshold", type=float, default=0.5, help="Ngưỡng nhị phân [0, 1]")
    p.add_argument("--img-size", type=int, default=256, help="Kích thước đưa vào model")
    p.add_argument("--device", default="cpu", help="cpu | cuda")
    p.add_argument("--out-dir", default=None, help="Thư mục lưu mask.png và heatmap.png")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    model = load_model(args.model, checkpoint_path=args.checkpoint, device=args.device)
    with Image.open(args.image) as im:
        res = predict_image(
            model,
            im,
            model_name=args.model,
            threshold=args.threshold,
            img_size=args.img_size,
            device=args.device,
        )

    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "mask.png").write_bytes(base64.b64decode(res["mask_png_b64"]))
        (out / "heatmap.png").write_bytes(base64.b64decode(res["heatmap_png_b64"]))

    summary = {k: v for k, v in res.items() if k not in {"mask_png_b64", "heatmap_png_b64"}}
    summary["mask_b64_len"] = len(res["mask_png_b64"])
    summary["heatmap_b64_len"] = len(res["heatmap_png_b64"])
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
