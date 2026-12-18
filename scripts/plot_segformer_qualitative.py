"""Hình định tính cho nhánh Transformer, cùng kiểu với hình CNN (qualitative_cnn.jpg).

Mỗi hàng: ảnh, nhãn, SegFormer-B2 (từ đầu), SegFormer-B2 (pretrained). Overlay: TP xanh lá, FP đỏ, FN vàng.
Dùng checkpoint seed 0 trong runs/ (cùng checkpoint với số chính thức E3/E4 seed 0); tiêu đề ghi Dice của
checkpoint này và Dice trung bình 3 seed lấy từ results/error_stats_100/per_image_summary.csv.

Trước khi vẽ, script chấm lại 100 ảnh test bằng hai checkpoint và so với per_image.csv chính thức của seed 0
để chắc đây đúng là checkpoint đã dùng trong báo cáo.

Chạy từ gốc repo:  python scripts/plot_segformer_qualitative.py
Đầu ra: results/figures/report/qualitative_segformer.jpg
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.segformer import build_segformer  # noqa: E402
from src.transforms import get_eval_tf  # noqa: E402

IMG_ROOT = ROOT / "data/raw/Kvasir-SEG"
OUT = ROOT / "results/figures/report/qualitative_segformer.jpg"
CKPT = {
    "pre": ROOT / "runs/E3_segformer_b2_pre_bcedice_s0/best.pth",
    "scr": ROOT / "runs/E4_segformer_scratch_bcedice_s0/best.pth",
}
OFFICIAL_S0 = {
    "pre": ROOT / "results/long/test_20261123/E3_s0_test/per_image.csv",
    "scr": ROOT / "results/long/test_20261123/E4_s0_test/per_image.csv",
}
SUMMARY = ROOT / "results/error_stats_100/per_image_summary.csv"
COL_PRE, COL_SCR = "SegFormer-B2 (pretrain) | dice", "SegFormer-B2 (từ đầu) | dice"

# 3 ca lỗi + 1 ca tốt. Chọn ca lỗi RIÊNG của SegFormer (ba ca tệ nhất chung của mọi mô hình đã có trong hình CNN):
#  - polyp lớn chạm mép ảnh: cả hai bản SegFormer tô thừa, trong khi hai mô hình U-Net đều đạt;
#  - polyp nhỏ: bản pretrained tô thừa;
#  - polyp nhỏ: bản từ đầu gần như hỏng hẳn, bản pretrained vẫn tốt;
#  - ca tốt nhất của bản pretrained.
CASES = [
    ("cju1fj6axw", "Ca khó"),
    ("cju33231uy", "Ca khó"),
    ("cju1egh885", "Ca khó"),
    ("cju7ajnbo1", "Ca tốt"),
]


def load(path: Path) -> torch.nn.Module:
    model = build_segformer(pretrained=False)  # kiến trúc giống hệt; trọng số lấy từ checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    return model.eval()


def overlay(img: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = img.copy()
    tp, fp, fn = pred & gt, pred & ~gt, ~pred & gt
    out[tp] = 0.50 * out[tp] + 0.50 * np.array([0.1, 0.85, 0.25])
    out[fp] = 0.45 * out[fp] + 0.55 * np.array([0.95, 0.15, 0.15])
    out[fn] = 0.45 * out[fn] + 0.55 * np.array([1.0, 0.85, 0.1])
    return np.clip(out, 0.0, 1.0)


def dice(p: np.ndarray, g: np.ndarray) -> float:
    return float((2.0 * (p & g).sum() + 1e-7) / (p.sum() + g.sum() + 1e-7))


@torch.inference_mode()
def predict(model: torch.nn.Module, img_id: str, tf, device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pil_img = Image.open(IMG_ROOT / "images" / f"{img_id}.jpg").convert("RGB")
    pil_msk = Image.open(IMG_ROOT / "masks" / f"{img_id}.jpg").convert("L")
    img = np.array(pil_img.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
    gt = np.array(pil_msk.resize((256, 256), Image.NEAREST)) > 127
    x = tf(image=np.array(pil_img), mask=(np.array(pil_msk) > 127).astype(np.uint8))["image"]
    pred = torch.sigmoid(model(x.unsqueeze(0).float().to(device)))[0, 0].cpu().numpy() >= 0.5
    return img, gt, pred


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = get_eval_tf(256)
    models = {k: load(p).to(device) for k, p in CKPT.items()}

    # 1) Kiểm tra checkpoint khớp số chính thức seed 0
    test_ids = pd.read_csv(ROOT / "data/splits/splits.csv").query("split == 'test'").id.tolist()
    for key, model in models.items():
        off = pd.read_csv(OFFICIAL_S0[key]).set_index("id")["dice"]
        ours = pd.Series({i: dice(*predict(model, i, tf, device)[1:][::-1]) for i in test_ids})
        diff = (ours - off.reindex(ours.index)).abs()
        print(f"[{key}] mean Dice: tính lại {ours.mean():.4f} | chính thức {off.mean():.4f} | lệch tối đa/ảnh {diff.max():.4f}")

    # 2) Vẽ hình
    summary = pd.read_csv(SUMMARY, encoding="utf-8-sig")
    fig, axes = plt.subplots(len(CASES), 4, figsize=(12.5, 2.75 * len(CASES)), constrained_layout=True)
    for r, (prefix, tag) in enumerate(CASES):
        row = summary[summary.id.str.startswith(prefix)].iloc[0]
        img_id, area = row.id, 100 * row.gt_fraction
        group = "small" if area < 5 else ("medium" if area < 20 else "large")
        img, gt, p_scr = predict(models["scr"], img_id, tf, device)
        _, _, p_pre = predict(models["pre"], img_id, tf, device)
        panels = [img, gt, overlay(img, p_scr, gt), overlay(img, p_pre, gt)]
        titles = [
            f"[{tag}] {img_id[:12]}…\nDiện tích: {area:.1f}% ({group})",
            "Ground Truth",
            f"SegFormer-B2 (từ đầu)\nDice {dice(p_scr, gt):.3f} (TB 3 seed: {row[COL_SCR]:.3f})",
            f"SegFormer-B2 (pretrained)\nDice {dice(p_pre, gt):.3f} (TB 3 seed: {row[COL_PRE]:.3f})",
        ]
        for ax, panel, title in zip(axes[r], panels, titles):
            ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None)
            ax.set_title(title, fontsize=11)
            ax.axis("off")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=110, pil_kwargs={"quality": 90})
    print("Đã lưu", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
