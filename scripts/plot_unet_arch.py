"""Vẽ sơ đồ kiến trúc M1 (U-Net tự cài) và đối chiếu M2 (U-Net-ResNet34) cho §3.1 báo cáo & slide.

Chạy:
    python scripts/plot_unet_arch.py
Xuất:
    results/figures/a_track/unet_architecture.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/a_track/unet_architecture.png"


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor="#2b2b2b", fontsize=8.4, bold=False, text_color="#111"):
    box = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.03",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color=text_color, linespacing=1.25,
    )


def arrow(ax, x1, y1, x2, y2, color="#333333", style="-|>", lw=1.3, ls="-", label=None, lx=0.0, ly=0.0, fontsize=7.8):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, mutation_scale=11),
    )
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label,
                ha="center", va="center", fontsize=fontsize, color=color, fontweight="bold")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.6, 6.2), constrained_layout=True)
    ax.set_xlim(0, 14.6)
    ax.set_ylim(0, 6.55)
    ax.axis("off")

    ax.text(
        7.3, 6.30,
        "Kiến trúc nhánh CNN: M1 (U-Net tự cài, 31.04M) & đối chiếu M2 (U-Net-ResNet34, 24.44M)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#1a1a1a",
    )

    levels_y = [5.10, 4.03, 2.96, 1.89]
    enc_x = 2.15
    dec_x = 9.05
    bw, bh = 2.65, 0.70

    enc_specs = [
        ("Enc 1: DoubleConv\n64 × 256 × 256", "#cfe8f3"),
        ("Enc 2: DoubleConv\n128 × 128 × 128", "#abd9e9"),
        ("Enc 3: DoubleConv\n256 × 64 × 64", "#74add1"),
        ("Enc 4: DoubleConv\n512 × 32 × 32", "#4575b4"),
    ]
    dec_specs = [
        ("Dec 1: DoubleConv\n(64+64) → 64 × 256²", "#d9f0d3"),
        ("Dec 2: DoubleConv\n(128+128) → 128 × 128²", "#a6dba0"),
        ("Dec 3: DoubleConv\n(256+256) → 256 × 64²", "#5aae61"),
        ("Dec 4: DoubleConv\n(512+512) → 512 × 32²", "#1b7837"),
    ]

    # Input & Output
    draw_box(ax, 0.15, 5.10, 1.62, bh, "Ảnh nội soi\n3 × 256 × 256\n(ImageNet norm)", "#fff7bc", bold=True, fontsize=8.0)
    arrow(ax, 1.77, 5.45, enc_x, 5.45, color="#222")

    draw_box(ax, 12.10, 5.10, 2.30, bh, "Conv 1×1 → Logits\n1 × 256 × 256\n(chưa sigmoid)", "#fde0dd", bold=True, fontsize=8.0)
    arrow(ax, dec_x + bw, 5.45, 12.10, 5.45, color="#222")

    for i, y in enumerate(levels_y):
        etitle, ecol = enc_specs[i]
        dtitle, dcol = dec_specs[i]
        draw_box(ax, enc_x, y, bw, bh, etitle, ecol, text_color="#fff" if i == 3 else "#111", bold=(i == 0))
        draw_box(ax, dec_x, y, bw, bh, dtitle, dcol, text_color="#fff" if i == 3 else "#111", bold=(i == 0))

        skip_lbl = "skip connection: torch.cat(dim=1)" if i == 0 else "torch.cat(dim=1)"
        arrow(
            ax, enc_x + bw, y + bh / 2, dec_x, y + bh / 2,
            color="#555555", ls="--", lw=1.25,
            label=skip_lbl, ly=0.15, fontsize=7.8,
        )

        if i < 3:
            y_next = levels_y[i + 1]
            arrow(ax, enc_x + bw / 2, y, enc_x + bw / 2, y_next + bh,
                  color="#c51b7d", label="MaxPool 2×2", lx=-0.78, fontsize=7.6)
            arrow(ax, dec_x + bw / 2, y_next + bh, dec_x + bw / 2, y,
                  color="#d95f02", label="ConvTranspose 2×2", lx=0.98, fontsize=7.6)

    # Bottleneck
    bn_x, bn_y, bn_w, bn_h = 4.95, 0.92, 3.95, 0.72
    draw_box(
        ax, bn_x, bn_y, bn_w, bn_h,
        "Bottleneck (16 × 16)\nDoubleConv 512 → 1024 + Dropout2d(0.3)",
        "#fee08b", bold=True, fontsize=8.4,
    )
    arrow(ax, enc_x + bw / 2, levels_y[3], bn_x, bn_y + bn_h / 2,
          color="#c51b7d", label="MaxPool 2×2", lx=-0.62, ly=-0.13, fontsize=7.6)
    arrow(ax, bn_x + bn_w, bn_y + bn_h / 2, dec_x + bw / 2, levels_y[3],
          color="#d95f02", label="ConvTranspose 2×2", lx=0.72, ly=-0.13, fontsize=7.6)

    # Hộp chú thích đặt gọn phía dưới cùng
    note_m2 = (
        "• Khối DoubleConv (M1 tự cài): [Conv2d 3×3 (padding=1, bias=False) → BatchNorm2d → ReLU] × 2\n"
        "• M2 (U-Net-ResNet34, 24.44M tham số): thay nhánh Encoder bằng ResNet-34 pretrained ImageNet "
        "(stem 7×7 + 4 stage residual [64, 128, 256, 512], bottleneck 8×8);\n"
        "  giữ kết nối tắt đa tỉ lệ sang Decoder U-Net và đầu ra logits 1×256×256."
    )
    draw_box(ax, 0.85, 0.06, 12.90, 0.68, note_m2, "#f7f7f7", edgecolor="#888888", fontsize=7.8)

    fig.savefig(OUT, dpi=200)
    plt.close(fig)
    print(f"Saved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
