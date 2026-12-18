"""Tên mô hình, màu và kiểu chữ dùng chung cho mọi hình trong báo cáo.

- Tên: dùng tên mô hình chuẩn, KHÔNG dùng mã thí nghiệm nội bộ (E1, E2...) trên hình.
- Màu đi theo mô hình, giống nhau ở mọi hình. Ba màu chính đã kiểm tra mù màu; SAM dùng xám đậm vì là
  mô hình không huấn luyện. Tím chỉ dùng cho nhóm kích thước polyp trong hình dữ liệu.
"""
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/figures/report"  # PDF cho báo cáo + PNG xem nhanh

UNET, UNET_R34, SEGFORMER = "U-Net", "U-Net-ResNet34", "SegFormer-B2"
COL = {UNET: "#00b894", UNET_R34: "#257de0", SEGFORMER: "#f47230"}
SEGFORMER_SCRATCH_COL = "#f9b591"          # cùng kiến trúc SegFormer-B2, train từ đầu: cam nhạt
SAM_COL, SAM_NOISY_COL = "#4a525c", "#a3abb5"
SIZE_COL = ["#cfc6f7", "#9887ef", "#6a4ce2"]  # nhỏ → lớn
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 13, "text.color": TEXT, "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "pdf.fonttype": 42,
})


def fmt(v, nd=3):
    return f"{v:.{nd}f}".replace(".", ",")  # dấu thập phân kiểu Việt


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
