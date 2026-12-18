"""Biểu đồ so sánh SAM zero-shot với 4 mô hình đã huấn luyện, cho slide.

Số liệu tính thẳng từ kết quả từng ảnh (fig_data.py), xuất PDF + PNG vào
results/figures/report/:
  sam_vs_models_dice     Dice test (mean ± std) của 7 cấu hình
  sam_vs_models_size     Dice theo kích thước polyp (nhỏ / vừa / lớn)
  sam_vs_models_pr       Precision – Recall
  sam_boxpred_vs_model   SAM nhận hộp từ dự đoán của mô hình, so với chính mô hình đó

Trên hình chỉ dùng tên mô hình chuẩn; mã E1..E6 dưới đây chỉ là khoá tra số liệu.
Chạy từ gốc repo:  python scripts/plot_sam_vs_models.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

import fig_data
from fig_style import (COL, GRID, OUT, SAM_COL, SAM_NOISY_COL, SEGFORMER, SEGFORMER_SCRATCH_COL, TEXT, TEXT2,
                       UNET, UNET_R34, fmt, save)

df = fig_data.results()

# (khoá, nhãn, màu)
ROWS = [
    ("E1", f"{UNET} (train từ đầu)", COL[UNET]),
    ("E2", f"{UNET_R34} (pretrained)", COL[UNET_R34]),
    ("E3", f"{SEGFORMER} (pretrained)", COL[SEGFORMER]),
    ("E4", f"{SEGFORMER} (train từ đầu)", SEGFORMER_SCRATCH_COL),
    ("E6_box", "SAM, hộp ground truth", SAM_COL),
    ("E6_box_noisy", "SAM, hộp lệch ±10%", SAM_COL),
    ("E6_point", "SAM, một điểm", SAM_COL),
]


def chart_dice():
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ys = [7.5, 6.5, 5.5, 4.5, 3, 2, 1]  # khoảng hở tách mô hình đã huấn luyện và SAM
    for y, (exp, _, color) in zip(ys, ROWS):
        m, s = df.loc[exp, "test_dice_mean"], df.loc[exp, "test_dice_std"]
        ax.barh(y, m, height=0.7, color=color)
        if pd.notna(s):
            ax.errorbar(m, y, xerr=s, color=TEXT, capsize=4, lw=1.4)
        ax.text(m + (s if pd.notna(s) else 0) + 0.012, y, fmt(m), va="center", fontsize=13)
    ax.set_yticks(ys, [r[1] for r in ROWS], color=TEXT)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0,2", "0,4", "0,6", "0,8", "1,0"])
    ax.set_xlabel("Dice test")
    ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "sam_vs_models_dice")


def chart_size():
    series = [("E2", UNET_R34, COL[UNET_R34]), ("E3", SEGFORMER, COL[SEGFORMER]),
              ("E6_box", "SAM, hộp ground truth", SAM_COL), ("E6_box_noisy", "SAM, hộp lệch ±10%", SAM_NOISY_COL)]
    groups = [("small", "Nhỏ\n18 ảnh"), ("medium", "Vừa\n57 ảnh"), ("large", "Lớn\n25 ảnh")]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    w = 0.21
    for i, (exp, label, color) in enumerate(series):
        for g, (key, _) in enumerate(groups):
            x = g + (i - 1.5) * w
            m, s = df.loc[exp, f"dice_{key}_mean"], df.loc[exp, f"dice_{key}_std"]
            ax.bar(x, m, width=w, color=color, edgecolor="white", linewidth=2, label=label if g == 0 else None)
            if pd.notna(s):
                ax.errorbar(x, m, yerr=s, color=TEXT, capsize=3, lw=1.2)
            ax.text(x, m + (s if pd.notna(s) else 0) + 0.006, fmt(m), ha="center", fontsize=11)
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.set_ylim(0.7, 1.0)
    ax.set_yticks([0.7, 0.8, 0.9, 1.0], ["0,7", "0,8", "0,9", "1,0"])
    ax.set_ylabel("Dice test")
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=12, columnspacing=1.4)
    save(fig, "sam_vs_models_size")


def chart_pr():
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    # nhãn đặt lệch để không đè nhau: (dx, dy, canh ngang)
    place = {"E1": (-10, -5, "right"), "E2": (10, -5, "left"), "E3": (-4, 11, "center"), "E4": (-10, -5, "right"),
             "E6_box": (-10, 6, "right"), "E6_box_noisy": (-10, -4, "right"), "E6_point": (10, -4, "left")}
    short = {"E1": UNET, "E2": UNET_R34}  # chỉ có một bản nên không cần ghi cách khởi tạo
    for exp, label, color in ROWS:
        r, p = df.loc[exp, "recall_mean"], df.loc[exp, "precision_mean"]
        dx, dy, ha = place[exp]
        ax.scatter(r, p, s=120, color=color, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(short.get(exp, label), (r, p), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=12)
    ax.set_xlim(0.55, 1.05); ax.set_ylim(0.80, 1.0)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0], ["0,6", "0,7", "0,8", "0,9", "1,0"])
    ax.set_yticks([0.80, 0.85, 0.90, 0.95, 1.0], ["0,80", "0,85", "0,90", "0,95", "1,00"])
    ax.set_xlabel("Recall (ít bỏ sót →)")
    ax.set_ylabel("Precision (ít vẽ thừa →)")
    ax.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.tick_params(length=0)
    save(fig, "sam_vs_models_pr")


# SAM nhận hộp từ DỰ ĐOÁN của mô hình (không dùng mask thật).
# Checkpoint chính thức của nhóm: U-Net-ResNet34 seed 2, hai bản SegFormer-B2 seed 0.
BOXPRED = [("E2_unet_r34_bcedice_s2", f"{UNET_R34}\n(pretrained)", COL[UNET_R34]),
           ("E3_segformer_b2_pre_bcedice_s0", f"{SEGFORMER}\n(pretrained)", COL[SEGFORMER]),
           ("E4_segformer_scratch_bcedice_s0", f"{SEGFORMER}\n(train từ đầu)", SEGFORMER_SCRATCH_COL)]


def chart_boxpred():
    groups = [("all", "Tất cả"), ("small", "Nhỏ"), ("medium", "Vừa"), ("large", "Lớn")]
    fig, axes = plt.subplots(1, len(BOXPRED), figsize=(13, 4.2), sharey=True)
    w = 0.4
    for ax, (run, title, color) in zip(axes, BOXPRED):
        tab = fig_data.boxpred(run)
        for i, (col, c) in enumerate([("src_dice", color), ("dice", SAM_COL)]):
            xs = [g + (i - 0.5) * w for g in range(len(groups))]
            vals = [tab.loc[k, col] for k, _ in groups]
            ax.bar(xs, vals, w, color=c, edgecolor="white", linewidth=2)
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.004, fmt(v), ha="center", fontsize=10)
        ax.set_title(title, fontsize=13, color=TEXT)
        ax.set_xticks(range(len(groups)), [g[1] for g in groups])
        ax.tick_params(length=0)
        ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(0.65, 0.97)
    t = np.arange(0.65, 0.951, 0.1)
    axes[0].set_yticks(t, [fmt(v, 2) for v in t])
    axes[0].set_ylabel("Dice test")
    from matplotlib.legend_handler import HandlerTuple
    model_key = tuple(Patch(color=c) for _, _, c in BOXPRED)
    fig.legend([model_key, Patch(color=SAM_COL)], ["Mô hình tự dự đoán", "SAM vẽ lại trong hộp của mô hình"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)}, handlelength=3,
               loc="upper center", ncol=2, frameon=False, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "sam_boxpred_vs_model")


if __name__ == "__main__":
    chart_dice(); chart_size(); chart_pr(); chart_boxpred()
    print("Đã lưu 4 hình (PDF + PNG) vào", OUT)
