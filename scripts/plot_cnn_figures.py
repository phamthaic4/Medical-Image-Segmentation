"""Hình cho phần dữ liệu và U-Net / U-Net-ResNet34 (phần của Thái), cùng kiểu với các hình còn lại.

Xuất PDF + PNG vào results/figures/report/:
  data_polyp_size          phân bố diện tích polyp trên 1.000 ảnh, tô theo nhóm nhỏ / vừa / lớn
  unet_val_dice            val Dice theo epoch, 3 seed mỗi mô hình
  unet_dice_by_size        Dice test theo kích thước polyp (mean ± std, 3 seed)
  unet_per_image           Dice từng ảnh test: U-Net (ngang) vs U-Net-ResNet34 (dọc)

Chạy từ gốc repo:  python scripts/plot_cnn_figures.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fig_data
from fig_style import COL, GRID, ROOT, SIZE_COL, TEXT, TEXT2, UNET, UNET_R34, fmt, save

RUNS = {UNET: "E1_unet_scratch_bcedice", UNET_R34: "E2_unet_r34_bcedice"}  # tên run trong repo
A = ROOT / "results/a_track"


def clean(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def chart_data():
    d = pd.read_csv(ROOT / "results/eda_stats.csv")
    a = d["area_pct"].to_numpy()
    edges = np.arange(0, 85 + 1e-9, 2.5)  # 5% và 20% trùng mép cột nên mỗi cột chỉ thuộc một nhóm
    groups = [("Nhỏ (<5%)", a < 5, 0, 5), ("Vừa (5–20%)", (a >= 5) & (a <= 20), 5, 20),
              ("Lớn (>20%)", a > 20, 20, 85)]
    fig, ax = plt.subplots(figsize=(8, 4))
    for (lab, mask, _, _), c in zip(groups, SIZE_COL):
        ax.hist(a[mask], bins=edges, color=c, rwidth=0.9,  # khe hở bằng rwidth để cột 1 ảnh vẫn thấy
                label=f"{lab}: {int(mask.sum())} ảnh")
    ax.set_xlim(0, 85)
    ax.set_xticks([0, 5, 20, 40, 60, 80], ["0", "5", "20", "40", "60", "80"])
    ax.set_xlabel("Diện tích polyp (% diện tích ảnh)")
    ax.set_ylabel("Số ảnh")
    clean(ax)
    ax.legend(frameon=False, loc="upper right")
    save(fig, "data_polyp_size")
    print("nhóm:", [int(g[1].sum()) for g in groups], "tổng", len(a))


def chart_val_dice():
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for m, run in RUNS.items():
        for s in range(3):
            g = pd.read_csv(A / f"logs/{run}_s{s}/log.csv")
            ax.plot(g["epoch"] + 1, g["val_dice"], color=COL[m], lw=1.8, alpha=0.75, label=m if s == 0 else None)
    ax.set_ylim(0.4, 0.95)
    ax.set_yticks(np.arange(0.4, 0.91, 0.1), [fmt(t, 1) for t in np.arange(0.4, 0.91, 0.1)])
    ax.set_xlim(0, 92)
    ax.set_xlabel("Epoch (mỗi đường là một seed)")
    ax.set_ylabel("Dice trên tập validation")
    clean(ax)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "unet_val_dice")


def chart_size():
    df = fig_data.results()
    groups = [("small", "Nhỏ\n18 ảnh"), ("medium", "Vừa\n57 ảnh"), ("large", "Lớn\n25 ảnh")]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    w = 0.36
    for i, (m, exp) in enumerate([(UNET, "E1"), (UNET_R34, "E2")]):
        for g, (k, _) in enumerate(groups):
            x, v, s = g + (i - 0.5) * w, df.loc[exp, f"dice_{k}_mean"], df.loc[exp, f"dice_{k}_std"]
            ax.bar(x, v, w, color=COL[m], edgecolor="white", linewidth=2, label=m if g == 0 else None)
            ax.errorbar(x, v, yerr=s, color=TEXT, capsize=3, lw=1.2)
            ax.text(x, v + s + 0.004, fmt(v), ha="center", va="bottom", fontsize=12)
    ax.set_xticks(range(3), [g[1] for g in groups])
    ax.set_ylim(0.75, 0.95)
    ax.set_yticks([0.75, 0.8, 0.85, 0.9, 0.95], ["0,75", "0,80", "0,85", "0,90", "0,95"])
    ax.set_ylabel("Dice test")
    clean(ax)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "unet_dice_by_size")


def chart_per_image():
    d = {m: pd.concat([pd.read_csv(A / f"test/{run}_s{s}/per_image.csv").set_index("id")["dice"]
                       for s in range(3)], axis=1).mean(axis=1) for m, run in RUNS.items()}
    x, y = d[UNET], d[UNET_R34].reindex(d[UNET].index)
    assert len(x) == 100 and y.notna().all()
    up = y > x
    n_up, n_dn = int(up.sum()), int((y < x).sum())
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", zorder=1)
    for mask, m in ((up, UNET_R34), (~up, UNET)):
        ax.scatter(x[mask], y[mask], s=52, color=COL[m], edgecolor="white", linewidth=1, alpha=0.9, zorder=3)
    ax.text(0.04, 0.95, f"{UNET_R34} tốt hơn\n{n_up} ảnh", va="top", fontsize=13)
    ax.text(0.97, 0.05, f"{UNET} tốt hơn\n{n_dn} ảnh", ha="right", fontsize=13)
    t = np.arange(0, 1.01, 0.2)
    ax.set(xlim=(0, 1.01), ylim=(0, 1.01), xlabel=f"Dice của {UNET}", ylabel=f"Dice của {UNET_R34}")
    lab = ["0"] + [fmt(v, 1) for v in t[1:]]
    ax.set_xticks(t, lab)
    ax.set_yticks(t, lab)
    ax.tick_params(pad=7)
    ax.set_aspect("equal")
    clean(ax, "both")
    save(fig, "unet_per_image")
    print("tốt hơn:", n_up, n_dn, "| TB", round(x.mean(), 4), round(y.mean(), 4))


if __name__ == "__main__":
    chart_data(); chart_val_dice(); chart_size(); chart_per_image()
