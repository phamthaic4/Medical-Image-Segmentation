"""So sánh hàm loss trên ba mô hình: U-Net (tự cài), U-Net-ResNet34 và SegFormer-B2 (phần C).

    python scripts/analyze_loss_models.py

Đọc (chỉ đọc, không train lại):
- results/results.csv                                  : 1 dòng / run
- U-Net tự cài BCE+Dice: results/a_track/test/E1_unet_scratch_bcedice_s{0,1,2}/per_image.csv (= E1 của A)
               loss khác: results/c_track/test/E5_unet_scratch_{loss}_s{0,1,2}/per_image.csv
- U-Net-R34   BCE+Dice : results/a_track/test/E2_unet_r34_bcedice_s{0,1,2}/per_image.csv  (= E2 của A)
              loss khác: results/c_track/test/E5_unet_r34_{loss}_s{0,1,2}/per_image.csv
- SegFormer-B2 (4 loss): results/c_track/test/E5_segformer_b2_{loss}_s{0,1,2}/per_image.csv
  (cả 4 loss train bằng src/train.py, cùng pipeline; KHÔNG dùng E3 của B vì E3 train bằng tracks/long.
   Số chính thức của SegFormer-B2 trong bảng 2×2 vẫn là E3 — xem results/results_final.csv)
Mô hình nào chưa đủ 4 loss × 3 seed thì bị bỏ qua (in cảnh báo), nên chạy được cả khi hàng đợi chưa xong.

Ghi:
- results/c_track/table_e5_models.csv / .md   : mean ± std qua 3 seed, theo mô hình × loss
- results/c_track/stats_e5_models.csv          : kiểm định theo cặp
- results/figures/report/loss_*.pdf (+ .png xem nhanh): hình tối giản cho Overleaf

Thống kê theo đúng quy ước của scripts/build_results_final.py: Dice mỗi ảnh = trung bình qua seed,
Wilcoxon signed-rank hai phía trên 100 ảnh test, Holm cho cả họ so sánh, CI 95% bootstrap theo ảnh.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_results_final import N_BOOT, holm, load_per_image, size_dice  # noqa: E402
from fig_style import COL, GRID, SEGFORMER, TEXT, UNET, UNET_R34, save  # noqa: E402
from fig_style import fmt as vn  # noqa: E402

RES = ROOT / "results"
OUT = RES / "c_track"
FIG = ROOT / "results" / "figures" / "report"
SEEDS = (0, 1, 2)

LOSSES = [("bcedice", "BCE+Dice"), ("dice", "Dice"), ("focal", "Focal"), ("tversky", "Tversky")]
# (mã, nhãn, mô tả cho bảng)
ALL_MODELS = [("scratch", UNET, "train từ đầu, LR 3e-4, tối đa 100 epoch, batch 16"),
              ("unet", UNET_R34, "pretrained ImageNet, LR 1e-4, tối đa 100 epoch, batch 16"),
              ("segformer", SEGFORMER, "pretrained ImageNet, LR 3e-4, 40 epoch, batch 4; "
                                            "mốc BCE+Dice chạy lại bằng src/train.py")]


def run_name(model: str, loss: str, seed: int) -> str:
    if model == "scratch":
        return f"E1_unet_scratch_bcedice_s{seed}" if loss == "bcedice" else f"E5_unet_scratch_{loss}_s{seed}"
    if model == "unet":
        return f"E2_unet_r34_bcedice_s{seed}" if loss == "bcedice" else f"E5_unet_r34_{loss}_s{seed}"
    return f"E5_segformer_b2_{loss}_s{seed}"


def per_image_file(run: str) -> Path:
    track = "a_track" if run.startswith(("E1_", "E2_")) else "c_track"
    return RES / track / "test" / run / "per_image.csv"


def available_models():
    out = []
    for m, lab, desc in ALL_MODELS:
        missing = [run_name(m, l, s) for l, _ in LOSSES for s in SEEDS if not per_image_file(run_name(m, l, s)).exists()]
        if missing:
            print(f"[bỏ qua] {lab}: thiếu {len(missing)} run ({', '.join(missing[:3])}{'…' if len(missing) > 3 else ''})")
        else:
            out.append((m, lab, desc))
    return out


def load(models):
    res = pd.read_csv(RES / "results.csv").drop_duplicates("run", keep="last").set_index("run")
    rows, per_img = [], {}
    for m, m_lab, _ in models:
        for l, l_lab in LOSSES:
            runs = [run_name(m, l, s) for s in SEEDS]
            dfs = load_per_image([per_image_file(r) for r in runs])
            per_img[(m, l)] = pd.concat([d["dice"] for d in dfs], axis=1).mean(axis=1)
            sizes = np.array([size_dice(d) for d in dfs])  # seed × (nhỏ, vừa, lớn)
            r = res.loc[runs]
            row = dict(model=m_lab, loss=l_lab, n_seeds=len(runs))
            for col in ("test_dice", "test_iou", "precision", "recall", "epochs"):
                row[f"{col}_mean"], row[f"{col}_std"] = r[col].mean(), r[col].std(ddof=1)
            for i, g in enumerate(("small", "medium", "large")):
                row[f"dice_{g}_mean"], row[f"dice_{g}_std"] = sizes[:, i].mean(), sizes[:, i].std(ddof=1)
            rows.append(row)
    return pd.DataFrame(rows), per_img


def paired(per_img, models):
    codes = [m for m, _, _ in models]
    comps = []
    for m, m_lab, _ in models:  # trong cùng mô hình: mỗi loss so với BCE+Dice
        for l, l_lab in LOSSES[1:]:
            comps.append(((m, l), (m, "bcedice"), f"{m_lab}: {l_lab} − BCE+Dice"))
    if {"segformer", "unet"} <= set(codes):  # cùng loss: hai mô hình pretrained với nhau
        for l, l_lab in LOSSES:
            comps.append((("segformer", l), ("unet", l), f"{l_lab}: {SEGFORMER} − {UNET_R34}"))
    rng = np.random.default_rng(0)
    rows = []
    for a, b, label in comps:
        da, db = per_img[a], per_img[b]
        assert set(da.index) == set(db.index)
        d = (da - db.loc[da.index]).to_numpy()
        boot = rng.choice(d, size=(N_BOOT, d.size), replace=True).mean(axis=1)
        rows.append(dict(comparison=label, dice_a=da.mean(), dice_b=db.mean(), diff_mean=d.mean(),
                         ci_low=np.percentile(boot, 2.5), ci_high=np.percentile(boot, 97.5),
                         diff_median=np.median(d), a_wins=int((d > 0).sum()), b_wins=int((d < 0).sum()),
                         p_raw=wilcoxon(d, zero_method="wilcox").pvalue))
    st = pd.DataFrame(rows)
    st["p_holm"] = holm(st["p_raw"].tolist())
    return st


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def pmf(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


# ── hình tối giản ───────────────────────────────────────────────────────
# Tên, màu, kiểu chữ dùng chung với các hình khác: scripts/fig_style.py
plt.rcParams.update({"font.size": 11, "axes.spines.left": False})


def nice_range(lo, hi, step):
    return math.floor(lo / step) * step, math.ceil(hi / step) * step


def grouped_columns(tab, models, col, ylabel, name, step=0.02):
    n = len(models)
    fig, ax = plt.subplots(figsize=(6.4 if n <= 2 else 7.2, 3.3))
    x = np.arange(len(LOSSES))
    w = 0.8 / n
    lo = (tab[f"{col}_mean"] - tab[f"{col}_std"]).min() - step / 2
    hi = (tab[f"{col}_mean"] + tab[f"{col}_std"]).max() + step
    ylim = nice_range(lo, hi, step)
    for i, (_, m_lab, _) in enumerate(models):
        sub = tab[tab["model"] == m_lab].set_index("loss").loc[[l for _, l in LOSSES]]
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, sub[f"{col}_mean"], w, color=COL[m_lab], label=m_lab, edgecolor="white", linewidth=2,
               zorder=2)
        ax.errorbar(xs, sub[f"{col}_mean"], yerr=sub[f"{col}_std"], fmt="none", ecolor=TEXT, elinewidth=1,
                    capsize=2.5, zorder=3)
        for xi, m, s in zip(xs, sub[f"{col}_mean"], sub[f"{col}_std"]):
            ax.text(xi, m + s + (ylim[1] - ylim[0]) * 0.012, vn(m), ha="center", va="bottom",
                    fontsize=9 if n <= 2 else 7.5)
    ax.set_xticks(x, [l for _, l in LOSSES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(*ylim)
    ticks = np.arange(ylim[0], ylim[1] + 1e-9, step * (2 if (ylim[1] - ylim[0]) / step > 8 else 1))
    ax.set_yticks(ticks, [vn(t, 2) for t in ticks])
    ax.tick_params(axis="y", length=0)
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, ncol=n, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, name)


def place_labels(fig, ax, sub):
    """Đặt nhãn loss cạnh từng điểm, thử lần lượt vài vị trí để nhãn không đè nhãn khác, không đè điểm
    và không tràn khỏi ô (các điểm U-Net-ResNet34 nằm rất sát nhau)."""
    tries = [(6, 4, "left", "bottom"), (0, 7, "center", "bottom"), (-6, 4, "right", "bottom"),
             (6, -4, "left", "top"), (0, -7, "center", "top"), (-6, -4, "right", "top")]
    fig.canvas.draw()
    r_ = fig.canvas.get_renderer()
    box_ax = ax.get_window_extent(r_)
    pts = [ax.transData.transform((r["recall_mean"], r["precision_mean"])) for _, r in sub.iterrows()]
    taken = []
    for l, r in sub.iterrows():
        for dx, dy, ha, va in tries:
            ann = ax.annotate(l, (r["recall_mean"], r["precision_mean"]), xytext=(dx, dy),
                              textcoords="offset points", fontsize=8.5, ha=ha, va=va, color=TEXT)
            bb = ann.get_window_extent(r_).expanded(1.05, 1.1)
            hit_pt = any(bb.x0 - 4 < x < bb.x1 + 4 and bb.y0 - 4 < y < bb.y1 + 4 for x, y in pts)
            inside = bb.x0 >= box_ax.x0 and bb.x1 <= box_ax.x1 and bb.y0 >= box_ax.y0 and bb.y1 <= box_ax.y1
            if inside and not hit_pt and not any(bb.overlaps(o) for o in taken):
                taken.append(bb)
                break
            ann.remove()
        else:  # không vị trí nào sạch: dùng vị trí đầu
            ax.annotate(l, (r["recall_mean"], r["precision_mean"]), xytext=(6, 4), textcoords="offset points",
                        fontsize=8.5, color=TEXT)


def pr_panels(tab, models):
    """Mỗi mô hình 1 ô (cùng trục): thấy ngay Focal → precision, Tversky → recall lặp lại ở mọi mô hình."""
    n = len(models)
    fig, axes = plt.subplots(1, n, figsize=(3.0 * n, 3.1), sharex=True, sharey=True, squeeze=False)
    lo_r, hi_r = tab["recall_mean"].min(), tab["recall_mean"].max()
    lo_p, hi_p = tab["precision_mean"].min(), tab["precision_mean"].max()
    pad_r, pad_p = (hi_r - lo_r) * 0.18, (hi_p - lo_p) * 0.18
    for ax, (_, m_lab, _) in zip(axes[0], models):
        sub = tab[tab["model"] == m_lab].set_index("loss").loc[[l for _, l in LOSSES]]
        ax.scatter(sub["recall_mean"], sub["precision_mean"], s=50, color=COL[m_lab], edgecolor="white",
                   linewidth=1.5, zorder=3)
        ax.set_xlim(lo_r - pad_r, hi_r + pad_r)
        ax.set_ylim(lo_p - pad_p, hi_p + pad_p)
        place_labels(fig, ax, sub)
        ax.set_title(m_lab, fontsize=11, color=TEXT)
        ax.grid(True, color=GRID, zorder=0)
        ax.tick_params(length=0, labelsize=9)
        ax.xaxis.set_major_formatter(lambda v, _: vn(v, 2))
        ax.yaxis.set_major_formatter(lambda v, _: vn(v, 2))
        ax.set_xlabel("Recall (ít bỏ sót →)", fontsize=9.5)
    axes[0, 0].set_ylabel("Precision (ít vẽ thừa →)", fontsize=9.5)
    fig.tight_layout()
    save(fig, "loss_precision_recall")


def main():
    models = available_models()
    tab, per_img = load(models)
    st = paired(per_img, models)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.round(4).to_csv(OUT / "table_e5_models.csv", index=False)
    st.round(5).to_csv(OUT / "stats_e5_models.csv", index=False)

    show = pd.DataFrame({
        "Mô hình": tab["model"], "Loss": tab["loss"],
        "Test Dice": [pmf(m, s) for m, s in zip(tab["test_dice_mean"], tab["test_dice_std"])],
        "Precision": [pmf(m, s) for m, s in zip(tab["precision_mean"], tab["precision_std"])],
        "Recall": [pmf(m, s) for m, s in zip(tab["recall_mean"], tab["recall_std"])],
        "Dice nhỏ": [pmf(m, s) for m, s in zip(tab["dice_small_mean"], tab["dice_small_std"])],
        "Dice lớn": [pmf(m, s) for m, s in zip(tab["dice_large_mean"], tab["dice_large_std"])],
        "Epoch": [f"{m:.1f}" for m in tab["epochs_mean"]],
    })
    sts = pd.DataFrame({
        "So sánh (A − B)": st["comparison"],
        "Chênh TB [CI 95%]": [f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
                              for d, lo, hi in zip(st["diff_mean"], st["ci_low"], st["ci_high"])],
        "Trung vị chênh": [f"{v:+.4f}" for v in st["diff_median"]],
        "A thắng / B thắng": [f"{a} / {b}" for a, b in zip(st["a_wins"], st["b_wins"])],
        "p (Holm)": [f"{p:.2g}" for p in st["p_holm"]],
    })
    names = ", ".join(lab for _, lab, _ in models)
    md = [f"# So sánh hàm loss trên {names} (tự sinh bởi scripts/analyze_loss_models.py)\n",
          "Test 100 ảnh, mean ± std qua 3 seed, aug basic, ảnh 256. Chỉ đổi hàm loss, mọi thứ khác giữ như mốc:\n",
          *[f"- {lab}: {desc}" for _, lab, desc in models], "",
          "Số chính thức của SegFormer-B2 (pretrained) trong bảng 2×2 là 0,892; mốc BCE+Dice ở đây (chạy lại) "
          "chỉ để so các loss trên cùng một pipeline.\n", to_md(show), "",
          f"## Kiểm định theo cặp (Wilcoxon hai phía trên Dice từng ảnh, Holm cho {len(st)} so sánh)\n",
          to_md(sts), ""]
    (OUT / "table_e5_models.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    grouped_columns(tab, models, "test_dice", "Dice test", "loss_dice_by_model")
    grouped_columns(tab, models, "dice_small", "Dice polyp nhỏ", "loss_dice_small_by_model", step=0.05)
    pr_panels(tab, models)
    print(f"Đã ghi {OUT / 'table_e5_models.md'} và hình trong {FIG}")


if __name__ == "__main__":
    main()
