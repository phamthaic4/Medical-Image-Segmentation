"""Sinh bộ hình và bảng phân tích lỗi phần A (E1 U-Net scratch vs E2 U-Net-R34).

Đầu vào:
- runs/E1_unet_scratch_bcedice_s{0,1,2}/log.csv
- runs/E2_unet_r34_bcedice_s{0,1,2}/log.csv
- results/results.csv, results/a_track/test/*/per_image.csv
- server/checkpoints/unet_best.pth, server/checkpoints/unet_r34_best.pth (để vẽ lưới dự đoán)
- data/raw/Kvasir-SEG/{images,masks}/

Đầu ra:
- results/figures/a_track/e1_e2_curves.png
- results/figures/a_track/table_2x2_and_sizes.png
- results/figures/a_track/e1_e2_qualitative.png
- results/a_track/worst10_cnn.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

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

from src.models import build_model
from src.transforms import get_eval_tf

FIG_DIR = ROOT / "results/figures/a_track"
A_DIR = ROOT / "results/a_track"
RUNS_DIR = ROOT / "runs"


def plot_learning_curves() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    styles = [
        ("E1_unet_scratch_bcedice", "E1: U-Net scratch", "#d95f02"),
        ("E2_unet_r34_bcedice", "E2: U-Net-R34 (pre)", "#1b9e77"),
    ]
    metrics = [
        ("train_loss", "Train Loss (BCE+Dice)"),
        ("val_loss", "Validation Loss"),
        ("val_dice", "Validation Dice"),
    ]
    for exp, label, color in styles:
        for seed in (0, 1, 2):
            log_path = RUNS_DIR / f"{exp}_s{seed}" / "log.csv"
            if not log_path.exists():
                continue
            df = pd.read_csv(log_path)
            ep = df["epoch"].to_numpy() + 1
            for ax, (col, title) in zip(axes, metrics):
                lbl = f"{label} (3 seed)" if seed == 0 else None
                ax.plot(ep, df[col], color=color, alpha=0.85 if seed == 0 else 0.45,
                        linewidth=1.8 if seed == 0 else 1.2, label=lbl)
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_xlabel("Epoch")
                ax.grid(alpha=0.25)
    axes[2].set_ylim(0.45, 0.96)
    axes[2].legend(loc="lower right", frameon=True)
    out = FIG_DIR / "e1_e2_curves.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


def plot_2x2_and_sizes() -> None:
    res = pd.read_csv(ROOT / "results/results.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)

    # Panel 1: Bảng 2x2 (CNN vs Transformer x Scratch vs Pretrained)
    def stats(pattern: str):
        sub = res[res["run"].astype(str).str.match(pattern)]["test_dice"].astype(float)
        return float(sub.mean()), float(sub.std(ddof=1))

    e1_m, e1_s = stats(r"^E1_unet_scratch_bcedice_s\d+$")
    e2_m, e2_s = stats(r"^E2_unet_r34_bcedice_s\d+$")
    e4_m, e4_s = stats(r"^E4_segformer_scratch_.*_s\d+_ep\d+$")
    e3_m, e3_s = stats(r"^E3_segformer_pre_.*_s\d+_ep\d+$")

    x = np.arange(2)
    w = 0.34
    b1 = ax1.bar(x - w / 2, [e1_m, e4_m], w, yerr=[e1_s, e4_s], capsize=4,
                 label="Train từ đầu (Scratch)", color="#fc8d62", edgecolor="#333", linewidth=0.7)
    b2 = ax1.bar(x + w / 2, [e2_m, e3_m], w, yerr=[e2_s, e3_s], capsize=4,
                 label="Pretrained (ImageNet)", color="#66c2a5", edgecolor="#333", linewidth=0.7)
    ax1.set_xticks(x, ["CNN\n(U-Net / U-Net-R34)", "Transformer\n(SegFormer-B2)"])
    ax1.set_ylabel("Test Dice (mean ± std, 3 seed)")
    ax1.set_ylim(0.72, 0.96)
    ax1.set_title("Bảng 2×2: Kiến trúc × Pretraining", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)
    for bars, errs in [(b1, [e1_s, e4_s]), (b2, [e2_s, e3_s])]:
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + err + 0.005,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: E1 vs E2 theo kích thước polyp
    def size_stats(prefix: str):
        vals = {k: [] for k in ("small", "medium", "large")}
        for s in (0, 1, 2):
            df = pd.read_csv(A_DIR / "test" / f"{prefix}_s{s}" / "per_image.csv")
            f = df["foreground_fraction"]
            vals["small"].append(df.loc[f < 0.05, "dice"].mean())
            vals["medium"].append(df.loc[(f >= 0.05) & (f < 0.20), "dice"].mean())
            vals["large"].append(df.loc[f >= 0.20, "dice"].mean())
        means = [float(np.mean(vals[k])) for k in ("small", "medium", "large")]
        stds = [float(np.std(vals[k], ddof=1)) for k in ("small", "medium", "large")]
        return means, stds

    e1_sz_m, e1_sz_s = size_stats("E1_unet_scratch_bcedice")
    e2_sz_m, e2_sz_s = size_stats("E2_unet_r34_bcedice")

    x2 = np.arange(3)
    b3 = ax2.bar(x2 - w / 2, e1_sz_m, w, yerr=e1_sz_s, capsize=4,
                 label="E1: U-Net scratch", color="#d95f02", alpha=0.88, edgecolor="#333", linewidth=0.7)
    b4 = ax2.bar(x2 + w / 2, e2_sz_m, w, yerr=e2_sz_s, capsize=4,
                 label="E2: U-Net-R34 (pre)", color="#1b9e77", alpha=0.88, edgecolor="#333", linewidth=0.7)
    ax2.set_xticks(x2, ["Nhỏ (<5%)\n(n=18)", "Vừa (5–20%)\n(n=57)", "Lớn (≥20%)\n(n=25)"])
    ax2.set_ylabel("Test Dice (mean ± std, 3 seed)")
    ax2.set_ylim(0.72, 0.98)
    ax2.set_title("E1 vs E2 theo nhóm kích thước polyp", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="lower right", frameon=True)
    for bars, errs in [(b3, e1_sz_s), (b4, e2_sz_s)]:
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + err + 0.005,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    out = FIG_DIR / "table_2x2_and_sizes.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


def build_error_table() -> pd.DataFrame:
    e1_dfs = [pd.read_csv(A_DIR / "test" / f"E1_unet_scratch_bcedice_s{s}" / "per_image.csv").set_index("id")
              for s in (0, 1, 2)]
    e2_dfs = [pd.read_csv(A_DIR / "test" / f"E2_unet_r34_bcedice_s{s}" / "per_image.csv").set_index("id")
              for s in (0, 1, 2)]

    df = pd.DataFrame(index=e2_dfs[0].index)
    df["area_pct"] = (e2_dfs[0]["foreground_fraction"] * 100.0).round(2)
    df["size_group"] = np.where(df["area_pct"] < 5.0, "small", np.where(df["area_pct"] < 20.0, "medium", "large"))
    df["e1_dice_mean"] = pd.concat([d["dice"] for d in e1_dfs], axis=1).mean(axis=1).round(4)
    df["e1_dice_std"] = pd.concat([d["dice"] for d in e1_dfs], axis=1).std(axis=1, ddof=1).round(4)
    df["e2_dice_mean"] = pd.concat([d["dice"] for d in e2_dfs], axis=1).mean(axis=1).round(4)
    df["e2_dice_std"] = pd.concat([d["dice"] for d in e2_dfs], axis=1).std(axis=1, ddof=1).round(4)
    df["e2_minus_e1"] = (df["e2_dice_mean"] - df["e1_dice_mean"]).round(4)
    df = df.sort_values("e2_dice_mean").reset_index()

    worst10 = df.head(10)
    worst10.to_csv(A_DIR / "worst10_cnn.csv", index=False)
    print(f"Saved {(A_DIR / 'worst10_cnn.csv').relative_to(ROOT)}")
    return df


def _load_ckpt_model(name: str, ckpt_path: Path) -> torch.nn.Module:
    kw = {"encoder_weights": None} if name == "unet_r34" else {}
    model = build_model(name, **kw)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    return model


def _tp_fp_fn_overlay(img_rgb_01: np.ndarray, pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = img_rgb_01.copy()
    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt
    out[tp] = 0.50 * out[tp] + 0.50 * np.array([0.1, 0.85, 0.25])   # xanh lá: TP
    out[fp] = 0.45 * out[fp] + 0.55 * np.array([0.95, 0.15, 0.15])  # đỏ: FP
    out[fn] = 0.45 * out[fn] + 0.55 * np.array([1.0, 0.85, 0.1])    # vàng: FN
    return np.clip(out, 0.0, 1.0)


@torch.inference_mode()
def plot_qualitative(ranked_df: pd.DataFrame) -> None:
    img_root = ROOT / "data/raw/Kvasir-SEG"
    ckpt_e1 = ROOT / "server/checkpoints/unet_best.pth"
    ckpt_e2 = ROOT / "server/checkpoints/unet_r34_best.pth"
    if not (img_root / "images").is_dir() or not ckpt_e1.exists() or not ckpt_e2.exists():
        print("[bỏ qua] Thiếu ảnh Kvasir-SEG hoặc checkpoint để vẽ lưới định tính.")
        return

    # Chọn 6 ca tệ nhất theo E2 + 2 ca tốt nhất để đối chiếu
    selected = pd.concat([ranked_df.head(6), ranked_df.tail(2)], ignore_index=True)
    m_e1 = _load_ckpt_model("unet", ckpt_e1)
    m_e2 = _load_ckpt_model("unet_r34", ckpt_e2)
    tf = get_eval_tf(256)

    n = len(selected)
    fig, axes = plt.subplots(n, 4, figsize=(12.5, 2.75 * n), constrained_layout=True)

    for r, row in selected.iterrows():
        img_id = row["id"]
        pil_img = Image.open(img_root / "images" / f"{img_id}.jpg").convert("RGB")
        pil_msk = Image.open(img_root / "masks" / f"{img_id}.jpg").convert("L")
        img_256 = np.array(pil_img.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
        gt_256 = np.array(pil_msk.resize((256, 256), Image.NEAREST)) > 127

        sample = tf(image=np.array(pil_img), mask=(np.array(pil_msk) > 127).astype(np.uint8))
        x = sample["image"].unsqueeze(0).float()

        p1 = (torch.sigmoid(m_e1(x))[0, 0].numpy() >= 0.5)
        p2 = (torch.sigmoid(m_e2(x))[0, 0].numpy() >= 0.5)

        def _dice(p, g):
            inter = (p & g).sum()
            return (2.0 * inter + 1e-7) / (p.sum() + g.sum() + 1e-7)

        d1 = _dice(p1, gt_256)
        d2 = _dice(p2, gt_256)
        ov1 = _tp_fp_fn_overlay(img_256, p1, gt_256)
        ov2 = _tp_fp_fn_overlay(img_256, p2, gt_256)

        tag = "Ca khó" if r < 6 else "Ca tốt"
        titles = [
            f"[{tag}] {img_id[:12]}…\nDiện tích: {row['area_pct']:.1f}% ({row['size_group']})",
            "Ground Truth",
            f"E1 U-Net scratch\nDice={d1:.3f} (3-seed: {row['e1_dice_mean']:.3f})",
            f"E2 U-Net-R34 (pre)\nDice={d2:.3f} (3-seed: {row['e2_dice_mean']:.3f})",
        ]
        panels = [img_256, gt_256, ov1, ov2]
        for ax, panel, title in zip(axes[r], panels, titles):
            ax.imshow(panel, cmap="gray" if panel.ndim == 2 else None)
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    fig.suptitle(
        "Phân tích định tính CNN (E1 vs E2): 6 ca khó nhất + 2 ca tốt nhất | TP: xanh lá, FP: đỏ, FN: vàng",
        fontsize=12, fontweight="bold",
    )
    out = FIG_DIR / "e1_e2_qualitative.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved {out.relative_to(ROOT)}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_learning_curves()
    plot_2x2_and_sizes()
    ranked = build_error_table()
    plot_qualitative(ranked)


if __name__ == "__main__":
    main()
