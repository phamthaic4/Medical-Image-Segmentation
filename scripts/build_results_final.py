"""Tổng hợp kết quả cuối toàn nhóm và kiểm định thống kê theo cặp (dùng cho báo cáo cuối).

    python scripts/build_results_final.py

Đọc (chỉ đọc, không train/không suy luận lại):
- results/results.csv                         : 1 dòng / run (E1–E5, E7)
- results/sam/summary_E6.csv                  : SAM zero-shot (E6)
- CSV từng ảnh test:
    E1, E2      : results/a_track/test/{run}/per_image.csv
    E3, E4      : results/long/test_20261123/E{3,4}_s{seed}_test/per_image.csv
    E5, E7      : results/c_track/test/{run}/per_image.csv
    E6          : results/sam/per_image_E6_sam_vitb_*.csv

Ghi:
- results/results_final.csv   : mean ± std (qua seed) của mọi cấu hình + Dice theo nhóm kích thước polyp
- results/stats_paired.csv    : kiểm định Wilcoxon theo cặp trên Dice từng ảnh (100 ảnh test)
- results/stats_paired.md     : bảng Markdown để dán vào báo cáo

Quy ước thống kê:
- Với cấu hình nhiều seed, Dice của mỗi ảnh = trung bình qua các seed, rồi so sánh theo cặp
  trên cùng 100 ảnh test (đơn vị quan sát là ảnh, không phải seed).
- Wilcoxon signed-rank hai phía (scipy, zero_method="wilcox"); hiệu chỉnh Holm cho cả họ so sánh.
- Khoảng tin cậy 95% của chênh lệch Dice trung bình bằng bootstrap theo ảnh (10.000 lần, seed 0).
- Đây là phân tích hậu kiểm trên test cố định; không dùng để chọn mô hình hay siêu tham số.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SMALL, LARGE = 0.05, 0.20
N_BOOT = 10_000

# id, mô tả, pattern run trong results.csv, danh sách file per-image
CONFIGS: list[dict] = [
    dict(exp="E1", desc="U-Net scratch (M1), BCE+Dice, basic", owner="A",
         pattern=r"^E1_unet_scratch_bcedice_s\d+$",
         files=[RES / f"a_track/test/E1_unet_scratch_bcedice_s{s}/per_image.csv" for s in range(3)]),
    dict(exp="E2", desc="U-Net-R34 ImageNet (M2), BCE+Dice, basic", owner="A",
         pattern=r"^E2_unet_r34_bcedice_s\d+$",
         files=[RES / f"a_track/test/E2_unet_r34_bcedice_s{s}/per_image.csv" for s in range(3)]),
    dict(exp="E3", desc="SegFormer-B2 ImageNet (M3), BCE+Dice, basic", owner="B",
         pattern=r"^E3_segformer_pre_.*_s\d+_ep\d+$",
         files=[RES / f"long/test_20261123/E3_s{s}_test/per_image.csv" for s in range(3)]),
    dict(exp="E4", desc="SegFormer-B2 scratch (M4), BCE+Dice, basic", owner="B",
         pattern=r"^E4_segformer_scratch_.*_s\d+_ep\d+$",
         files=[RES / f"long/test_20261123/E4_s{s}_test/per_image.csv" for s in range(3)]),
    dict(exp="E5_dice", desc="U-Net-R34, Dice loss", owner="C",
         pattern=r"^E5_unet_r34_dice_s\d+$",
         files=[RES / f"c_track/test/E5_unet_r34_dice_s{s}/per_image.csv" for s in range(3)]),
    dict(exp="E5_focal", desc="U-Net-R34, Focal loss (gamma=2, alpha=0.25)", owner="C",
         pattern=r"^E5_unet_r34_focal_s\d+$",
         files=[RES / f"c_track/test/E5_unet_r34_focal_s{s}/per_image.csv" for s in range(3)]),
    dict(exp="E5_tversky", desc="U-Net-R34, Tversky loss (alpha=0.3, beta=0.7)", owner="C",
         pattern=r"^E5_unet_r34_tversky_s\d+$",
         files=[RES / f"c_track/test/E5_unet_r34_tversky_s{s}/per_image.csv" for s in range(3)]),
    dict(exp="E7_none", desc="U-Net-R34, BCE+Dice, aug none (seed 0)", owner="C",
         pattern=r"^E7_unet_r34_bcedice_augnone_s0$",
         files=[RES / "c_track/test/E7_unet_r34_bcedice_augnone_s0/per_image.csv"]),
    dict(exp="E7_basic", desc="U-Net-R34, BCE+Dice, aug basic (= E2 seed 0)", owner="A",
         pattern=r"^E2_unet_r34_bcedice_s0$",
         files=[RES / "a_track/test/E2_unet_r34_bcedice_s0/per_image.csv"]),
    dict(exp="E7_strong", desc="U-Net-R34, BCE+Dice, aug strong (seed 0)", owner="C",
         pattern=r"^E7_unet_r34_bcedice_augstrong_s0$",
         files=[RES / "c_track/test/E7_unet_r34_bcedice_augstrong_s0/per_image.csv"]),
    dict(exp="E6_box", desc="SAM ViT-B zero-shot, hộp GT (cận trên)", owner="C",
         pattern=None, sam_prompt="box",
         files=[RES / "sam/per_image_E6_sam_vitb_box.csv"]),
    dict(exp="E6_box_noisy", desc="SAM ViT-B zero-shot, hộp GT nhiễu ±10% (cận trên)", owner="C",
         pattern=None, sam_prompt="box_noisy",
         files=[RES / f"sam/per_image_E6_sam_vitb_box_noisy_s{s}.csv" for s in range(3)]),
    dict(exp="E6_point", desc="SAM ViT-B zero-shot, 1 điểm dương (cận trên)", owner="C",
         pattern=None, sam_prompt="point",
         files=[RES / "sam/per_image_E6_sam_vitb_point.csv"]),
]

# (A, B, câu hỏi) — chênh lệch = A − B
COMPARISONS = [
    ("E2", "E1", "Pretrain cho CNN"),
    ("E3", "E4", "Pretrain cho Transformer"),
    ("E1", "E4", "CNN vs Transformer khi train từ đầu"),
    ("E2", "E3", "CNN vs Transformer khi cùng pretrain"),
    ("E5_tversky", "E2", "Tversky vs BCE+Dice"),
    ("E5_focal", "E2", "Focal vs BCE+Dice"),
    ("E5_dice", "E2", "Dice vs BCE+Dice"),
    ("E7_strong", "E7_basic", "Aug strong vs basic (1 seed)"),
    ("E7_none", "E7_basic", "Aug none vs basic (1 seed)"),
    ("E6_box", "E2", "SAM hộp GT (cận trên) vs U-Net-R34"),
]


def pm(values) -> tuple[float, float]:
    v = pd.Series(values, dtype=float).dropna()
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else float("nan"))


def load_per_image(files: list[Path]) -> list[pd.DataFrame]:
    out = []
    for f in files:
        if not f.exists():
            raise FileNotFoundError(f"Thiếu {f.relative_to(ROOT)}")
        df = pd.read_csv(f)
        if "foreground_fraction" not in df.columns and "gt_area_frac" in df.columns:
            df = df.rename(columns={"gt_area_frac": "foreground_fraction"})
        out.append(df.set_index("id")[["dice", "iou", "precision", "recall", "foreground_fraction"]])
    ids = [set(d.index) for d in out]
    if any(s != ids[0] for s in ids) or len(ids[0]) != 100:
        raise ValueError(f"Tập ảnh không khớp 100 ảnh test: {[f.name for f in files]}")
    return out


def size_dice(df: pd.DataFrame) -> tuple[float, float, float]:
    f = df["foreground_fraction"]
    return (float(df.loc[f < SMALL, "dice"].mean()),
            float(df.loc[(f >= SMALL) & (f <= LARGE), "dice"].mean()),
            float(df.loc[f > LARGE, "dice"].mean()))


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def fmt(m: float, s: float, d: int = 4) -> str:
    return f"{m:.{d}f}" if np.isnan(s) else f"{m:.{d}f} ± {s:.{d}f}"


def main() -> None:
    res = pd.read_csv(RES / "results.csv")
    sam = pd.read_csv(RES / "sam/summary_E6.csv")

    rows, per_image_mean = [], {}
    for cfg in CONFIGS:
        dfs = load_per_image(cfg["files"])
        per_image_mean[cfg["exp"]] = pd.concat([d["dice"] for d in dfs], axis=1).mean(axis=1)
        sizes = np.array([size_dice(d) for d in dfs])  # seed × 3

        if cfg["pattern"] is not None:
            sub = res[res["run"].astype(str).str.match(cfg["pattern"])]
            if len(sub) != len(cfg["files"]):
                raise ValueError(f"{cfg['exp']}: {len(sub)} dòng results.csv nhưng {len(cfg['files'])} file per-image")
            metrics = {k: pm(sub[c]) for k, c in
                       [("dice", "test_dice"), ("iou", "test_iou"), ("precision", "precision"), ("recall", "recall")]}
            model, lr = str(sub["model"].iloc[0]), f"{float(sub['lr'].iloc[0]):g}"
            params = int(sub["params"].iloc[0])
            val = pm(sub["best_val_dice"])
            epochs = pm(sub["epochs"])
        else:
            sub = sam[sam["prompt"] == cfg["sam_prompt"]]
            metrics = {k: pm(sub[k]) for k in ("dice", "iou", "precision", "recall")}
            model, lr, params = "sam_vit_b", "", None  # không train, số tham số không lấy từ log
            val, epochs = (float("nan"), float("nan")), (float("nan"), float("nan"))

        # Kiểm tra chéo: trung bình per-image phải khớp số tổng hợp (sai số làm tròn ≤ 5e-4)
        cross = np.mean([d["dice"].mean() for d in dfs])
        if abs(cross - metrics["dice"][0]) > 5e-4:
            raise ValueError(f"{cfg['exp']}: per-image Dice {cross:.4f} lệch tổng hợp {metrics['dice'][0]:.4f}")

        rows.append({
            "experiment": cfg["exp"], "owner": cfg["owner"], "description": cfg["desc"], "model": model,
            "lr": lr, "n_seeds": len(dfs), "n_test": 100,
            "val_dice_mean": val[0], "val_dice_std": val[1],
            "test_dice_mean": metrics["dice"][0], "test_dice_std": metrics["dice"][1],
            "test_iou_mean": metrics["iou"][0], "test_iou_std": metrics["iou"][1],
            "precision_mean": metrics["precision"][0], "precision_std": metrics["precision"][1],
            "recall_mean": metrics["recall"][0], "recall_std": metrics["recall"][1],
            "dice_small_mean": sizes[:, 0].mean(), "dice_small_std": sizes[:, 0].std(ddof=1) if len(dfs) > 1 else np.nan,
            "dice_medium_mean": sizes[:, 1].mean(), "dice_medium_std": sizes[:, 1].std(ddof=1) if len(dfs) > 1 else np.nan,
            "dice_large_mean": sizes[:, 2].mean(), "dice_large_std": sizes[:, 2].std(ddof=1) if len(dfs) > 1 else np.nan,
            "epochs_mean": epochs[0], "params": params,
        })

    final = pd.DataFrame(rows)
    final.round(4).to_csv(RES / "results_final.csv", index=False)
    print(f"Đã ghi results/results_final.csv ({len(final)} cấu hình)")

    rng = np.random.default_rng(0)
    stats = []
    for a, b, question in COMPARISONS:
        xa, xb = per_image_mean[a], per_image_mean[b].reindex(per_image_mean[a].index)
        diff = (xa - xb).to_numpy()
        _, p = wilcoxon(xa, xb, zero_method="wilcox", alternative="two-sided")
        boot = rng.choice(diff, size=(N_BOOT, diff.size), replace=True).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        stats.append({"A": a, "B": b, "question": question, "mean_dice_A": xa.mean(), "mean_dice_B": xb.mean(),
                      "mean_diff": diff.mean(), "ci95_low": lo, "ci95_high": hi, "median_diff": float(np.median(diff)),
                      "A_better": int((diff > 1e-9).sum()), "B_better": int((diff < -1e-9).sum()),
                      "p_wilcoxon": p})
    st = pd.DataFrame(stats)
    st["p_holm"] = holm(st["p_wilcoxon"].tolist())
    st["significant"] = st["p_holm"] < 0.05
    st.round(6).to_csv(RES / "stats_paired.csv", index=False)

    md = ["# Kiểm định theo cặp trên Dice từng ảnh (100 ảnh test, tự sinh bởi scripts/build_results_final.py)\n",
          "Dice mỗi ảnh = trung bình qua các seed của cấu hình. Wilcoxon signed-rank hai phía, hiệu chỉnh Holm "
          f"cho {len(st)} so sánh; CI 95% bootstrap theo ảnh ({N_BOOT:,} lần). Phân tích hậu kiểm, không dùng để chọn mô hình.\n",
          "| So sánh (A − B) | Câu hỏi | Dice A | Dice B | Chênh TB [CI 95%] | Trung vị chênh | A thắng / B thắng | p (Holm) | Kết luận |",
          "| --- | --- | ---: | ---: | --- | ---: | :---: | ---: | --- |"]
    for r in st.itertuples():
        ci_excludes_zero = r.ci95_low > 0 or r.ci95_high < 0
        if r.significant and ci_excludes_zero:
            verdict = "Khác biệt rõ (cả trung bình lẫn trung vị)"
        elif r.significant:
            verdict = "Trung vị lệch có ý nghĩa nhưng trung bình không khác (nhiều ảnh nhỉnh nhẹ, vài ảnh tệ hẳn)"
        elif ci_excludes_zero:
            verdict = "CI trung bình không chứa 0 nhưng không qua Holm; xem là xu hướng"
        else:
            verdict = "Chưa đủ bằng chứng khác biệt"
        md.append(f"| {r.A} − {r.B} | {r.question} | {r.mean_dice_A:.4f} | {r.mean_dice_B:.4f} | "
                  f"{r.mean_diff:+.4f} [{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {r.median_diff:+.4f} | "
                  f"{r.A_better} / {r.B_better} | {r.p_holm:.2g} | {verdict} |")
    md.append("\nLưu ý: E6 dùng prompt lấy từ ground truth nên là cận trên lạc quan, không so ngang hàng với mô hình tự tìm polyp. "
              "E7 chỉ có 1 seed nên phương sai giữa các lần huấn luyện chưa được tính vào kiểm định.")
    (RES / "stats_paired.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Đã ghi results/stats_paired.csv và results/stats_paired.md\n")
    print(st[["A", "B", "mean_diff", "ci95_low", "ci95_high", "A_better", "B_better", "p_wilcoxon", "p_holm"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
