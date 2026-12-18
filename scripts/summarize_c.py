"""Tổng hợp bảng kết quả phần C (§5.3 của kế hoạch) thành Markdown + CSV, dùng thẳng cho Milestone/báo cáo.

    python scripts/summarize_c.py

Đọc:  results/results.csv, results/lr_search_unet_r34.csv, results/sam/summary_E6.csv,
      results/c_track/test/{run}/per_image.csv (CSV từng ảnh do evaluate.py của B tạo).
Ghi:  results/c_track/tables.md và results/c_track/table_{lr,e5,e7,e6}.csv.
Run nào chưa xong thì bảng ghi "chưa chạy" — chạy lại script bất cứ lúc nào để cập nhật.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "c_track"
SMALL = 0.05  # polyp nhỏ: < 5% diện tích ảnh (§5.3)


def pm(values, digits=4):
    """'mean ± std' qua các seed (std giữa seed, §4.4). 1 seed thì chỉ in mean."""
    v = pd.Series(values, dtype=float).dropna()
    if v.empty:
        return "chưa chạy"
    return f"{v.mean():.{digits}f}" + (f" ± {v.std(ddof=1):.{digits}f}" if len(v) > 1 else "")


def small_dice(run):
    f = OUT / "test" / run / "per_image.csv"
    if not f.exists():
        return np.nan
    df = pd.read_csv(f)
    return df.loc[df["foreground_fraction"] < SMALL, "dice"].mean()


def to_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(RES / "results.csv") if (RES / "results.csv").exists() else pd.DataFrame(columns=["run"])
    md = ["# Bảng kết quả phần C (tự sinh bởi scripts/summarize_c.py)\n"]

    # --- Dò LR U-Net-R34 (val, 40 epoch, seed 0)
    lr_csv = RES / "lr_search_unet_r34.csv"
    if lr_csv.exists():
        lr = pd.read_csv(lr_csv)[["lr", "epochs", "best_val_dice", "train_minutes"]].sort_values("lr", ascending=False)
        lr.to_csv(OUT / "table_lr.csv", index=False)
        md += ["## Dò LR U-Net-R34 + BCE+Dice (val Dice, 40 epoch, seed 0)\n", to_md(lr.round(4).assign(lr=lr["lr"].map(lambda v: f"{v:g}"))), ""]

    # --- E5: loss
    rows = []
    for name, prefix in [("BCE+Dice (mốc E2)", "E2_unet_r34_bcedice_s"), ("Dice", "E5_unet_r34_dice_s"),
                         ("Focal", "E5_unet_r34_focal_s"), ("Tversky (α=0.3, β=0.7)", "E5_unet_r34_tversky_s")]:
        sub = res[res["run"].astype(str).str.match(prefix + r"\d+$")]
        rows.append({"Loss": name, "Số seed": len(sub), "Val Dice": pm(sub.get("best_val_dice", [])),
                     "Test Dice": pm(sub.get("test_dice", [])),
                     "Dice polyp nhỏ": pm([small_dice(r) for r in sub["run"]]),
                     "Recall": pm(sub.get("recall", [])), "Precision": pm(sub.get("precision", [])),
                     "Epoch": pm(sub.get("epochs", []), 1)})
    e5 = pd.DataFrame(rows)
    e5.to_csv(OUT / "table_e5.csv", index=False)
    md += ["## E5 — So sánh hàm loss (U-Net-R34, test, mean ± std qua seed)\n", to_md(e5),
           f"\nPolyp nhỏ = diện tích < {SMALL:.0%} ảnh. Mốc BCE+Dice là E2 của A (chưa có thì ghi 'chưa chạy').\n"]

    # --- E7: augmentation
    rows = []
    for aug, run_prefix in [("none", "E7_unet_r34_bcedice_augnone_s0"), ("basic (E2, seed 0)", "E2_unet_r34_bcedice_s0"),
                            ("strong", "E7_unet_r34_bcedice_augstrong_s0")]:
        sub = res[res["run"] == run_prefix]
        rows.append({"Augmentation": aug, "Val Dice": pm(sub.get("best_val_dice", [])),
                     "Test Dice": pm(sub.get("test_dice", [])), "Test IoU": pm(sub.get("test_iou", [])),
                     "Epoch": pm(sub.get("epochs", []), 0)})
    e7 = pd.DataFrame(rows)
    e7.to_csv(OUT / "table_e7.csv", index=False)
    md += ["## E7 — Ablation augmentation (U-Net-R34 + BCE+Dice, 1 seed)\n", to_md(e7), ""]

    # --- E6: SAM
    sam_csv = RES / "sam" / "summary_E6.csv"
    if sam_csv.exists():
        s = pd.read_csv(sam_csv)
        rows = []
        for prompt, label in [("box", "Hộp GT"), ("box_noisy", "Hộp GT nhiễu ±10% (3 seed)"), ("point", "Điểm trong polyp")]:
            sub = s[s["prompt"] == prompt]
            rows.append({"Prompt": label, "Dice": pm(sub["dice"]), "IoU": pm(sub["iou"]),
                         "Precision": pm(sub["precision"]), "Recall": pm(sub["recall"]),
                         "Dice nhỏ / vừa / lớn": " / ".join(f"{sub[f'dice_{g}'].mean():.3f}"
                                                            for g in ("small", "medium", "large")),
                         "ms/ảnh": f"{sub['ms_per_image'].mean():.0f}"})
        # mốc so sánh: các mô hình có giám sát nếu đã có trong results.csv
        for label, prefix in [("U-Net-R34 (E2)", "E2_unet_r34_bcedice"), ("SegFormer-B2 pre (E3)", "E3_segformer_pre")]:
            sub = res[res["run"].astype(str).str.startswith(prefix)]
            rows.append({"Prompt": f"*{label}, không prompt*", "Dice": pm(sub.get("test_dice", [])),
                         "IoU": pm(sub.get("test_iou", [])), "Precision": pm(sub.get("precision", [])),
                         "Recall": pm(sub.get("recall", [])), "Dice nhỏ / vừa / lớn": "—",
                         "ms/ảnh": pm(sub.get("ms_per_image", []), 0)})
        e6 = pd.DataFrame(rows)
        e6.to_csv(OUT / "table_e6.csv", index=False)
        n = s[["n_small", "n_medium", "n_large"]].iloc[0].tolist()
        md += ["## E6 — SAM ViT-B zero-shot trên 100 ảnh test (prompt lấy từ GT ⇒ cận trên lạc quan)\n", to_md(e6),
               f"\nSố ảnh nhỏ/vừa/lớn: {n[0]}/{n[1]}/{n[2]}. Std của hộp nhiễu là std giữa 3 seed nhiễu.\n"]

    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nĐã ghi {OUT / 'tables.md'}")


if __name__ == "__main__":
    main()
