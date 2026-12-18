"""Số liệu cho hình, tính thẳng từ per_image.csv của từng run.

Không đọc results_final.csv / sam_boxpred_*.csv vì các bảng đó đã làm tròn 4 chữ số; làm tròn tiếp về 3 chữ số
trên hình có thể lệch 0,001 (ví dụ 0,872483 → 0,8725 → 0,873).
"""
import sys

import pandas as pd

from fig_style import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
from build_results_final import CONFIGS, load_per_image, pm, size_dice  # noqa: E402


def results() -> pd.DataFrame:
    """Cùng tên cột với results_final.csv (phần dùng trên hình), giữ đủ chữ số."""
    rows = {}
    for c in CONFIGS:
        dfs = load_per_image(c["files"])
        sizes = list(zip(*[size_dice(d) for d in dfs]))
        cols = {"test_dice": [d["dice"].mean() for d in dfs], "precision": [d["precision"].mean() for d in dfs],
                "recall": [d["recall"].mean() for d in dfs],
                "dice_small": sizes[0], "dice_medium": sizes[1], "dice_large": sizes[2]}
        rows[c["exp"]] = {f"{k}_{s}": v for k, vals in cols.items() for s, v in zip(("mean", "std"), pm(vals))}
    return pd.DataFrame(rows).T


def boxpred(run: str) -> pd.DataFrame:
    """SAM nhận hộp từ dự đoán của mô hình: Dice của mô hình (src_dice) và của SAM (dice) theo nhóm kích thước."""
    d = pd.read_csv(ROOT / f"results/sam/per_image_E6_sam_vitb_boxpred_{run}.csv")
    assert len(d) == 100
    out = d.groupby("size_group")[["src_dice", "dice"]].mean()
    out.loc["all"] = d[["src_dice", "dice"]].mean()
    return out
