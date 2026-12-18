"""So sánh công bằng SAM với mô hình đã train: SAM nhận hộp lấy từ DỰ ĐOÁN của mô hình đó (không dùng GT).

    python scripts/analyze_sam_boxpred.py [--pred-run E5_segformer_b2_bcedice]

Đọc results/sam/per_image_E6_sam_vitb_boxpred_{pred-run}_s{0,1,2}.csv (do src/sam_eval.py --prompt box_pred ghi).
Mỗi file có cả Dice của SAM (cột dice) và Dice của mô hình nguồn trên cùng ảnh, cùng seed (cột src_dice).
Câu hỏi: "lấy dự đoán của mô hình rồi cho SAM vẽ lại trong hộp" có tốt hơn dùng thẳng dự đoán của mô hình không?

Ghi results/c_track/sam_boxpred_{pred-run}.md và .csv. Thống kê như build_results_final.py: Dice mỗi ảnh = trung bình
qua 3 seed, Wilcoxon hai phía trên 100 ảnh, CI 95% bootstrap theo ảnh.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
SAM = ROOT / "results" / "sam"
OUT = ROOT / "results" / "c_track"
N_BOOT = 10_000


def to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-run", default="E5_segformer_b2_bcedice")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    dfs = [pd.read_csv(SAM / f"per_image_E6_sam_vitb_boxpred_{args.pred_run}_s{s}.csv").set_index("id")
           for s in args.seeds]
    per_seed = pd.DataFrame([{"seed": s, "sam_dice": d["dice"].mean(), "src_dice": d["src_dice"].mean(),
                              "sam_precision": d["precision"].mean(), "src_precision": d["src_precision"].mean(),
                              "sam_recall": d["recall"].mean(), "src_recall": d["src_recall"].mean()}
                             for s, d in zip(args.seeds, dfs)])
    sam = pd.concat([d["dice"] for d in dfs], axis=1).mean(axis=1)
    src = pd.concat([d["src_dice"] for d in dfs], axis=1).mean(axis=1).loc[sam.index]
    group = dfs[0]["size_group"].loc[sam.index]
    diff = (sam - src).to_numpy()
    boot = np.random.default_rng(0).choice(diff, size=(N_BOOT, diff.size), replace=True).mean(axis=1)
    p = wilcoxon(diff, zero_method="wilcox").pvalue

    rows = []
    for g in ("all", "small", "medium", "large"):
        sel = np.ones(len(sam), bool) if g == "all" else (group == g).to_numpy()
        rows.append({"nhóm": g, "n": int(sel.sum()), "Dice mô hình": round(src[sel].mean(), 4),
                     "Dice SAM (hộp từ mô hình)": round(sam[sel].mean(), 4),
                     "chênh SAM − mô hình": round(diff[sel].mean(), 4),
                     "SAM tốt hơn / kém hơn (ảnh)": f"{int((diff[sel] > 0).sum())} / {int((diff[sel] < 0).sum())}"})
    tab = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / f"sam_boxpred_{args.pred_run}.csv", index=False)

    worst = (sam - src).nsmallest(5)
    lines = [
        f"# SAM nhận hộp từ dự đoán của {args.pred_run} (tự sinh bởi scripts/analyze_sam_boxpred.py)\n",
        "Pipeline tự động hoàn toàn: mô hình dự đoán mask → hộp bao từng vùng (bỏ vùng < 0,1% ảnh) → SAM ViT-B "
        "vẽ lại mask trong hộp. So với chính dự đoán của mô hình trên cùng ảnh, cùng seed.\n",
        "## Theo seed\n", to_md(per_seed.round(4)), "",
        f"## Theo nhóm kích thước polyp (Dice mỗi ảnh = trung bình {len(args.seeds)} seed)\n", to_md(tab), "",
        f"Chênh trung bình {diff.mean():+.4f} [CI 95% {np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}], "
        f"trung vị {np.median(diff):+.4f}, Wilcoxon p = {p:.2g}.\n",
        "## 5 ảnh SAM làm tụt nhiều nhất\n",
        to_md(pd.DataFrame({"id": worst.index, "Dice mô hình": src.loc[worst.index].round(3).values,
                      "Dice SAM": sam.loc[worst.index].round(3).values,
                      "diện tích polyp": dfs[0]["gt_area_frac"].loc[worst.index].round(3).values})),
    ]
    (OUT / f"sam_boxpred_{args.pred_run}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
