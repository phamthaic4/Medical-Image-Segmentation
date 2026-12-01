"""Hàng đợi thí nghiệm của A: E2 (U-Net-R34 pretrained) → dò LR E1 → E1 (U-Net scratch).

Thiết kế đồng bộ với scripts/run_c_queue.py, chạy an toàn trên Kaggle/Colab/local:
- Run đã có dòng trong results.csv (hoặc lr_search_unet.csv) → bỏ qua.
- Run đang dở (có runs/{run}/last.pth) → tự động chạy tiếp bằng --resume.
- Sau mỗi run E2/E1: chạy src/evaluate.py trên best.pth (--split test) để xuất CSV từng ảnh
  vào results/a_track/test/{run}/; với E2 sẽ đồng bộ thêm vào results/c_track/test/{run}/
  để scripts/summarize_c.py tự điền mốc BCE+Dice và Dice polyp nhỏ.
- Tự xuất bảng tổng hợp results/a_track/tables.md (dò LR E1, E1, E2, Bảng 2×2 M1–M4)
  và copy checkpoint best (chọn theo best_val_dice) sang server/checkpoints/.

Cách dùng (từ thư mục gốc repo):
    python scripts/run_a_queue.py --no-wandb
    python scripts/run_a_queue.py --stages e2 --seeds 0 1 2 --no-wandb
    python scripts/run_a_queue.py --stages e1 --e1-lr 3e-4 --seeds 0 1 2 --no-wandb
    python scripts/run_a_queue.py --dry-run
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

E1_LR_GRID = (1e-3, 3e-4, 1e-4)  # §4.3: mô hình train từ đầu
E2_DEFAULT_LR = 1e-4             # kết quả dò LR trong results/lr_search_unet_r34.csv (val Dice 0.8975)

E1_LR_CSV = ROOT / "results/lr_search_unet.csv"
E2_LR_CSV = ROOT / "results/lr_search_unet_r34.csv"
A_OUT = ROOT / "results/a_track"
E1_LR_CHOICE = A_OUT / "lr_choice_e1.txt"
RESULTS = ROOT / "results/results.csv"
A_EVAL_DIR = A_OUT / "test"
C_EVAL_DIR = ROOT / "results/c_track/test"
SERVER_CKPT_DIR = ROOT / "server/checkpoints"

SMALL_THR = 0.05
LARGE_THR = 0.20


def done_runs(csv_path: Path) -> set[str]:
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(df["run"].astype(str)) if "run" in df.columns else set()


def run_train(config: str, run_name: str, sets: list[str], args, results_csv: Path = RESULTS) -> bool:
    """Chạy 1 run trong tiến trình con để giải phóng VRAM sạch sẽ giữa các run."""
    if run_name in done_runs(results_csv):
        print(f"[bỏ qua] {run_name} đã có trong {results_csv.name}", flush=True)
        return True
    flag = "--resume" if (ROOT / "runs" / run_name / "last.pth").exists() else "--overwrite"
    cmd = [PY, "src/train.py", "--config", config, flag, "--set", *sets]
    if args.no_wandb:
        cmd.append("--no-wandb")
    print("\n>>> " + " ".join(cmd), flush=True)
    if args.dry_run:
        return True
    ok = subprocess.run(cmd, cwd=ROOT).returncode == 0
    if not ok:
        print(f"[LỖI] {run_name} thất bại — tiếp tục các run còn lại; chạy lại script để thử lại.", flush=True)
    return ok


def eval_per_image(run_name: str, sync_c_track: bool, args) -> None:
    out = A_EVAL_DIR / run_name
    ck = ROOT / "runs" / run_name / "best.pth"
    if args.dry_run:
        print(f">>> [dry-run] evaluate.py {run_name} -> {out.relative_to(ROOT)}", flush=True)
        return
    if not ck.exists():
        print(f"[cảnh báo] Không thấy checkpoint {ck} để chạy evaluate.py", flush=True)
        return
    if not (out / "per_image.csv").exists():
        if out.exists():
            shutil.rmtree(out)
        print(f">>> evaluate.py {run_name} (test, CSV từng ảnh)", flush=True)
        subprocess.run(
            [PY, "src/evaluate.py", "--checkpoint", str(ck), "--split", "test", "--output", str(out)],
            cwd=ROOT,
            check=True,
        )
    if sync_c_track and (out / "per_image.csv").exists():
        c_out = C_EVAL_DIR / run_name
        c_out.mkdir(parents=True, exist_ok=True)
        for fname in ("per_image.csv", "summary.json"):
            src = out / fname
            if src.exists():
                shutil.copy2(src, c_out / fname)


def pick_e1_lr(args) -> float:
    if args.e1_lr is not None:
        return args.e1_lr
    if E1_LR_CHOICE.exists() and E1_LR_CHOICE.read_text(encoding="utf-8").strip():
        return float(E1_LR_CHOICE.read_text(encoding="utf-8").split()[0])
    for lr in E1_LR_GRID:
        exp = f"LR_E1_unet_scratch_bcedice_lr{lr:g}"
        run_train(
            "configs/lr_search_unet.yaml",
            f"{exp}_s0",
            [f"exp={exp}", "seed=0", f"optim.lr={lr}"],
            args,
            results_csv=E1_LR_CSV,
        )
    if args.dry_run:
        return E1_LR_GRID[1]
    df = pd.read_csv(E1_LR_CSV)
    best = df.loc[df["best_val_dice"].idxmax()]
    A_OUT.mkdir(parents=True, exist_ok=True)
    E1_LR_CHOICE.write_text(
        f"{best['lr']}  # chọn theo best_val_dice={best['best_val_dice']} (40 epoch, seed 0)\n",
        encoding="utf-8",
    )
    print("\nBảng dò LR E1 (val, 40 epoch):\n" + df[["run", "lr", "epochs", "best_val_dice"]].to_string(index=False))
    print(f"→ Chọn LR cho E1 = {best['lr']}", flush=True)
    return float(best["lr"])


def export_best_checkpoints(args) -> None:
    """Copy checkpoint có best_val_dice cao nhất (không dùng test) vào server/checkpoints/."""
    if args.dry_run or not RESULTS.exists():
        return
    res = pd.read_csv(RESULTS)
    SERVER_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for prefix, target_name in [
        ("E1_unet_scratch_bcedice_s", "unet_best.pth"),
        ("E2_unet_r34_bcedice_s", "unet_r34_best.pth"),
    ]:
        sub = res[res["run"].astype(str).str.match(prefix + r"\d+$")]
        if sub.empty:
            continue
        best_run = str(sub.loc[sub["best_val_dice"].idxmax(), "run"])
        src = ROOT / "runs" / best_run / "best.pth"
        if src.exists():
            dst = SERVER_CKPT_DIR / target_name
            shutil.copy2(src, dst)
            print(f"[checkpoint] {best_run}/best.pth -> {dst.relative_to(ROOT)}", flush=True)


def _pm(values, digits: int = 4) -> str:
    s = pd.Series(values, dtype=float).dropna()
    if s.empty:
        return "chưa chạy"
    if len(s) == 1:
        return f"{s.mean():.{digits}f}"
    return f"{s.mean():.{digits}f} ± {s.std(ddof=1):.{digits}f}"


def _size_dice(run_name: str, low: float, high: float) -> float:
    f = A_EVAL_DIR / run_name / "per_image.csv"
    if not f.exists():
        return np.nan
    df = pd.read_csv(f)
    mask = (df["foreground_fraction"] >= low) & (df["foreground_fraction"] < high)
    return float(df.loc[mask, "dice"].mean()) if mask.any() else np.nan


def _to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def summarize_a() -> None:
    """Sinh results/a_track/tables.md và CSV tổng hợp E1, E2 và Bảng 2×2."""
    A_OUT.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(RESULTS) if RESULTS.exists() else pd.DataFrame(columns=["run"])
    md = ["# Bảng kết quả phần A (tự sinh bởi scripts/run_a_queue.py)\n"]

    if E1_LR_CSV.exists():
        lr1 = pd.read_csv(E1_LR_CSV)[["lr", "epochs", "best_val_dice", "train_minutes"]].sort_values("lr", ascending=False)
        lr1.to_csv(A_OUT / "table_lr_e1.csv", index=False)
        md += ["## Dò LR E1 — U-Net scratch (val Dice, 40 epoch, seed 0)\n", _to_md(lr1.round(4)), ""]

    if E2_LR_CSV.exists():
        lr2 = pd.read_csv(E2_LR_CSV)[["lr", "epochs", "best_val_dice", "train_minutes"]].sort_values("lr", ascending=False)
        md += ["## Dò LR E2 — U-Net-R34 pretrained (từ C, val Dice, 40 epoch, seed 0)\n", _to_md(lr2.round(4)), ""]

    # Bảng 2x2: E1, E2, E3, E4
    specs = [
        ("E1 — U-Net scratch (M1)", "Không", r"^E1_unet_scratch_bcedice_s\d+$"),
        ("E2 — U-Net-R34 (M2)", "ImageNet", r"^E2_unet_r34_bcedice_s\d+$"),
        ("E4 — SegFormer-B2 scratch (M4)", "Không", r"^E4_segformer_scratch_.*_s\d+_ep\d+$"),
        ("E3 — SegFormer-B2 (M3)", "ImageNet", r"^E3_segformer_pre_.*_s\d+_ep\d+$"),
    ]
    rows = []
    for label, pre, pattern in specs:
        sub = res[res["run"].astype(str).str.match(pattern)]
        lr_val = f"{sub['lr'].iloc[0]:g}" if not sub.empty else "—"
        params_m = f"{sub['params'].iloc[0] / 1e6:.2f}M" if not sub.empty else "—"
        rows.append({
            "Mô hình": label,
            "Pretrain": pre,
            "Số seed": len(sub),
            "LR": lr_val,
            "Val Dice": _pm(sub.get("best_val_dice", [])),
            "Test Dice": _pm(sub.get("test_dice", [])),
            "Test IoU": _pm(sub.get("test_iou", [])),
            "Precision": _pm(sub.get("precision", [])),
            "Recall": _pm(sub.get("recall", [])),
            "Params": params_m,
            "ms/ảnh": _pm(sub.get("ms_per_image", []), 2),
        })
    t2x2 = pd.DataFrame(rows)
    t2x2.to_csv(A_OUT / "table_2x2.csv", index=False)
    md += ["## Bảng 2×2 — CNN (E1, E2) vs Transformer (E3, E4)\n", _to_md(t2x2), ""]

    # Dice theo nhóm kích thước polyp cho E1, E2
    size_rows = []
    for label, pattern in [
        ("E1 — U-Net scratch", r"^E1_unet_scratch_bcedice_s\d+$"),
        ("E2 — U-Net-R34 pretrained", r"^E2_unet_r34_bcedice_s\d+$"),
    ]:
        sub = res[res["run"].astype(str).str.match(pattern)]
        runs = sub["run"].astype(str).tolist()
        size_rows.append({
            "Mô hình": label,
            "Số seed": len(runs),
            "Nhỏ (<5%)": _pm([_size_dice(r, 0.0, SMALL_THR) for r in runs]),
            "Vừa (5–20%)": _pm([_size_dice(r, SMALL_THR, LARGE_THR) for r in runs]),
            "Lớn (>=20%)": _pm([_size_dice(r, LARGE_THR, 1.01) for r in runs]),
        })
    tsize = pd.DataFrame(size_rows)
    tsize.to_csv(A_OUT / "table_e1_e2_sizes.csv", index=False)
    md += ["## E1 & E2 theo nhóm kích thước polyp (test)\n", _to_md(tsize), ""]

    (A_OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nĐã cập nhật {(A_OUT / 'tables.md').relative_to(ROOT)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["e2", "e1"], choices=["e2", "e1"],
                    help="Thứ tự chạy (mặc định: e2 trước để mở khóa mốc E5/E7, rồi e1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Các seed cần chạy (mặc định: 0 1 2)")
    ap.add_argument("--e2-lr", type=float, default=E2_DEFAULT_LR, help="LR cho E2 (mặc định: 1e-4 từ kết quả dò LR)")
    ap.add_argument("--e1-lr", type=float, default=None, help="LR cho E1; bỏ trống để tự dò {1e-3, 3e-4, 1e-4}")
    ap.add_argument("--no-wandb", action="store_true", help="Tắt W&B")
    ap.add_argument("--dry-run", action="store_true", help="Chỉ in lệnh sẽ chạy, không train")
    args = ap.parse_args(argv)

    failed: list[str] = []

    for stage in args.stages:
        if stage == "e2":
            print(f"\n=== STAGE E2: U-Net-R34 pretrained | LR={args.e2_lr:g} | seeds={args.seeds} ===", flush=True)
            for seed in args.seeds:
                run_name = f"E2_unet_r34_bcedice_s{seed}"
                if run_train("configs/e2_unet_r34.yaml", run_name, [f"seed={seed}", f"optim.lr={args.e2_lr}"], args):
                    eval_per_image(run_name, sync_c_track=True, args=args)
                else:
                    failed.append(run_name)

        elif stage == "e1":
            e1_lr = pick_e1_lr(args)
            print(f"\n=== STAGE E1: U-Net scratch | LR={e1_lr:g} | seeds={args.seeds} ===", flush=True)
            for seed in args.seeds:
                run_name = f"E1_unet_scratch_bcedice_s{seed}"
                if run_train("configs/e1_unet.yaml", run_name, [f"seed={seed}", f"optim.lr={e1_lr}"], args):
                    eval_per_image(run_name, sync_c_track=False, args=args)
                else:
                    failed.append(run_name)

    if not args.dry_run:
        export_best_checkpoints(args)
        summarize_a()
        if (ROOT / "scripts/summarize_c.py").exists():
            subprocess.run([PY, "scripts/summarize_c.py"], cwd=ROOT, check=False)

    print("\nXong hàng đợi A." + (f" Run lỗi: {failed}" if failed else " Không có run lỗi."), flush=True)


if __name__ == "__main__":
    main()
