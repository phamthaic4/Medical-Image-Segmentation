"""Hàng đợi thí nghiệm của C: (dò LR cho U-Net-R34 nếu cần) → E5 (3 loss × 3 seed) → E7 (aug none/strong).

Chạy được nhiều lần một cách an toàn:
- run đã có dòng trong results.csv → bỏ qua;
- run đang dở (có last.pth) → chạy tiếp bằng --resume (ví dụ khi máy tắt giữa chừng);
- sau mỗi run E5/E7: chạy src/evaluate.py (của B) trên best.pth để có CSV từng ảnh của tập test
  → dùng tính Dice theo nhóm polyp nhỏ/vừa/lớn trong scripts/summarize_c.py.

Cách dùng (từ gốc repo):
    python scripts/run_c_queue.py --lr 1e-4               # đã có LR của E2 từ A → chạy thẳng E5 + E7
    python scripts/run_c_queue.py                         # chưa có LR: tự dò {3e-4, 1e-4, 3e-5} (40 epoch, val) rồi chạy
    python scripts/run_c_queue.py --stages e5 --seeds 0   # chỉ E5, 1 seed (cắt giảm theo §13)
    python scripts/run_c_queue.py --dry-run               # chỉ in ra các lệnh sẽ chạy
    python scripts/run_c_queue.py --stages e5seg          # E5 trên SegFormer-B2 pretrained: 4 loss × 3 seed, LR 3e-4 của E3
    python scripts/run_c_queue.py --stages e5scratch      # E5 trên U-Net tự cài (M1): 3 loss × 3 seed, LR 3e-4 của E1
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
LR_GRID = (3e-4, 1e-4, 3e-5)  # §4.3: mô hình pretrained
LR_CSV = ROOT / "results/lr_search_unet_r34.csv"
LR_CHOICE = ROOT / "results/c_track/lr_choice.txt"
RESULTS = ROOT / "results/results.csv"
EVAL_DIR = ROOT / "results/c_track/test"
E5 = ("dice", "focal", "tversky")
E7 = ("none", "strong")
E5_SEG = ("bcedice", "dice", "focal", "tversky")  # chạy lại cả BCE+Dice: cùng pipeline src/train.py
SEG_LR = 3e-4  # LR B đã chọn cho E3 (tracks/long/PLAN_PROPOSAL.md), không dùng LR của U-Net
SCRATCH_LR = 3e-4  # LR A đã chọn cho E1 (U-Net tự cài); mốc BCE+Dice là E1 nên không chạy lại


def done_runs(csv: Path):
    return set(pd.read_csv(csv)["run"]) if csv.exists() else set()


def train(config, run_name, sets, args, results_csv=RESULTS):
    """Chạy 1 run bằng tiến trình con (mỗi run 1 tiến trình → giải phóng VRAM sạch sẽ giữa các run)."""
    if run_name in done_runs(results_csv):
        print(f"[bỏ qua] {run_name} đã có trong {results_csv.name}")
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
        print(f"[LỖI] {run_name} thất bại — chạy tiếp các run còn lại; chạy lại script này để thử lại.")
    return ok


def eval_per_image(run_name, args):
    out = EVAL_DIR / run_name
    ck = ROOT / "runs" / run_name / "best.pth"
    if (out / "per_image.csv").exists() or args.dry_run or not ck.exists():
        return
    print(f">>> evaluate.py {run_name} (test, CSV từng ảnh)", flush=True)
    subprocess.run([PY, "src/evaluate.py", "--checkpoint", str(ck), "--split", "test", "--output", str(out)],
                   cwd=ROOT, stdout=subprocess.DEVNULL)


def pick_lr(args):
    if args.lr:
        return args.lr
    if LR_CHOICE.exists() and LR_CHOICE.read_text(encoding="utf-8").strip():  # bỏ qua file rỗng/hỏng
        return float(LR_CHOICE.read_text(encoding="utf-8").split()[0])
    for lr in LR_GRID:
        name = f"LR_E2_unet_r34_bcedice_lr{lr:g}"
        train("configs/lr_search_unet_r34.yaml", f"{name}_s0", [f"exp={name}", "seed=0", f"optim.lr={lr}"],
              args, results_csv=LR_CSV)
    if args.dry_run:
        return LR_GRID[1]
    df = pd.read_csv(LR_CSV)
    best = df.loc[df["best_val_dice"].idxmax()]
    LR_CHOICE.parent.mkdir(parents=True, exist_ok=True)
    LR_CHOICE.write_text(f"{best['lr']}  # chọn theo best_val_dice={best['best_val_dice']} (40 epoch, seed 0)\n", encoding="utf-8")
    print("\nBảng dò LR (val, 40 epoch):\n" + df[["run", "lr", "epochs", "best_val_dice"]].to_string(index=False))
    print(f"→ Chọn LR = {best['lr']}")
    return float(best["lr"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lr", type=float, help="LR tốt nhất của E2 (từ A). Bỏ trống → tự dò LR trên val")
    ap.add_argument("--stages", nargs="+", default=["e5", "e7"], choices=["e5", "e7", "e5seg", "e5scratch"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seed cho E5 (E7 luôn seed 0)")
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    lr = pick_lr(args) if {"e5", "e7"} & set(args.stages) else None
    if lr:
        print(f"\n=== LR dùng cho E5/E7: {lr} ===")
    jobs = []
    if "e5" in args.stages:  # xếp theo seed trước: hết seed 0 của cả 3 loss là đã có bảng sơ bộ
        jobs += [(f"configs/e5_unet_r34_{l}.yaml", f"E5_unet_r34_{l}", s, lr) for s in args.seeds for l in E5]
    if "e7" in args.stages:
        jobs += [(f"configs/e7_unet_r34_aug_{a}.yaml", f"E7_unet_r34_bcedice_aug{a}", 0, lr) for a in E7]
    if "e5seg" in args.stages:
        jobs += [(f"configs/e5_segformer_b2_{l}.yaml", f"E5_segformer_b2_{l}", s, SEG_LR) for s in args.seeds for l in E5_SEG]
    if "e5scratch" in args.stages:
        jobs += [(f"configs/e5_unet_scratch_{l}.yaml", f"E5_unet_scratch_{l}", s, SCRATCH_LR) for s in args.seeds for l in E5]
    failed = []
    for cfg, exp, seed, job_lr in jobs:
        run_name = f"{exp}_s{seed}"
        if train(cfg, run_name, [f"seed={seed}", f"optim.lr={job_lr}"], args):
            eval_per_image(run_name, args)
        else:
            failed.append(run_name)
    print("\nXong hàng đợi." + (f" Run lỗi: {failed}" if failed else " Không có run lỗi."))
    print("Tổng hợp bảng: python scripts/summarize_c.py")


if __name__ == "__main__":
    main()
