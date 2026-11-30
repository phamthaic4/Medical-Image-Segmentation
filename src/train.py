"""Vòng lặp huấn luyện chung cho mọi thí nghiệm (C phụ trách, §4.2 và §4.5 của kế hoạch).

Cách chạy (từ thư mục gốc repo):
    python src/train.py --config configs/debug.yaml                  # chạy thử: dữ liệu giả + mô hình giả
    python src/train.py --config configs/e2_unet_r34.yaml            # run thật
    python src/train.py --config configs/e2_unet_r34.yaml --set seed=1 optim.lr=3e-4
    python src/train.py --config ... --resume                        # chạy tiếp từ last.pth (khi Kaggle bị ngắt)

Dò LR (§4.3): 40 epoch, seed 0, KHÔNG đánh giá test, đặt tên riêng cho từng LR:
    python src/train.py --config configs/e2_unet_r34.yaml --set optim.lr=3e-4 train.epochs=40 \
        train.eval_test=false exp=LR_E2_unet_r34_lr3e-4

Mỗi run tạo thư mục runs/{exp}_s{seed}/ gồm:
    config.yaml  (config đầy đủ sau khi gộp)   log.csv  (1 dòng mỗi epoch)
    best.pth     (val Dice cao nhất)           last.pth (epoch cuối, dùng để --resume)
và ghi thêm 1 dòng vào results/results.csv.

Các bước trong 1 epoch:
    1. train: autocast fp16 → loss → GradScaler.scale(loss).backward() → (clip grad) → scaler.step → scheduler.step
    2. val  : tính Dice/IoU/Precision/Recall THEO TỪNG ẢNH rồi lấy trung bình
    3. lưu best.pth nếu val Dice tăng; dừng sớm nếu không tăng sau `early_stop_patience` epoch
"""
import argparse
import copy
import csv
import math
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.losses import build_loss  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

RESULT_COLUMNS = ["run", "model", "loss", "aug", "img_size", "lr", "seed", "epochs", "best_val_dice",
                  "test_dice", "test_iou", "precision", "recall", "params", "train_minutes", "ms_per_image"]


# ----------------------------------------------------------------------------- config
def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path) -> dict:
    """Đọc YAML; nếu có khóa `base` thì nạp file gốc trước rồi ghi đè lên."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        base = load_config(path.parent / cfg.pop("base"))
        cfg = deep_merge(base, cfg)
    return cfg


def apply_overrides(cfg: dict, items) -> dict:
    """--set a.b=giá_trị  (giá trị được đọc như YAML: 3e-4 → float, false → bool, null → None)."""
    for item in items or []:
        key, _, val = item.partition("=")
        if not _:
            raise ValueError(f"--set phải có dạng khóa=giá_trị, nhận được {item!r}")
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        v = yaml.safe_load(val)
        if isinstance(v, str):  # YAML đọc "3e-4" (thiếu dấu chấm) thành chuỗi → tự đổi sang số
            try:
                v = float(v)
            except ValueError:
                pass
        node[last] = v
    return cfg


# ----------------------------------------------------------------------------- dữ liệu
class FakeSegDataset(Dataset):
    """Dữ liệu giả để chạy thử: ảnh nhiễu có 1 hình tròn sáng, mask là hình tròn đó.

    Trả đúng định dạng batch đã chốt (§7.2) nên thay bằng Kvasir không phải sửa gì.
    """

    def __init__(self, n, img_size, seed):
        self.n, self.s, self.seed = n, img_size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = np.random.default_rng(self.seed * 100_003 + i)
        s = self.s
        yy, xx = np.mgrid[:s, :s]
        r = g.uniform(0.08, 0.3) * s
        cy, cx = g.uniform(r, s - r, size=2)
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2).astype(np.float32)
        img = g.normal(0, 1, size=(3, s, s)).astype(np.float32) + 2.0 * mask
        return {"image": torch.from_numpy(img), "mask": torch.from_numpy(mask)[None], "id": f"fake_{i:04d}"}


def build_loaders(cfg):
    d = cfg["data"]
    if d["name"] == "fake":
        bs = cfg["train"]["batch_size"]
        n_tr, n_va, n_te = d.get("fake_sizes", [64, 16, 16])
        mk = lambda n, off: FakeSegDataset(n, d["img_size"], seed=off)  # noqa: E731
        g = torch.Generator().manual_seed(cfg["seed"])
        return (DataLoader(mk(n_tr, 1), bs, shuffle=True, generator=g),
                DataLoader(mk(n_va, 2), bs), DataLoader(mk(n_te, 3), bs))
    root = Path(d.get("root", "data/raw/Kvasir-SEG"))
    if not (root / "images").is_dir() or not any((root / "images").iterdir()):
        raise FileNotFoundError(f"Chưa có dữ liệu ở {root}/images. Tải Kvasir-SEG theo README mục 2 "
                                "(hoặc dùng --config configs/debug.yaml để chạy với dữ liệu giả).")
    from src.dataset import get_dataloaders  # của A
    return get_dataloaders(cfg)


# ----------------------------------------------------------------------------- mô hình
class TinySegNet(nn.Module):
    """Mô hình giả (vài lớp conv) chỉ để kiểm tra vòng lặp huấn luyện."""

    def __init__(self, ch=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, 1, 1))

    def forward(self, x):
        return self.net(x)  # logits B×1×H×W, chưa sigmoid


def build_model_from_cfg(cfg) -> nn.Module:
    m = dict(cfg["model"])
    name = m.pop("name")
    if name == "dummy":
        return TinySegNet(**m)
    try:
        from src.models import build_model  # của A (unet, unet_r34) và B (segformer)
    except ImportError:
        raise ImportError(f"Chưa có src/models/__init__.py với hàm build_model (A và B phụ trách) nên chưa dùng được "
                          f"model {name!r}. Tạm thời dùng --set model.name=dummy.") from None
    return build_model(name, **m)


# ----------------------------------------------------------------------------- metric
try:
    from src.metrics import compute_metrics  # của B
except ImportError:
    def compute_metrics(logits, mask, thr=0.5):
        """Bản tạm cho đến khi B bàn giao src/metrics.py. Trả metric theo TỪNG ẢNH (tensor dài B)."""
        eps = 1e-7
        p = (torch.sigmoid(logits.float()) > thr).float().flatten(1)
        g = mask.float().flatten(1)
        tp, fp, fn = (p * g).sum(1), (p * (1 - g)).sum(1), ((1 - p) * g).sum(1)
        return {"dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
                "iou": (tp + eps) / (tp + fp + fn + eps),
                "precision": (tp + eps) / (tp + fp + eps),
                "recall": (tp + eps) / (tp + fn + eps)}


# ----------------------------------------------------------------------------- tiện ích
def cosine_warmup(optimizer, warmup_steps, total_steps):
    """LR tăng tuyến tính trong warmup, rồi giảm theo cosine về 0. Cập nhật mỗi BƯỚC (iteration)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


@torch.no_grad()
def evaluate(model, loader, device, amp, loss_fn=None):
    """Trả trung bình theo ảnh của dice/iou/precision/recall (+ loss nếu có loss_fn)."""
    model.eval()
    per_img = {k: [] for k in ("dice", "iou", "precision", "recall")}
    loss_sum, n = 0.0, 0
    for b in loader:
        x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
        if loss_fn is not None:
            loss_sum += loss_fn(logits, y).item() * x.size(0)
        n += x.size(0)
        for k, v in compute_metrics(logits.float(), y).items():
            if k in per_img:
                per_img[k].append(v.detach().cpu())
    out = {k: torch.cat(v).mean().item() for k, v in per_img.items()}
    if loss_fn is not None:
        out["loss"] = loss_sum / max(1, n)
    return out


@torch.no_grad()
def ms_per_image(model, loader, device, amp, n_batches=10):
    """Thời gian suy luận trung bình mỗi ảnh (ms), bỏ 2 batch đầu để GPU khởi động."""
    model.eval()
    times, imgs = 0.0, 0
    for i, b in enumerate(loader):
        if i >= n_batches + 2:
            break
        x = b["image"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= 2:
            times += time.perf_counter() - t
            imgs += x.size(0)
    return 1000 * times / imgs if imgs else float("nan")


def append_csv(path, row: dict, columns):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in columns})


def init_wandb(cfg, run_name, run_dir, disabled, resume=False):
    project = cfg.get("log", {}).get("wandb_project")
    if disabled or not project:
        return None
    try:
        import wandb
    except ImportError:
        print("[W&B] chưa cài wandb (pip install wandb) → bỏ qua, chỉ ghi log.csv")
        return None
    # Mỗi lần chạy mới có 1 ID W&B riêng (lưu trong wandb_id.txt); --resume dùng lại ID cũ để vẽ tiếp đúng run đó.
    id_file = run_dir / "wandb_id.txt"
    if resume and id_file.exists():
        run_id = id_file.read_text().strip()
    else:
        run_id = uuid.uuid4().hex[:8]
        id_file.write_text(run_id)
    return wandb.init(project=project, name=run_name, config=cfg, dir=str(run_dir), id=run_id, resume="allow")


# ----------------------------------------------------------------------------- huấn luyện
def train(cfg, resume=False, overwrite=False, no_wandb=False):
    seed_everything(cfg["seed"])
    tc, lc = cfg["train"], cfg.get("log", {})
    run_name = f"{cfg['exp']}_s{cfg['seed']}"
    run_dir = Path(lc.get("runs_dir", "runs")) / run_name
    if run_dir.exists() and (run_dir / "log.csv").exists() and not (resume or overwrite):
        raise FileExistsError(f"{run_dir} đã có kết quả. Dùng --resume để chạy tiếp hoặc --overwrite để chạy lại.")
    run_dir.mkdir(parents=True, exist_ok=True)
    if overwrite and not resume:
        for f in ("log.csv", "best.pth", "last.pth"):
            (run_dir / f).unlink(missing_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(tc.get("amp", True)) and device.type == "cuda"  # AMP fp16 chỉ có ý nghĩa trên GPU
    print(f"Run {run_name} | device={device} | amp={amp}")

    train_loader, val_loader, test_loader = build_loaders(cfg)
    model = build_model_from_cfg(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model {cfg['model']['name']}: {n_params / 1e6:.2f}M tham số | "
          f"train/val/test = {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")

    loss_fn = build_loss(cfg["loss"])
    oc = cfg["optim"]
    if oc.get("name", "adamw") != "adamw":
        raise ValueError("Hiện chỉ hỗ trợ optim.name = adamw (§4.2)")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(oc["lr"]), weight_decay=float(oc.get("weight_decay", 1e-4)))
    epochs, steps = int(tc["epochs"]), len(train_loader)
    scheduler = cosine_warmup(optimizer, int(cfg["sched"].get("warmup_epochs", 3)) * steps, epochs * steps)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    patience = int(tc.get("early_stop_patience", 15))

    start_epoch, best_dice, best_epoch, bad_epochs = 0, -1.0, -1, 0
    if resume and (run_dir / "last.pth").exists():
        ck = torch.load(run_dir / "last.pth", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_dice, best_epoch, bad_epochs = ck["epoch"] + 1, ck["best_dice"], ck["best_epoch"], ck["bad_epochs"]
        print(f"Chạy tiếp từ epoch {start_epoch} (best val Dice {best_dice:.4f} ở epoch {best_epoch})")

    wb = init_wandb(cfg, run_name, run_dir, no_wandb, resume=resume)
    log_cols = ["epoch", "lr", "train_loss", "val_loss", "val_dice", "val_iou", "val_precision", "val_recall", "seconds"]
    t_start = time.time()
    epoch = start_epoch - 1  # epoch cuối cùng đã train xong
    last_epoch = epochs if bad_epochs < patience else start_epoch  # run cũ đã dừng sớm thì không train thêm
    for epoch in range(start_epoch, last_epoch):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for b in train_loader:
            x, y = b["image"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss = {loss.item()} ở epoch {epoch}: thử giảm LR hoặc đặt train.grad_clip")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(optimizer)  # phải unscale trước khi clip
                nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            scaler.step(optimizer)  # tự bỏ qua bước này nếu gradient có inf/nan
            scaler.update()
            scheduler.step()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)

        val = evaluate(model, val_loader, device, amp, loss_fn)
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "train_loss": loss_sum / n,
               "val_loss": val["loss"], "val_dice": val["dice"], "val_iou": val["iou"],
               "val_precision": val["precision"], "val_recall": val["recall"], "seconds": time.time() - t0}
        append_csv(run_dir / "log.csv", row, log_cols)
        if wb:
            wb.log({k: v for k, v in row.items() if k != "epoch"}, step=epoch)

        improved = val["dice"] > best_dice
        if improved:
            best_dice, best_epoch, bad_epochs = val["dice"], epoch, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": best_dice, "config": cfg},
                       run_dir / "best.pth")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                    "best_dice": best_dice, "best_epoch": best_epoch, "bad_epochs": bad_epochs, "config": cfg},
                   run_dir / "last.pth")
        print(f"[{epoch + 1:3d}/{epochs}] train_loss {row['train_loss']:.4f} | val_loss {val['loss']:.4f} | "
              f"val_dice {val['dice']:.4f} | val_iou {val['iou']:.4f} | {row['seconds']:.1f}s"
              + (" *" if improved else f" (không tăng {bad_epochs}/{patience})"))
        if bad_epochs >= patience:
            break

    if bad_epochs >= patience:
        print(f"Dừng sớm: val Dice không tăng sau {patience} epoch.")
    train_minutes = (time.time() - t_start) / 60
    print(f"Xong. Best val Dice {best_dice:.4f} ở epoch {best_epoch + 1}. Thời gian {train_minutes:.1f} phút.")

    result = {"run": run_name, "model": cfg["model"]["name"], "loss": cfg["loss"], "aug": cfg["data"].get("aug"),
              "img_size": cfg["data"]["img_size"], "lr": cfg["optim"]["lr"], "seed": cfg["seed"],
              "epochs": epoch + 1, "best_val_dice": round(best_dice, 4), "params": n_params,
              "train_minutes": round(train_minutes, 2)}
    if tc.get("eval_test", True):
        # Test chỉ chạy 1 lần trên checkpoint tốt nhất theo val (§4.4)
        model.load_state_dict(torch.load(run_dir / "best.pth", map_location=device, weights_only=False)["model"])
        te = evaluate(model, test_loader, device, amp)
        result.update(test_dice=round(te["dice"], 4), test_iou=round(te["iou"], 4),
                      precision=round(te["precision"], 4), recall=round(te["recall"], 4),
                      ms_per_image=round(ms_per_image(model, test_loader, device, amp), 2))
        print(f"Test: Dice {te['dice']:.4f} | IoU {te['iou']:.4f} | P {te['precision']:.4f} | R {te['recall']:.4f}")
    append_csv(lc.get("results_csv", "results/results.csv"), result, RESULT_COLUMNS)
    if wb:
        wb.summary.update({k: v for k, v in result.items() if isinstance(v, (int, float))})
        wb.finish()
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Huấn luyện mô hình phân đoạn (xem docstring đầu file).")
    ap.add_argument("--config", required=True, help="đường dẫn file YAML, ví dụ configs/debug.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI", help="ghi đè config, ví dụ seed=1 optim.lr=3e-4")
    ap.add_argument("--resume", action="store_true", help="chạy tiếp từ last.pth của run cùng tên")
    ap.add_argument("--overwrite", action="store_true", help="xóa kết quả cũ của run cùng tên rồi chạy lại")
    ap.add_argument("--no-wandb", action="store_true", help="tắt W&B cho lần chạy này")
    args = ap.parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.set)
    return train(cfg, resume=args.resume, overwrite=args.overwrite, no_wandb=args.no_wandb)


if __name__ == "__main__":  # cần thiết trên Windows khi DataLoader dùng num_workers > 0
    main()
