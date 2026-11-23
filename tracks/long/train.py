"""Standalone B-track trainer; does not replace C's shared src/train.py."""
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

# Import torch before numpy/pandas to avoid duplicate OpenMP in this Conda env.
import torch
import argparse
import csv
import json
import logging
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.dataset import get_dataloaders
from src.metrics import compute_metrics


def bce_dice(logits, target):
    logits = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid().flatten(1)
    g = target.flatten(1)
    dice = (2 * (p * g).sum(1) + 1) / (p.sum(1) + g.sum(1) + 1)
    return 0.5 * bce + 0.5 * (1 - dice).mean()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def epoch_pass(model, loader, device, amp, logger, log_every, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    sums = dict.fromkeys(["loss", "dice", "iou", "precision", "recall"], 0.0)
    count = 0
    start = time.perf_counter()
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, 1):
            image = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(image)
                loss = bce_dice(logits, mask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at batch {step}")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n = image.shape[0]
            count += n
            sums["loss"] += loss.item() * n
            for key, values in compute_metrics(logits, mask).items():
                sums[key] += values.sum().item()
            if step % log_every == 0 or step == len(loader):
                elapsed = time.perf_counter() - start
                logger.info("%s batch %d/%d | loss %.4f | Dice %.4f | ETA %.0fs",
                            "train" if training else "val", step, len(loader),
                            sums["loss"] / count, sums["dice"] / count,
                            elapsed / step * (len(loader) - step))
    return {k: v / count for k, v in sums.items()}


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def main():
    from tracks.long.models import build_model
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="tracks/long/configs/e3_segformer_pre.yaml")
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--run-name")
    parser.add_argument("--check", action="store_true", help="Forward on one val batch; no training or run files")
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for value, section, key in [(args.lr, "optim", "lr"), (args.epochs, "train", "epochs"),
                                (args.batch_size, "train", "batch_size")]:
        if value is not None:
            cfg[section][key] = value
    if args.seed is not None:
        cfg["seed"] = args.seed
    if cfg["loss"] != "bce_dice":
        raise ValueError("This B-track trainer supports bce_dice only")
    if min(cfg["train"]["epochs"], cfg["train"]["batch_size"], cfg["train"]["log_every"]) < 1:
        raise ValueError("epochs, batch_size and log_every must be positive")
    if cfg["optim"]["lr"] <= 0:
        raise ValueError("lr must be positive")
    seed_everything(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = cfg["train"]["amp"] and device.type == "cuda"
    name = args.run_name or f"{cfg['exp']}_lr{cfg['optim']['lr']:g}_s{cfg['seed']}_ep{cfg['train']['epochs']}"
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("run-name must be a single directory name")
    run_dir = ROOT / "runs" / "long" / name
    logger = logging.getLogger("segformer")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(handler)
    if not args.check:
        run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a prior experiment
        file_handler = logging.FileHandler(run_dir / "console.log", encoding="utf-8")
        file_handler.setFormatter(handler.formatter)
        logger.addHandler(file_handler)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    logger.info("Device: %s | AMP: %s | seed: %d", device, amp, cfg["seed"])
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name())
    else:
        logger.warning("CUDA unavailable: CPU training will be slow")
    train, val, _ = get_dataloaders(cfg)
    # Albumentations owns an independent RNG, separate from numpy/random.
    train.dataset.tf.set_random_seed(cfg["seed"])
    if (len(train.dataset), len(val.dataset)) != (800, 100):
        raise ValueError("Expected the fixed Kvasir split: 800 train / 100 val")
    logger.info("Loading %s; first pretrained run may download encoder weights", cfg["model"]["name"])
    model = build_model(**cfg["model"]).to(device)
    params = sum(p.numel() for p in model.parameters())
    logger.info("Parameters: %s | train=%d val=%d | test not evaluated", f"{params:,}", len(train.dataset), len(val.dataset))
    if args.check:
        model.eval()
        batch = next(iter(val))
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=amp):
            logits = model(batch["image"].to(device))
            loss = bce_dice(logits, batch["mask"].to(device))
        assert logits.shape == batch["mask"].shape
        assert torch.isfinite(logits).all() and torch.isfinite(loss)
        logger.info("CHECK OK | shape=%s | loss=%.4f | no optimizer steps", tuple(logits.shape), loss.item())
        if device.type == "cuda":
            logger.info("Peak allocated GPU memory: %.2f GiB", torch.cuda.max_memory_allocated() / 2**30)
        return
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    epochs = cfg["train"]["epochs"]
    warmup = cfg["sched"]["warmup_epochs"]
    best, best_epoch, stale = -1.0, 0, 0
    started = time.perf_counter()
    fields = ["epoch", "lr", "train_loss", "train_dice", "val_loss", "val_dice", "val_iou",
              "val_precision", "val_recall", "epoch_seconds", "elapsed_minutes", "peak_vram_gib"]
    logger.info("Run: %s | CSV: %s", name, run_dir / "log.csv")
    try:
        with (run_dir / "log.csv").open("w", newline="", encoding="utf-8") as log_file:
            writer = csv.DictWriter(log_file, fieldnames=fields)
            writer.writeheader()
            for epoch in range(1, epochs + 1):
                factor = epoch / warmup if epoch <= warmup else 0.5 * (1 + math.cos(math.pi * (epoch - warmup - 1) / max(1, epochs - warmup)))
                lr = cfg["optim"]["lr"] * factor
                for group in optimizer.param_groups:
                    group["lr"] = lr
                tick = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                logger.info("Epoch %d/%d | lr %.3g", epoch, epochs, lr)
                tr = epoch_pass(model, train, device, amp, logger, cfg["train"]["log_every"], optimizer, scaler)
                va = epoch_pass(model, val, device, amp, logger, cfg["train"]["log_every"])
                improved = va["dice"] > best
                if improved:
                    best, best_epoch, stale = va["dice"], epoch, 0
                else:
                    stale += 1
                row = dict(epoch=epoch, lr=lr, train_loss=tr["loss"], train_dice=tr["dice"],
                           **{f"val_{k}": v for k, v in va.items()},
                           epoch_seconds=time.perf_counter() - tick,
                           elapsed_minutes=(time.perf_counter() - started) / 60,
                           peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0)
                writer.writerow(row)
                log_file.flush()
                payload = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                               config=cfg, epoch=epoch, best_val_dice=best, best_epoch=best_epoch, params=params)
                save_checkpoint(run_dir / "last.pth", payload)
                if improved:
                    save_checkpoint(run_dir / "best.pth", payload)
                logger.info("Epoch %d done | train loss %.4f | val loss %.4f Dice %.4f IoU %.4f | best %.4f (epoch %d) | %.1fs",
                            epoch, tr["loss"], va["loss"], va["dice"], va["iou"], best, best_epoch, row["epoch_seconds"])
                (run_dir / "summary.json").write_text(json.dumps(dict(best_val_dice=best, best_epoch=best_epoch,
                    last_epoch=epoch, params=params, train_minutes=row["elapsed_minutes"], test_evaluated=False), indent=2), encoding="utf-8")
                if stale >= cfg["train"]["early_stop_patience"]:
                    logger.info("Early stopping: no improvement for %d epochs", stale)
                    break
    except KeyboardInterrupt:
        logger.info("Interrupted. Checkpoints from the last completed epoch remain in %s", run_dir)
        return
    logger.info("Finished | best val Dice %.4f at epoch %d | %s", best, best_epoch, run_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.getLogger("segformer").exception("Run failed")
        raise
