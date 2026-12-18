"""Evaluate a checkpoint per image. Defaults to validation; never tunes on test."""
import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
import torch  # Import before numpy/albumentations on the local Conda environment.
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.metrics import compute_metrics


@torch.inference_mode()
def evaluate(model, loader, device, threshold=0.5, prediction_dir=None, amp=False):
    """Return per-image records and their macro means; supports uneven batches."""
    model.eval()
    records = []
    if prediction_dir is not None:
        prediction_dir = Path(prediction_dir)
        prediction_dir.mkdir(parents=True, exist_ok=False)
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(images)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        milliseconds = (time.perf_counter() - started) * 1000 / len(images)
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite prediction logits")
        metrics = compute_metrics(logits, masks, threshold)
        for i, image_id in enumerate(batch["id"]):
            if Path(image_id).name != image_id or image_id in {".", ".."}:
                raise ValueError("Image ID must be a filename component")
            record = {"id": image_id, **{k: v[i].item() for k, v in metrics.items()},
                      "foreground_fraction": masks[i].float().mean().item(),
                      "ms_per_image": milliseconds}
            records.append(record)
            if prediction_dir is not None:
                np.savez_compressed(prediction_dir / f"{image_id}.npz",
                                    image=images[i].cpu().numpy(),
                                    mask=masks[i, 0].cpu().numpy(),
                                    probability=logits[i, 0].float().sigmoid().cpu().numpy())
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected a nonempty dataset with unique IDs")
    means = {k: sum(row[k] for row in records) / len(records)
             for k in ("dice", "iou", "precision", "recall", "ms_per_image")}
    return records, means


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("threshold must be in [0, 1]")
    os.chdir(ROOT)
    from src.dataset import get_dataloaders
    from src.models import build_model
    checkpoint_path = args.checkpoint.resolve()
    # Only load project checkpoints from a trusted local source.
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    model_cfg = dict(cfg["model"])
    if model_cfg["name"] == "segformer_b2_pre":
        # The checkpoint already contains encoder and decoder; no network load.
        model_cfg = {"name": "segformer_b2_scratch"}
    model = build_model(**model_cfg)
    model.load_state_dict(payload["model"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loaders = get_dataloaders(cfg)
    loader = loaders[1 if args.split == "val" else 2]
    args.output.mkdir(parents=True, exist_ok=False)
    amp = cfg["train"].get("amp", False) and device.type == "cuda"
    records, means = evaluate(model, loader, device, args.threshold,
                             args.output / "predictions" if args.save_predictions else None, amp=amp)
    with (args.output / "per_image.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    summary = dict(checkpoint=str(checkpoint_path), checkpoint_sha256=digest.hexdigest(),
                   split=args.split, threshold=args.threshold, seed=cfg["seed"],
                   img_size=cfg["data"]["img_size"], epoch=payload["epoch"],
                   count=len(records), metrics=means,
                   params=sum(p.numel() for p in model.parameters()),
                   timing="forward only, batch latency divided by batch size; includes first-batch overhead",
                   device=str(device), amp=amp)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
