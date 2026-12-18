"""GT-ROI Grad-CAM on SegFormer stage-4 tokens; explanation only, no training."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import build_model


def gradcam(model, image, mask):
    captured = []
    backbone = model.m.segformer
    target_layer = backbone.stages[-1].layer_norm if hasattr(backbone, "stages") else backbone.encoder.layer_norm[-1]
    handle = target_layer.register_forward_hook(
        lambda module, inputs, output: captured.append(output))
    try:
        x = image.detach().clone().requires_grad_(True)
        logits = model(x)
        if not mask.any():
            raise ValueError("GT foreground ROI must be nonempty")
        score = logits[0, 0][mask].mean()
        features = captured[-1]
        gradient, = torch.autograd.grad(score, features)
        assert features.ndim == gradient.ndim == 3
        side = math.isqrt(features.shape[1])
        assert side * side == features.shape[1]
        assert torch.isfinite(features).all() and torch.isfinite(gradient).all()
        # Global-average gradients across spatial tokens, then weighted feature sum.
        weights = gradient.mean(dim=1, keepdim=True)
        coarse = (weights * features).sum(dim=-1).reshape(1, 1, side, side).relu()
        up = F.interpolate(coarse, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        maximum = up.max()
        nonzero = bool(maximum > 1e-12)
        cam = up / maximum if nonzero else torch.zeros_like(up)
        metadata = dict(score=float(score.detach()), token_shape=list(features.shape),
                        coarse_shape=[side, side], gradient_l1=float(gradient.abs().mean()),
                        cam_raw_max=float(maximum), nonzero_cam=nonzero)
        return cam.detach().cpu().numpy(), logits[0, 0].detach().sigmoid().cpu().numpy(), metadata
    finally:
        handle.remove()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--predictions-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    selection = json.loads(args.selection.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    panels = {}
    started = time.time()
    for exp in ("E3", "E4"):
        checkpoint = args.checkpoints_dir / f"{exp}_s0.pth"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = build_model("segformer_b2_scratch")
        model.load_state_dict(payload["model"], strict=True)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        with checkpoint.open("rb") as stream:
            checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        for case in selection["cases"]:
            ident = case["id"]
            with np.load(args.predictions_root / f"{exp}_s0_test/predictions/{ident}.npz", allow_pickle=False) as data:
                image = torch.from_numpy(data["image"].copy()).unsqueeze(0).float()
                mask = torch.from_numpy(data["mask"].copy() > 0.5)
                saved = data["probability"].copy()
            cam, probability, meta = gradcam(model, image, mask)
            assert np.isfinite(cam).all()
            delta = float(np.max(np.abs(saved - probability)))
            assert delta < 1e-4, f"Prediction changed: {exp} {ident} {delta}"
            pred = probability >= 0.5
            target = mask.numpy()
            tp = int((pred & target).sum())
            dice = 2 * tp / (int(pred.sum()) + int(target.sum()))
            rgb = np.clip(image[0].numpy().transpose(1, 2, 0) * [.229, .224, .225] + [.485, .456, .406], 0, 1)
            np.savez_compressed(args.output / f"{exp}_{ident}_gradcam.npz", cam=cam,
                                probability=probability, mask=target)
            panels.setdefault(ident, dict(rgb=rgb, gt=target, role=case["role"]))[exp] = dict(cam=cam, pred=pred, dice=dice)
            record = dict(experiment=exp, seed=0, id=ident, role=case["role"], epoch=payload["epoch"],
                          checkpoint_sha256=checkpoint_hash, dice=dice,
                          prediction_max_abs_delta=delta, **meta)
            # Limited model-dependence control, same fixed ROI; never a new trained model.
            if case["role"] == "joint_best":
                head = model.m.decode_head.classifier
                original = head.weight.detach().clone()
                generator = torch.Generator().manual_seed(20261123)
                with torch.no_grad():
                    head.weight.copy_(torch.randn(head.weight.shape, generator=generator) * original.std())
                try:
                    control, _, control_meta = gradcam(model, image, mask)
                finally:
                    with torch.no_grad():
                        head.weight.copy_(original)
                correlation = float(np.corrcoef(cam.ravel(), control.ravel())[0, 1]) if cam.std() > 0 and control.std() > 0 else None
                record["head_randomization"] = dict(seed=20261123, mean_abs_cam_delta=float(np.abs(cam-control).mean()),
                                                      correlation=correlation, **control_meta)
                fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), constrained_layout=True)
                for ax, value, title in zip(axes, (rgb, cam, control), ("Image", "Checkpoint Grad-CAM", "Random classifier control")):
                    ax.imshow(value, cmap="inferno" if value.ndim == 2 else None, vmin=0, vmax=1)
                    ax.set_title(title); ax.axis("off")
                fig.savefig(args.output / f"{exp}_randomization_control.png", dpi=150)
                plt.close(fig)
            records.append(record)
            print(exp, ident, "CAM nonzero", meta["nonzero_cam"], flush=True)
        del model
    for case in selection["cases"]:
        ident = case["id"]; p = panels[ident]
        fig, axes = plt.subplots(2, 4, figsize=(12, 6), constrained_layout=True)
        for row, exp in zip(axes, ("E3", "E4")):
            values = (p["rgb"], p["gt"], p[exp]["pred"], p["rgb"])
            titles = ("Image", "Ground truth", f"{exp} seed 0 | Dice {p[exp]['dice']:.3f}", "GT-ROI Grad-CAM (stage 4)")
            for ax, value, title in zip(row, values, titles):
                ax.imshow(value, cmap="gray" if value.ndim == 2 else None, vmin=0, vmax=1)
                ax.set_title(title, fontsize=10); ax.axis("off")
            row[-1].imshow(p[exp]["cam"], cmap="inferno", alpha=0.55, vmin=0, vmax=1)
        fig.suptitle(f"{ident} | {case['role']} | per-map normalization; not attention or probability", fontsize=10)
        fig.savefig(args.output / f"case_{ident}.png", dpi=150)
        plt.close(fig)
    metadata = dict(method="Grad-CAM on stage-4 LayerNorm token features; GT-ROI mean foreground logit",
                    target_layer="last MiT stage LayerNorm (stages[-1].layer_norm in Transformers 5.14.1)", device="cpu", dtype="float32", threshold=0.5,
                    training=False, model_selection=False, selection=selection, records=records,
                    elapsed_seconds=time.time()-started, torch=torch.__version__)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("GRADCAM FINISHED", len(records), flush=True)


if __name__ == "__main__":
    main()
