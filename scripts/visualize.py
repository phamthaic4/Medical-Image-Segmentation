"""Render evaluation overlays, TP/FP/FN maps and training curves without inference."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_curves(log_path, output):
    with Path(log_path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty training log")
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for ax, metric in zip(axes[:2], ("loss", "dice")):
        for split in ("train", "val"):
            ax.plot(epochs, [float(row[f"{split}_{metric}"]) for row in rows], label=split)
        ax.set(xlabel="Epoch", ylabel=metric.title())
        ax.legend()
        ax.grid(alpha=0.2)
    axes[2].plot(epochs, [float(row["lr"]) for row in rows])
    axes[2].set(xlabel="Epoch", ylabel="Learning rate")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_predictions(evaluation, output, count=6):
    evaluation = Path(evaluation)
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    with (evaluation / "per_image.csv").open(encoding="utf-8", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: float(row["dice"]))
    # Deterministic selection spanning worst, middle and best; never presented as random.
    chosen = [rows[i] for i in np.unique(np.linspace(0, len(rows) - 1, min(count, len(rows)), dtype=int))]
    fig, axes = plt.subplots(len(chosen), 5, figsize=(15, 3 * len(chosen)), squeeze=False,
                             constrained_layout=True)
    for row_axes, record in zip(axes, chosen):
        with np.load(evaluation / "predictions" / f"{record['id']}.npz") as data:
            image = np.clip(data["image"].transpose(1, 2, 0) * [0.229, 0.224, 0.225]
                            + [0.485, 0.456, 0.406], 0, 1)
            mask = data["mask"] > 0.5
            prob = data["probability"]
        pred = prob >= summary["threshold"]
        colors = np.zeros((*mask.shape, 3))
        colors[pred & mask] = [0.1, 0.8, 0.2]
        colors[pred & ~mask] = [1, 0.15, 0.15]
        colors[~pred & mask] = [0.15, 0.45, 1]
        overlay = image.copy()
        overlay[pred] = 0.55 * image[pred] + 0.45 * np.array([1, 0.25, 0])
        for ax, value, title in zip(row_axes, (image, mask, prob, overlay, colors),
                                    (f"{record['id']}\nDice {float(record['dice']):.3f}", "Ground truth",
                                     "Probability", "Prediction overlay", "TP green / FP red / FN blue")):
            ax.imshow(value, cmap="gray" if value.ndim == 2 else None, vmin=0, vmax=1)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{summary['split'].upper()} | threshold {summary['threshold']} | selected by Dice rank")
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()
    if not (args.log or args.evaluation) or args.count < 1:
        parser.error("Provide --log and/or --evaluation, and a positive --count")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.log:
        plot_curves(args.log, args.output / "curves.png")
    if args.evaluation:
        plot_predictions(args.evaluation, args.output / "predictions.png", args.count)
    print(f"Saved figures: {args.output}")


if __name__ == "__main__":
    main()
