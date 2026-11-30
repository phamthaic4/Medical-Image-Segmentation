"""Summarize validation-only E3 runs; never loads or evaluates the test set."""
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]


def main():
    output = ROOT / "runs" / "long" / "e3_validation_comparison.md"
    records = []
    for run in sorted(output.parent.glob("E3_segformer_pre_bcedice_*")):
        if not (run / "summary.json").exists():
            continue
        console = run / "console.log"
        if not console.exists() or "Finished |" not in console.read_text(encoding="utf-8").splitlines()[-1]:
            continue
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        with (run / "log.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        best = max(rows, key=lambda row: float(row["val_dice"]))
        records.append((run.name, summary, best))
    lines = ["# E3 validation comparison", "", "Validation only; these are not test scores.", "",
             "| Run | Best epoch | Last epoch | Val Dice | Val IoU | Train Dice at best | Minutes |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, summary, best in records:
        lines.append(f"| {name} | {summary['best_epoch']} | {summary['last_epoch']} | "
                     f"{float(best['val_dice']):.6f} | {float(best['val_iou']):.6f} | "
                     f"{float(best['train_dice']):.6f} | {summary['train_minutes']:.2f} |")
    groups = {}
    for budget in (40, 100):
        group = [(name, summary, best) for name, summary, best in records
                 if name in {f"E3_segformer_pre_bcedice_lr0.0003_s{s}_ep{budget}" for s in range(3)}]
        groups[budget] = group
        lines += ["", f"## {budget}-epoch protocol, LR 0.0003: {len(group)}/3 seeds finished"]
        if len(group) == 3:
            lines += ["", "Mean +/- sample standard deviation across seeds:"]
            for metric in ("val_dice", "val_iou"):
                values = [float(best[metric]) for _, _, best in group]
                lines.append(f"- {metric}: {statistics.mean(values):.6f} +/- {statistics.stdev(values):.6f}")
            lines.append(f"- Total training minutes: {sum(summary['train_minutes'] for _, summary, _ in group):.2f}")
    if all(len(group) == 3 for group in groups.values()):
        lookup = {name: best for name, _, best in records}
        lines += ["", "## Paired validation Dice differences (40 minus 100)", ""]
        for seed in range(3):
            short = lookup[f"E3_segformer_pre_bcedice_lr0.0003_s{seed}_ep40"]
            long = lookup[f"E3_segformer_pre_bcedice_lr0.0003_s{seed}_ep100"]
            lines.append(f"- Seed {seed}: {float(short['val_dice']) - float(long['val_dice']):+.6f}")
    lines += ["", "## Interpretation limits", "",
              "- The cosine schedule depends on the epoch budget; 40 and 100 epochs have different LR trajectories.",
              "- Compare matched seeds and complete groups; three seeds alone do not establish statistical significance.",
              "- Same-seed warmup logs differ across runs; exact reproducibility is not established, so the schedule is not the only possible source of differences.",
              "- Keep architecture, splits, augmentation, loss and search budget comparable with the CNN track.",
              "- Freeze the final protocol using validation before final test evaluation."]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
