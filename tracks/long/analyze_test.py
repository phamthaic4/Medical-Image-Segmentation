"""Summarize imported E3/E4 test results without tuning model parameters."""
import csv
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/long/test_20261123"


def write_csv(name, rows):
    with (RESULTS / name).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    groups, worst = [], []
    for exp in ("E3", "E4"):
        for seed in (0, 1, 2):
            with (RESULTS / f"{exp}_s{seed}_test/per_image.csv").open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            buckets = {"small_lt5pct": [], "medium_5to20pct": [], "large_gt20pct": []}
            for row in rows:
                fraction = float(row["foreground_fraction"])
                bucket = "small_lt5pct" if fraction < 0.05 else "medium_5to20pct" if fraction <= 0.2 else "large_gt20pct"
                buckets[bucket].append(row)
            for bucket, subset in buckets.items():
                groups.append(dict(experiment=exp, seed=seed, size_group=bucket, count=len(subset),
                                   **{k: statistics.mean(float(r[k]) for r in subset) if subset else ""
                                      for k in ("dice", "iou", "precision", "recall")}))
            for rank, row in enumerate(sorted(rows, key=lambda r: float(r["dice"]))[:10], 1):
                worst.append(dict(experiment=exp, seed=seed, rank=rank, id=row["id"],
                                  dice=row["dice"], iou=row["iou"], foreground_fraction=row["foreground_fraction"],
                                  error_category="", review_note=""))
    write_csv("size_groups.csv", groups)
    write_csv("worst10_review.csv", worst)
    with (RESULTS / "test.csv").open(newline="", encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    final = []
    for exp in ("E3", "E4"):
        selected = [r for r in runs if r["run"].startswith(exp)]
        row = dict(experiment=exp, model=selected[0]["model"], seeds=len(selected), split="test", threshold=0.5)
        for metric in ("test_dice", "test_iou", "precision", "recall", "train_minutes", "ms_per_image"):
            values = [float(r[metric]) for r in selected]
            row[metric + "_mean"] = statistics.mean(values)
            row[metric + "_std"] = statistics.stdev(values)
        row["params"] = selected[0]["params"]
        final.append(row)
    write_csv("results_final.csv", final)
    print("Saved E3/E4 summary, size groups and 60 worst-case review rows; error labels require image review.")


if __name__ == "__main__":
    main()
