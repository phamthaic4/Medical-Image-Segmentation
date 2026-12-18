"""Verify the six fixed E3/E4 test evaluations exported from Colab."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--recovery-manifest", type=Path)
    args = parser.parse_args()
    with args.archive.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == args.sha256
    dest = ROOT / "runs/long/final_test_20261123"
    public = ROOT / "results/long/test_20261123"
    assert not dest.exists() and not public.exists(), "Refusing to overwrite results"
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            p = Path(member.filename.replace("\\", "/"))
            assert not p.is_absolute() and ".." not in p.parts
            assert p.parts[0] == dest.name
        assert archive.testzip() is None
        archive.extractall(dest.parent)
    e3 = json.loads((ROOT / "runs/long/e3_test_upload_20261123/manifest.json").read_text())
    e4 = json.loads((ROOT / "results/long/e4_20261123/provenance.json").read_text())
    recovery = json.loads(args.recovery_manifest.read_text()) if args.recovery_manifest else None
    with (ROOT / "data/splits/splits.csv").open(newline="", encoding="utf-8") as f:
        expected_ids = {r["id"] for r in csv.DictReader(f) if r["split"] == "test"}
    rows, provenance = [], []
    for exp in ("E3", "E4"):
        for seed in (0, 1, 2):
            folder = dest / f"{exp}_s{seed}_test"
            summary = json.loads((folder / "summary.json").read_text())
            assert summary["split"] == "test" and summary["count"] == 100
            assert summary["seed"] == seed and summary["threshold"] == 0.5 and summary["img_size"] == 256
            if exp == "E3":
                info = e3[f"E3_s{seed}_inference.pth"]
                source = ROOT / info["source"]
                with source.open("rb") as f:
                    assert hashlib.file_digest(f, "sha256").hexdigest() == info["source_sha256"]
                expected_hash = recovery[f"E3_s{seed}.pth"]["sha256"] if recovery else info["sha256"]
                assert summary["checkpoint_sha256"] == expected_hash
                if recovery:
                    assert recovery[f"E3_s{seed}.pth"]["source_sha256"] == info["source_sha256"]
                assert summary["epoch"] == info["epoch"]
                run = source.parent
                lr, budget, model = 0.0003, 40, "segformer_b2_pre"
            else:
                name = f"E4_segformer_scratch_bcedice_lr0.0001_s{seed}_ep100"
                run = ROOT / "runs/long/colab_e4_20261123" / name
                original_hash = e4["checkpoint_sha256"][f"{name}/best.pth"]
                if recovery:
                    assert recovery[f"E4_s{seed}.pth"]["source_sha256"] == original_hash
                    assert summary["checkpoint_sha256"] == recovery[f"E4_s{seed}.pth"]["sha256"]
                else:
                    assert summary["checkpoint_sha256"] == original_hash
                lr, budget, model = 0.0001, 100, "segformer_b2_scratch"
            training = json.loads((run / "summary.json").read_text())
            assert summary["epoch"] == training["best_epoch"]
            with (folder / "per_image.csv").open(newline="", encoding="utf-8") as f:
                images = list(csv.DictReader(f))
            assert len(images) == 100 and {r["id"] for r in images} == expected_ids
            for key in ("dice", "iou", "precision", "recall", "ms_per_image"):
                assert abs(statistics.mean(float(r[key]) for r in images) - summary["metrics"][key]) < 1e-7
            assert {p.stem for p in (folder / "predictions").glob("*.npz")} == expected_ids
            assert (folder / "figures/predictions.png").stat().st_size > 1000
            rows.append(dict(run=run.name, model=model, loss="bce_dice", aug="basic", img_size=256,
                             lr=lr, seed=seed, epochs=budget, best_val_dice=training["best_val_dice"],
                             test_dice=summary["metrics"]["dice"], test_iou=summary["metrics"]["iou"],
                             precision=summary["metrics"]["precision"], recall=summary["metrics"]["recall"],
                             params=summary["params"], train_minutes=training["train_minutes"],
                             ms_per_image=summary["metrics"]["ms_per_image"]))
            provenance.append(dict(experiment=exp, seed=seed, best_epoch=summary["epoch"],
                                   checkpoint_sha256=summary["checkpoint_sha256"],
                                   source_checkpoint=str((run / "best.pth").relative_to(ROOT)),
                                   device=summary["device"], amp=summary["amp"]))
    public.mkdir(parents=True)
    for name in ("environment.txt", "protocol.json", "recovery_checkpoint_manifest.json", "e3_checkpoint_manifest.json"):
        if (dest / name).exists():
            shutil.copy2(dest / name, public / name)
    for folder in sorted(dest.glob("E*_s*_test")):
        target = public / folder.name
        target.mkdir()
        for name in ("per_image.csv", "summary.json"):
            shutil.copy2(folder / name, target / name)
        shutil.copytree(folder / "figures", target / "figures")
    aggregate = {}
    for exp in ("E3", "E4"):
        selected = [r for r in rows if r["run"].startswith(exp)]
        aggregate[exp] = {k: dict(mean=statistics.mean(r[k] for r in selected),
                                  sample_std=statistics.stdev(r[k] for r in selected))
                          for k in ("test_dice", "test_iou", "precision", "recall")}
    with (public / "test.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    common = ROOT / "results/results.csv"
    previous = []
    if common.exists():
        with common.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == list(rows[0])
            previous = list(reader)
        assert not ({r["run"] for r in previous} & {r["run"] for r in rows})
    with common.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(previous + rows)
    manifest = dict(split="test", threshold=0.5, img_size=256, count_per_seed=100,
                    archive_sha256=args.sha256,
                    source="Google Colab / CPU artifact recovery" if recovery else "Google Colab / Tesla T4",
                    checkpoints=provenance, aggregate=aggregate,
                    note="Inference-only exports preserve original model state/config/epoch; no retraining or test tuning",
                    recovery_replay=bool(recovery),
                    original_gpu_aggregate="../test_gpu_logged_20261123.json" if recovery else None)
    if recovery:
        logged = json.loads((ROOT / "results/long/test_gpu_logged_20261123.json").read_text())
        manifest["cpu_minus_gpu_mean"] = {
            exp: {metric: aggregate[exp][metric]["mean"] - logged["aggregate"][exp][gpu_metric]["mean"]
                  for metric, gpu_metric in (("test_dice", "dice"), ("test_iou", "iou"),
                                             ("precision", "precision"), ("recall", "recall"))}
            for exp in ("E3", "E4")}
    (public / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(verified_evaluations=6, verified_images=600, aggregate=aggregate), indent=2))


if __name__ == "__main__":
    main()
