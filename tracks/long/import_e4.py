"""Verify and import a Colab E4 export, then publish validation-only evidence.

Does not import torch, load model code, evaluate test or overwrite old artifacts.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import zipfile
import zlib

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--notebook", type=Path, required=True)
    parser.add_argument("--tag", default="20261123")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Verify a previous extraction against ZIP CRC before publishing")
    args = parser.parse_args()
    if not args.tag.isalnum():
        parser.error("tag must be alphanumeric")
    destination = ROOT / "runs/long" / f"colab_e4_{args.tag}"
    public = ROOT / "results/long" / f"e4_{args.tag}"
    if public.exists() or (destination.exists() and not args.verify_existing):
        raise FileExistsError("Import destination already exists; choose a fresh tag")
    with zipfile.ZipFile(args.archive) as archive:
        for member in archive.infolist():
            name = member.filename.replace("\\", "/")
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "long":
                raise ValueError(f"Unexpected archive entry: {name}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"ZIP CRC failure: {bad}")
        destination.mkdir(parents=True, exist_ok=args.verify_existing)
        for member in archive.infolist():
            parts = Path(member.filename.replace("\\", "/")).parts[1:]
            if not parts:
                continue
            target = destination.joinpath(*parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive entry escapes destination")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and args.verify_existing:
                    assert target.stat().st_size == member.file_size, target
                    crc = 0
                    with target.open("rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            crc = zlib.crc32(chunk, crc)
                    assert crc == member.CRC, target
                    continue
                with archive.open(member) as source, target.open("xb") as sink:
                    shutil.copyfileobj(source, sink)
    state = json.loads((destination / "e4_pipeline.json").read_text(encoding="utf-8"))
    assert state["stage"] == "finished" and state["test_evaluated"] is False
    assert len(state["search"]) == 3 and len(state["final"]) == 3
    rows, hashes = [], {}
    for run in sorted(destination.glob("E4_*")):
        if not run.is_dir():
            continue
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        assert summary["test_evaluated"] is False
        assert "Finished |" in (run / "console.log").read_text(encoding="utf-8").splitlines()[-1]
        with (run / "log.csv").open(encoding="utf-8", newline="") as stream:
            log = list(csv.DictReader(stream))
        best = max(log, key=lambda row: float(row["val_dice"]))
        assert int(best["epoch"]) == summary["best_epoch"]
        assert abs(float(best["val_dice"]) - summary["best_val_dice"]) < 1e-7
        for name in ("best.pth", "last.pth"):
            checkpoint = run / name
            assert checkpoint.stat().st_size > 1000
            hashes[f"{run.name}/{name}"] = sha256(checkpoint)
    assert len(hashes) == 12, "Expected best + last checkpoint for all six runs"
    for final in sorted(state["final"], key=lambda row: row["seed"]):
        run = destination / final["run"]
        evaluation = destination / "evaluations" / f"{run.name}_val"
        summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
        assert summary["split"] == "val" and summary["count"] == 100 and summary["threshold"] == 0.5
        assert summary["checkpoint_sha256"] == hashes[f"{run.name}/best.pth"]
        with (evaluation / "per_image.csv").open(encoding="utf-8", newline="") as stream:
            images = list(csv.DictReader(stream))
        assert len(images) == len({row["id"] for row in images}) == 100
        with (ROOT / "data/splits/splits.csv").open(encoding="utf-8", newline="") as stream:
            expected = {row["id"] for row in csv.DictReader(stream) if row["split"] == "val"}
        assert {row["id"] for row in images} == expected
        for metric in ("dice", "iou", "precision", "recall"):
            assert abs(statistics.mean(float(row[metric]) for row in images) - summary["metrics"][metric]) < 1e-7
        for filename in ("curves.png", "predictions.png"):
            assert (evaluation / "figures" / filename).stat().st_size > 1000
        rows.append(dict(run=run.name, model="segformer_b2_scratch", loss="bce_dice", aug="basic",
                         img_size=256, lr=state["selected_lr"], seed=final["seed"],
                         epoch_budget=100, best_epoch=summary["epoch"], last_epoch=final["last_epoch"],
                         split="val", threshold=0.5, **summary["metrics"], params=summary["params"],
                         train_minutes=final["train_minutes"], checkpoint_sha256=summary["checkpoint_sha256"]))
    assert {row["seed"] for row in rows} == {0, 1, 2}
    shutil.copy2(args.notebook, destination / "E4_remote_executed.ipynb")
    public.mkdir(parents=True)
    with (public / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        source = destination / "evaluations" / f"{row['run']}_val"
        target = public / f"seed_{row['seed']}"
        target.mkdir()
        shutil.copy2(source / "per_image.csv", target / "per_image.csv")
        shutil.copy2(source / "summary.json", target / "summary.json")
        shutil.copytree(source / "figures", target / "figures")
    aggregates = {key: {"mean": statistics.mean(row[key] for row in rows),
                        "sample_std": statistics.stdev(row[key] for row in rows)}
                  for key in ("dice", "iou", "precision", "recall")}
    manifest = dict(source="Google Colab / Tesla T4", notebook_url="https://colab.research.google.com/drive/1n-uNgbg5ZnXXC_tEcezCvw0TMHL_1vCo",
                    local_artifacts=str(destination.relative_to(ROOT)), archive_sha256=sha256(args.archive),
                    test_evaluated=False, metrics_split="val", selected_lr=state["selected_lr"],
                    checkpoint_sha256=hashes, aggregate=aggregates)
    (public / "provenance.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    shutil.copy2(destination / "remote_environment.txt", public / "environment.txt")
    print(json.dumps(dict(artifacts=str(destination), results=str(public), verified_runs=6,
                         verified_checkpoints=12, verified_val_images=300, aggregate=aggregates), indent=2))


if __name__ == "__main__":
    main()
