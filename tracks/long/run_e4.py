"""Run planned E4 LR search (40 epochs), then three seeds (100 epochs).

Validation only. Existing completed runs are verified before reuse; partial runs
stop the pipeline rather than overwrite checkpoints. Pipeline state is local.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs" / "long"
CONFIG = "tracks/long/configs/e4_segformer_scratch.yaml"
STATE = RUNS / "e4_pipeline.json"


def save_state(**values):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(values, indent=2), encoding="utf-8")
    temporary.replace(STATE)


def train(lr, seed, epochs):
    name = f"E4_segformer_scratch_bcedice_lr{lr:g}_s{seed}_ep{epochs}"
    run = RUNS / name
    if not run.exists():
        subprocess.run([sys.executable, "tracks/long/train.py", "--config", CONFIG,
                        "--lr", str(lr), "--seed", str(seed), "--epochs", str(epochs)],
                       cwd=ROOT, check=True)
    console = (run / "console.log").read_text(encoding="utf-8").splitlines()
    if not console or "Finished |" not in console[-1]:
        raise RuntimeError(f"Run incomplete; inspect manually: {run}")
    for filename in ("best.pth", "last.pth", "config.yaml", "log.csv"):
        if not (run / filename).is_file():
            raise RuntimeError(f"Missing {filename}: {run}")
    return run, json.loads((run / "summary.json").read_text(encoding="utf-8"))


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    search = []
    for lr in (0.001, 0.0003, 0.0001):
        save_state(stage="lr_search", current_lr=lr, completed_search=search,
                   protocol="seed 0 LR search 40 epochs; final seeds 0/1/2 at 100; no test")
        run, summary = train(lr, 0, 40)
        search.append(dict(lr=lr, run=run.name, best_val_dice=summary["best_val_dice"]))
    best = max(search, key=lambda item: item["best_val_dice"])
    finals = []
    for seed in (0, 1, 2):
        save_state(stage="final_train", selected_lr=best["lr"], search=search,
                   current_seed=seed, completed_final=finals)
        run, summary = train(best["lr"], seed, 100)
        evaluation = RUNS / "evaluations" / f"{run.name}_val"
        if not (evaluation / "summary.json").exists():
            subprocess.run([sys.executable, "src/evaluate.py", "--checkpoint", str(run / "best.pth"),
                            "--output", str(evaluation), "--save-predictions"], cwd=ROOT, check=True)
        if not (evaluation / "figures").exists():
            subprocess.run([sys.executable, "scripts/visualize.py", "--log", str(run / "log.csv"),
                            "--evaluation", str(evaluation), "--output", str(evaluation / "figures")],
                           cwd=ROOT, check=True)
        finals.append(dict(seed=seed, run=run.name, **summary))
    save_state(stage="finished", selected_lr=best["lr"], search=search,
               final=finals, test_evaluated=False)
    print("E4 pipeline finished; validation only", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        previous = json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}
        save_state(**{**previous, "stage": "failed", "error": str(error)})
        raise
