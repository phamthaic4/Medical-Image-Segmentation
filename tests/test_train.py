"""Smoke test cho src/train.py trên dữ liệu giả + mô hình giả (không cần Kvasir).
Chạy từ gốc repo: python -m pytest tests/ hoặc python tests/test_train.py"""
import csv
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.losses import LOSS_NAMES
from src.train import apply_overrides, load_config, train

DEBUG = Path(__file__).resolve().parents[1] / "configs" / "debug.yaml"


def _cfg(tmp, *sets):
    cfg = load_config(DEBUG)
    return apply_overrides(cfg, [f"log.runs_dir={tmp}", f"log.results_csv={tmp}/results.csv", *sets])


def _rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_config_inherits_base():
    cfg = load_config(DEBUG)
    assert cfg["model"]["name"] == "dummy" and cfg["optim"]["weight_decay"] == 1e-4  # lấy từ base.yaml
    cfg = apply_overrides(cfg, ["optim.lr=3e-4", "train.eval_test=false", "seed=2"])
    assert cfg["optim"]["lr"] == 3e-4 and cfg["train"]["eval_test"] is False and cfg["seed"] == 2


def test_full_run_writes_outputs_and_learns():
    tmp = tempfile.mkdtemp()
    try:
        res = train(_cfg(tmp), no_wandb=True)
        run = Path(tmp) / "DEBUG_dummy_bcedice_s0"
        for f in ("config.yaml", "log.csv", "best.pth", "last.pth"):
            assert (run / f).exists(), f
        assert len(_rows(run / "log.csv")) == 8
        assert res["best_val_dice"] > 0.8 and res["test_dice"] > 0.8
        assert _rows(Path(tmp) / "results.csv")[0]["run"] == "DEBUG_dummy_bcedice_s0"
    finally:
        shutil.rmtree(tmp)


def test_resume_continues_and_refuses_silent_overwrite():
    tmp = tempfile.mkdtemp()
    try:
        train(_cfg(tmp, "train.epochs=3", "train.eval_test=false"), no_wandb=True)
        try:
            train(_cfg(tmp, "train.epochs=3"), no_wandb=True)
            raise AssertionError("phải báo lỗi khi run đã tồn tại")
        except FileExistsError:
            pass
        train(_cfg(tmp, "train.epochs=5"), resume=True, no_wandb=True)
        epochs = [int(r["epoch"]) for r in _rows(Path(tmp) / "DEBUG_dummy_bcedice_s0" / "log.csv")]
        assert epochs == [0, 1, 2, 3, 4]
    finally:
        shutil.rmtree(tmp)


def test_early_stopping():
    tmp = tempfile.mkdtemp()
    try:
        # LR = 0 → mô hình không học → val Dice không tăng → dừng sau 1 + patience epoch
        res = train(_cfg(tmp, "optim.lr=0.0", "train.early_stop_patience=2", "train.eval_test=false"), no_wandb=True)
        assert res["epochs"] == 3
    finally:
        shutil.rmtree(tmp)


def _fake_kvasir(root, n=12):
    """Tạo thư mục giống hệt Kvasir-SEG (images/*.jpg, masks/*.jpg) + splits.csv, ảnh kích thước lệch nhau."""
    import numpy as np
    from PIL import Image
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir()
    rows = ["id,split"]
    for i in range(n):
        g = np.random.default_rng(i)
        h, w = int(g.integers(300, 500)), int(g.integers(400, 600))
        yy, xx = np.mgrid[:h, :w]
        mask = ((yy - h / 2) ** 2 + (xx - w / 3) ** 2 <= (h / 5) ** 2).astype(np.uint8) * 255
        img = (g.integers(0, 120, size=(h, w, 3)) + (mask[..., None] > 0) * 120).astype(np.uint8)
        Image.fromarray(img).save(root / "images" / f"img{i}.jpg")
        Image.fromarray(mask).save(root / "masks" / f"img{i}.jpg")
        rows.append(f"img{i},{'train' if i < 8 else 'val' if i < 10 else 'test'}")
    (root / "splits.csv").write_text("\n".join(rows))


def test_runs_with_dataset_py_of_A():
    """train.py + get_dataloaders của A (ảnh JPG thật trên đĩa, resize, augment, nhị phân hóa mask)."""
    tmp = Path(tempfile.mkdtemp())
    try:
        _fake_kvasir(tmp / "kv")
        res = train(_cfg(tmp, "data.name=kvasir", f"data.root={tmp / 'kv'}", f"data.splits={tmp / 'kv' / 'splits.csv'}",
                         "data.aug=strong", "train.batch_size=4", "train.epochs=3"), no_wandb=True)
        assert res["epochs"] == 3 and 0 <= res["test_dice"] <= 1
    finally:
        shutil.rmtree(tmp)


def test_every_loss_and_cpu():
    tmp = tempfile.mkdtemp()
    try:
        for name in LOSS_NAMES:
            res = train(_cfg(tmp, f"loss={name}", f"exp=DEBUG_{name}", "train.epochs=2", "device=cpu"), no_wandb=True)
            assert res["test_dice"] >= 0, name
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK ", k)
    print("Tất cả test đều qua")
