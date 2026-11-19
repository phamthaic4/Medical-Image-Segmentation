"""Smoke test cho dataset/transforms. Chạy từ gốc repo: python -m pytest tests/ hoặc python tests/test_dataset.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import get_dataloaders

CFG = {"seed": 0, "data": {"img_size": 256, "aug": "strong", "splits": "data/splits/splits.csv"},
       "train": {"batch_size": 4, "num_workers": 0}}


def test_dataloaders():
    train, val, test = get_dataloaders(CFG)
    assert (len(train.dataset), len(val.dataset), len(test.dataset)) == (800, 100, 100)
    for loader in (train, val, test):
        b = next(iter(loader))
        assert b["image"].shape == (4, 3, 256, 256) and b["image"].dtype.is_floating_point
        assert b["mask"].shape == (4, 1, 256, 256)
        assert set(b["mask"].unique().tolist()) <= {0.0, 1.0}
        assert len(b["id"]) == 4
    assert not set(train.dataset.ids) & set(test.dataset.ids)


if __name__ == "__main__":
    test_dataloaders()
    print("OK")
