"""Kiểm tra khớp ảnh-mask của Kvasir-SEG và tạo data/splits/splits.csv (800/100/100, seed 42).

Chạy: python scripts/make_splits.py
"""
import csv
import random
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data/raw/Kvasir-SEG/images"
MASK_DIR = ROOT / "data/raw/Kvasir-SEG/masks"
OUT = ROOT / "data/splits/splits.csv"
SEED, N_TRAIN, N_VAL, N_TEST = 42, 800, 100, 100


def main():
    imgs = {p.stem: p for p in IMG_DIR.glob("*.jpg")}
    masks = {p.stem: p for p in MASK_DIR.glob("*.jpg")}

    only_img = sorted(imgs.keys() - masks.keys())
    only_mask = sorted(masks.keys() - imgs.keys())
    print(f"images={len(imgs)} masks={len(masks)}")
    print(f"ảnh thiếu mask: {only_img}\nmask thiếu ảnh: {only_mask}")

    ids = sorted(imgs.keys() & masks.keys())
    bad_size = [i for i in ids if Image.open(imgs[i]).size != Image.open(masks[i]).size]
    print(f"cặp lệch kích thước: {len(bad_size)} {bad_size[:5]}")

    if only_img or only_mask or bad_size or len(ids) != N_TRAIN + N_VAL + N_TEST:
        sys.exit("Dữ liệu không khớp, dừng.")

    random.Random(SEED).shuffle(ids)
    split = ["train"] * N_TRAIN + ["val"] * N_VAL + ["test"] * N_TEST
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "split"])
        w.writerows(zip(ids, split))
    print(f"Đã ghi {OUT}: {N_TRAIN}/{N_VAL}/{N_TEST}")


if __name__ == "__main__":
    main()
