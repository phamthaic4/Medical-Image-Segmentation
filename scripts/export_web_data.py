"""Xuất dữ liệu tĩnh cho frontend Next.js (`web/`).

Sinh ra:
- `web/public/samples/<id>.jpg` + `<id>_mask.png`: 8 ảnh test Kvasir-SEG (thu nhỏ) cho thư viện ảnh mẫu.
- `web/src/data/samples.json`: danh sách ảnh mẫu, nhóm kích thước polyp, Dice của U-Net-R34 (E2) trên ảnh đó.
- `web/src/data/benchmark.json`: bảng `results/results_final.csv` + `results/stats_paired.csv`.
- `web/public/figures/`: vài hình tính sẵn (SAM overlay, lưới định tính CNN).

Chạy từ thư mục gốc repo:
    python scripts/export_web_data.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Kvasir-SEG"
WEB = ROOT / "web"
SAMPLES_DIR = WEB / "public" / "samples"
FIG_DIR = WEB / "public" / "figures"
DATA_DIR = WEB / "src" / "data"

MAX_SIDE = 768
SMALL, LARGE = 0.05, 0.20  # cùng ngưỡng nhóm kích thước với summarize_c.py / build_results_final.py
PICK = {"small": 2, "medium": 3, "large": 3}


def _num(v: str):
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and abs(f) > 1000 else f


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [{k: _num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def per_image_e2() -> dict[str, dict]:
    """Dice và diện tích polyp từng ảnh test, trung bình 3 seed của E2."""
    acc: dict[str, dict] = {}
    for s in range(3):
        p = ROOT / "results" / "c_track" / "test" / f"E2_unet_r34_bcedice_s{s}" / "per_image.csv"
        for row in read_csv(p):
            d = acc.setdefault(row["id"], {"dice": [], "fg": row["foreground_fraction"]})
            d["dice"].append(row["dice"])
    return {k: {"dice": mean(v["dice"]), "fg": v["fg"]} for k, v in acc.items()}


def bucket(fg: float) -> str:
    return "small" if fg < SMALL else ("large" if fg >= LARGE else "medium")


def pick_samples(stats: dict[str, dict]) -> list[tuple[str, dict]]:
    chosen: list[tuple[str, dict]] = []
    for b, n in PICK.items():
        group = sorted(((k, v) for k, v in stats.items() if bucket(v["fg"]) == b), key=lambda kv: kv[1]["dice"])
        if not group:
            continue
        # 1 ca khó (Dice thấp nhưng chưa phải hỏng hoàn toàn) + các ca quanh trung vị
        hard_idx = max(0, len(group) // 10)
        mid = len(group) // 2
        idxs = [hard_idx] + [mid + off for off in (0, 4, -4)][: n - 1]
        seen = set()
        for i in idxs:
            i = min(max(i, 0), len(group) - 1)
            if i not in seen:
                seen.add(i)
                chosen.append(group[i])
    return chosen


def save_sample(img_id: str) -> tuple[int, int]:
    img = Image.open(RAW / "images" / f"{img_id}.jpg").convert("RGB")
    mask = Image.open(RAW / "masks" / f"{img_id}.jpg").convert("L")
    scale = MAX_SIDE / max(img.size)
    size = (round(img.width * scale), round(img.height * scale)) if scale < 1 else img.size
    img = img.resize(size, Image.LANCZOS)
    mask = mask.resize(size, Image.NEAREST)
    mask = Image.fromarray(((np.array(mask) > 127) * 255).astype(np.uint8), mode="L")
    img.save(SAMPLES_DIR / f"{img_id}.jpg", quality=86, optimize=True)
    mask.save(SAMPLES_DIR / f"{img_id}_mask.png", optimize=True)
    return size


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    stats = per_image_e2()
    samples = []
    for img_id, st in pick_samples(stats):
        w, h = save_sample(img_id)
        samples.append({
            "id": img_id,
            "image": f"/samples/{img_id}.jpg",
            "mask": f"/samples/{img_id}_mask.png",
            "width": w,
            "height": h,
            "size_group": bucket(st["fg"]),
            "area_pct": round(st["fg"] * 100, 2),
            "e2_dice": round(st["dice"], 4),
        })
    (DATA_DIR / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")

    bench = {
        "experiments": read_csv(ROOT / "results" / "results_final.csv"),
        "paired": read_csv(ROOT / "results" / "stats_paired.csv"),
        "size_counts": {"small": 18, "medium": 57, "large": 25},
    }
    (DATA_DIR / "benchmark.json").write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")

    # Hình tính sẵn: thu nhỏ và lưu JPEG để trang tải nhanh
    for src, dst in [
        (ROOT / "results" / "sam" / "figures" / "E6_sam_overlays.png", "sam_overlays.jpg"),
    ]:
        if src.is_file():
            im = Image.open(src).convert("RGB")
            if im.width > 1400:
                im = im.resize((1400, round(im.height * 1400 / im.width)), Image.LANCZOS)
            im.save(FIG_DIR / dst, quality=82, optimize=True)

    print(f"Đã xuất {len(samples)} ảnh mẫu, {len(bench['experiments'])} thí nghiệm, {len(bench['paired'])} so sánh cặp.")


if __name__ == "__main__":
    main()
