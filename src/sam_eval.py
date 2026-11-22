"""E6: đánh giá SAM ViT-B zero-shot trên tập test Kvasir-SEG (C phụ trách, §6.6 của kế hoạch).

SAM không được fine-tune. Ta đưa cho SAM một "gợi ý" (prompt) lấy từ mask thật (ground truth):
    box        : hộp bao quanh từng vùng polyp (mỗi thành phần liên thông 1 hộp)
    box_noisy  : hộp như trên nhưng dịch/giãn ngẫu nhiên ~10% kích thước hộp (gần thực tế hơn)
    point      : 1 điểm dương nằm sâu nhất bên trong mỗi vùng polyp
→ Vì prompt lấy từ ground truth, kết quả là CẬN TRÊN LẠC QUAN của SAM, không so sánh ngang hàng
  được với U-Net/SegFormer (hai mô hình kia không được "nhìn" mask thật). Phải ghi rõ trong báo cáo.

Quy ước (chọn 1 cách, dùng thống nhất):
- Polyp nhiều vùng rời nhau → mỗi thành phần liên thông 1 prompt, mask cuối = HỢP các mask SAM trả về.
- Bỏ các vùng quá nhỏ (< MIN_AREA_FRAC diện tích ảnh) vì thường là nhiễu nén JPEG của mask.
- multimask_output=False (SAM chỉ trả 1 mask cho mỗi prompt).
- SAM chạy trên ảnh GỐC; sau đó mask dự đoán và mask thật cùng được đưa về 256×256 bằng nearest
  để tính Dice/IoU giống hệt các mô hình khác (§4.4).

Cách chạy (từ thư mục gốc repo, cần `pip install transformers` và mạng để tải facebook/sam-vit-base lần đầu):
    python src/sam_eval.py --prompt box --limit 5          # thử nhanh 5 ảnh (việc ngày 23/11), không ghi results.csv
    python src/sam_eval.py --prompt box                    # đủ 100 ảnh test
    python src/sam_eval.py --prompt box_noisy --seed 0
    python src/sam_eval.py --prompt point
Kết quả: results/sam/per_image_E6_sam_vitb_{prompt}.csv (từng ảnh) + 1 dòng trong results/results.csv.
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PROMPTS = ("box", "box_noisy", "point")
MIN_AREA_FRAC = 0.001  # vùng < 0.1% diện tích ảnh bị bỏ qua khi tạo prompt
EVAL_SIZE = 256


# ----------------------------------------------------------------------------- tạo prompt từ mask thật
def components(mask: np.ndarray, min_area_frac=MIN_AREA_FRAC):
    """Tách mask nhị phân H×W thành các thành phần liên thông (8-láng giềng), bỏ vùng quá nhỏ.
    Trả list mask con, sắp theo diện tích giảm dần. Nếu mọi vùng đều nhỏ thì giữ vùng lớn nhất."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = [(stats[i, cv2.CC_STAT_AREA], labels == i) for i in range(1, n)]
    comps.sort(key=lambda t: -t[0])
    keep = [m for a, m in comps if a >= min_area_frac * mask.size]
    return keep or [m for _, m in comps[:1]]


def mask_to_box(m: np.ndarray):
    """Hộp [x0, y0, x1, y1] (tọa độ pixel ảnh gốc) bao quanh mask."""
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def jitter_box(box, h, w, rng, frac=0.1):
    """Dịch tâm và giãn/co mỗi chiều ngẫu nhiên trong khoảng ±frac kích thước hộp, rồi cắt về trong ảnh."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    cx, cy = (x0 + x1) / 2 + rng.uniform(-frac, frac) * bw, (y0 + y1) / 2 + rng.uniform(-frac, frac) * bh
    bw, bh = bw * (1 + rng.uniform(-frac, frac)), bh * (1 + rng.uniform(-frac, frac))
    return [float(np.clip(cx - bw / 2, 0, w - 1)), float(np.clip(cy - bh / 2, 0, h - 1)),
            float(np.clip(cx + bw / 2, 0, w - 1)), float(np.clip(cy + bh / 2, 0, h - 1))]


def inner_point(m: np.ndarray):
    """Điểm [x, y] nằm SÂU NHẤT trong mask (xa biên nhất, theo distance transform).
    Không dùng trọng tâm vì với polyp hình lưỡi liềm/chữ C, trọng tâm có thể rơi ra ngoài polyp."""
    dist = cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(dist.argmax()), dist.shape)
    return [float(x), float(y)]


def make_prompts(mask: np.ndarray, kind: str, rng=None):
    """Trả list prompt cho 1 ảnh: mỗi phần tử là 1 hộp [x0,y0,x1,y1] hoặc 1 điểm [x,y]."""
    comps = components(mask)
    h, w = mask.shape
    if kind == "box":
        return [mask_to_box(c) for c in comps]
    if kind == "box_noisy":
        return [jitter_box(mask_to_box(c), h, w, rng) for c in comps]
    if kind == "point":
        return [inner_point(c) for c in comps]
    raise ValueError(f"prompt phải là một trong {PROMPTS}")


# ----------------------------------------------------------------------------- metric
def binary_metrics(pred: np.ndarray, gt: np.ndarray, eps=1e-7):
    """Dice/IoU/Precision/Recall cho 1 cặp mask nhị phân (cùng công thức §6.5)."""
    p, g = pred.astype(bool), gt.astype(bool)
    tp, fp, fn = np.sum(p & g), np.sum(p & ~g), np.sum(~p & g)
    return {"dice": (2 * tp + eps) / (2 * tp + fp + fn + eps), "iou": (tp + eps) / (tp + fp + fn + eps),
            "precision": (tp + eps) / (tp + fp + eps), "recall": (tp + eps) / (tp + fn + eps)}


def to_eval_size(m: np.ndarray, size=EVAL_SIZE):
    return cv2.resize(m.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)


# ----------------------------------------------------------------------------- SAM
class SamPredictor:
    """Bọc SamModel của Hugging Face: tính embedding ảnh 1 lần, rồi chạy decoder cho từng prompt."""

    def __init__(self, name="facebook/sam-vit-base", device=None):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SamProcessor.from_pretrained(name)
        self.model = SamModel.from_pretrained(name).to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def predict(self, image: np.ndarray, prompts, kind: str) -> np.ndarray:
        """image H×W×3 uint8 (RGB). Trả mask bool H×W = hợp các mask của từng prompt."""
        torch = self.torch
        with torch.no_grad():
            inp = self.processor(images=image, return_tensors="pt").to(self.device)
            emb = self.model.get_image_embeddings(inp["pixel_values"])
            out_mask = np.zeros(image.shape[:2], dtype=bool)
            for pr in prompts:
                kw = {"input_boxes": [[pr]]} if kind.startswith("box") else {"input_points": [[pr]]}
                inp = self.processor(images=image, return_tensors="pt", **kw).to(self.device)
                inp.pop("pixel_values")
                out = self.model(**inp, image_embeddings=emb, multimask_output=False)
                masks = self.processor.image_processor.post_process_masks(
                    out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())
                out_mask |= masks[0][0, 0].numpy().astype(bool)  # ngưỡng 0 trên logits (mặc định của SAM)
        return out_mask


# ----------------------------------------------------------------------------- chạy đánh giá
def load_pair(root: Path, id_: str):
    img = np.array(Image.open(root / "images" / f"{id_}.jpg").convert("RGB"))
    mask = (np.array(Image.open(root / "masks" / f"{id_}.jpg").convert("L")) > 127).astype(np.uint8)
    return img, mask


def run(prompt="box", root="data/raw/Kvasir-SEG", splits="data/splits/splits.csv", split="test",
        limit=None, seed=0, model_name="facebook/sam-vit-base", out_dir="results/sam",
        results_csv="results/results.csv", predictor=None):
    root = Path(root)
    ids = pd.read_csv(splits).query("split == @split")["id"].tolist()
    if limit:
        ids = ids[:limit]
    predictor = predictor or SamPredictor(model_name)
    rng = np.random.default_rng(seed)
    rows, t_total = [], 0.0
    for i, id_ in enumerate(ids, 1):
        img, gt = load_pair(root, id_)
        prompts = make_prompts(gt, prompt, rng)
        t = time.perf_counter()
        pred = predictor.predict(img, prompts, prompt)
        t_total += time.perf_counter() - t
        m = binary_metrics(to_eval_size(pred), to_eval_size(gt))
        rows.append({"id": id_, "n_prompts": len(prompts), "gt_area_frac": float(gt.mean()), **m})
        print(f"[{i:3d}/{len(ids)}] {id_}: Dice {m['dice']:.4f} | IoU {m['iou']:.4f} | {len(prompts)} prompt")

    df = pd.DataFrame(rows)
    run_name = f"E6_sam_vitb_{prompt}" + (f"_s{seed}" if prompt == "box_noisy" else "")
    summary = {"run": run_name, "model": "sam_vit_b", "img_size": EVAL_SIZE, "seed": seed,
               "test_dice": round(df["dice"].mean(), 4), "test_iou": round(df["iou"].mean(), 4),
               "precision": round(df["precision"].mean(), 4), "recall": round(df["recall"].mean(), 4),
               "params": getattr(predictor, "n_params", ""), "ms_per_image": round(1000 * t_total / len(ids), 1)}
    print(f"\n{run_name} trên {len(ids)} ảnh {split}: Dice {summary['test_dice']:.4f} ± {df['dice'].std():.4f} | "
          f"IoU {summary['test_iou']:.4f} | P {summary['precision']:.4f} | R {summary['recall']:.4f} | "
          f"{summary['ms_per_image']} ms/ảnh")
    print("5 ảnh SAM làm kém nhất:\n" + df.nsmallest(5, "dice")[["id", "dice", "gt_area_frac", "n_prompts"]].to_string(index=False))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = "_limit" + str(limit) if limit else ""
    df.to_csv(out / f"per_image_{run_name}{tag}.csv", index=False)
    if not limit and split == "test":  # chạy thử (--limit) thì không ghi vào bảng kết quả chung
        from src.train import RESULT_COLUMNS, append_csv
        append_csv(results_csv, summary, RESULT_COLUMNS)
    return summary, df


def main(argv=None):
    ap = argparse.ArgumentParser(description="E6: SAM zero-shot trên Kvasir-SEG.")
    ap.add_argument("--prompt", choices=PROMPTS, default="box")
    ap.add_argument("--root", default="data/raw/Kvasir-SEG")
    ap.add_argument("--splits", default="data/splits/splits.csv")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (thử nhanh)")
    ap.add_argument("--seed", type=int, default=0, help="seed cho nhiễu hộp (box_noisy)")
    ap.add_argument("--model", default="facebook/sam-vit-base")
    args = ap.parse_args(argv)
    run(args.prompt, args.root, args.splits, args.split, args.limit, args.seed, args.model)


if __name__ == "__main__":
    main()
