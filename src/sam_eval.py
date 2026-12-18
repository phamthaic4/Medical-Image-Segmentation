"""E6: đánh giá SAM ViT-B zero-shot trên tập test Kvasir-SEG (C phụ trách, §6.6 của kế hoạch).

SAM không được fine-tune. Ta đưa cho SAM một "gợi ý" (prompt) lấy từ mask thật (ground truth):
    box        : hộp bao quanh từng vùng polyp (mỗi thành phần liên thông 1 hộp)
    box_noisy  : hộp như trên nhưng dịch/giãn ngẫu nhiên ~10% kích thước hộp (gần thực tế hơn)
    point      : 1 điểm dương nằm sâu nhất bên trong mỗi vùng polyp
→ Vì prompt lấy từ ground truth, kết quả là CẬN TRÊN LẠC QUAN của SAM, không so sánh ngang hàng
  được với U-Net/SegFormer (hai mô hình kia không được "nhìn" mask thật). Phải ghi rõ trong báo cáo.
    box_pred   : hộp bao quanh MASK DỰ ĐOÁN của một mô hình đã train (--pred-run, mỗi seed 1 checkpoint)
                 → pipeline tự động hoàn toàn (không dùng GT): so sánh công bằng với mô hình đó.
                 Mô hình không thấy polyp → không có hộp → SAM trả mask rỗng.

Quy ước (chọn 1 cách, dùng thống nhất):
- Polyp nhiều vùng rời nhau → mỗi thành phần liên thông 1 prompt, mask cuối = HỢP các mask SAM trả về.
- Bỏ các vùng quá nhỏ (< MIN_AREA_FRAC diện tích ảnh) vì thường là nhiễu nén JPEG của mask.
- multimask_output=False (SAM chỉ trả 1 mask cho mỗi prompt).
- SAM chạy trên ảnh GỐC; sau đó mask dự đoán và mask thật cùng được đưa về 256×256 bằng nearest
  để tính Dice/IoU giống hệt các mô hình khác (§4.4).
- Ảnh được mã hoá (image encoder ViT-B, bước nặng) MỘT lần, rồi dùng lại embedding cho mọi loại prompt.
  Nhờ vậy chạy cả 3 loại prompt chỉ tốn gần bằng 1 lần, và các prompt được so trên cùng một embedding.

Cách chạy (từ thư mục gốc repo, lần đầu cần mạng để tải facebook/sam-vit-base ~375 MB):
    python src/sam_eval.py --prompt box --limit 5                       # thử nhanh 5 ảnh, không ghi results.csv
    python src/sam_eval.py --prompt all --seeds 0 1 2 --save-vis 6      # E6 đầy đủ: box, box_noisy × 3 seed, point
    python src/sam_eval.py --prompt box_pred --pred-run E5_segformer_b2_bcedice --seeds 0 1 2
                                         # hộp từ dự đoán SegFormer-B2 (runs/{pred-run}_s{seed}/best.pth)
Kết quả:
    results/sam/per_image_{run}.csv   từng ảnh (Dice, IoU, P, R, diện tích polyp, nhóm kích thước)
    results/sam/summary_E6.csv        mỗi biến thể 1 dòng, có Dice theo nhóm polyp nhỏ/vừa/lớn
    results/sam/figures/*.png         lưới overlay (TP xanh lá, FP đỏ, FN vàng) cho ca tệ nhất và tốt nhất
    results/results.csv               1 dòng cho mỗi biến thể (chỉ khi chạy đủ tập test, không --limit)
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

PROMPTS = ("box", "box_noisy", "point")  # prompt lấy từ GT ('all' = cả 3)
PRED_PROMPT = "box_pred"                  # prompt lấy từ dự đoán của mô hình đã train
MIN_AREA_FRAC = 0.001  # vùng < 0.1% diện tích ảnh bị bỏ qua khi tạo prompt
EVAL_SIZE = 256
SIZE_BINS = ((0.05, "small"), (0.20, "medium"), (1.01, "large"))  # §5.3: nhỏ < 5%, vừa 5–20%, lớn > 20%


def size_group(area_frac: float) -> str:
    """Nhóm kích thước polyp theo tỉ lệ diện tích mask trên ảnh (§5.3)."""
    for hi, name in SIZE_BINS:
        if area_frac < hi:
            return name
    return "large"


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
    if kind in ("box", PRED_PROMPT):  # box_pred: `mask` là mask dự đoán, không phải GT
        if not mask.any():
            return []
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
    """Bọc SamModel của Hugging Face. Cách dùng:
        emb = sam.embed(image)                         # image encoder ViT-B: nặng, chạy 1 lần mỗi ảnh
        mask = sam.predict(image, prompts, kind, emb)  # prompt encoder + mask decoder: nhẹ, chạy cho từng prompt
    """

    def __init__(self, name="facebook/sam-vit-base", device=None):
        import torch
        from transformers import SamModel, SamProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = SamProcessor.from_pretrained(name)
        self.model = SamModel.from_pretrained(name).to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def embed(self, image: np.ndarray):
        with self.torch.no_grad():
            inp = self.processor(images=image, return_tensors="pt").to(self.device)
            return self.model.get_image_embeddings(inp["pixel_values"])

    def predict(self, image: np.ndarray, prompts, kind: str, emb=None) -> np.ndarray:
        """image H×W×3 uint8 (RGB). Trả mask bool H×W = hợp các mask của từng prompt."""
        torch = self.torch
        emb = self.embed(image) if emb is None else emb
        out_mask = np.zeros(image.shape[:2], dtype=bool)
        with torch.no_grad():
            for pr in prompts:
                kw = {"input_boxes": [[pr]]} if kind.startswith("box") else {"input_points": [[pr]]}
                inp = self.processor(images=image, return_tensors="pt", **kw).to(self.device)
                inp.pop("pixel_values")
                out = self.model(**inp, image_embeddings=emb, multimask_output=False)
                masks = self.processor.image_processor.post_process_masks(
                    out.pred_masks.cpu(), inp["original_sizes"].cpu(), inp["reshaped_input_sizes"].cpu())
                out_mask |= masks[0][0, 0].numpy().astype(bool)  # ngưỡng 0 trên logits (mặc định của SAM)
        if self.device == "cuda":
            torch.cuda.synchronize()  # để đo thời gian đúng
        return out_mask


# ----------------------------------------------------------------------------- mask dự đoán của mô hình đã train
def predict_source_masks(run_name: str, root: Path, ids, device=None) -> dict:
    """Chạy checkpoint runs/{run_name}/best.pth trên các ảnh `ids`; trả {id: mask bool ở độ phân giải GỐC}.
    Tiền xử lý giống lúc đánh giá (get_eval_tf); logits được nội suy bilinear về kích thước gốc rồi ngưỡng 0
    (= xác suất 0,5, ngưỡng mặc định của evaluate.py)."""
    import torch
    import torch.nn.functional as F
    from src.models import build_model
    from src.transforms import get_eval_tf

    ck = ROOT / "runs" / run_name / "best.pth"
    payload = torch.load(ck, map_location="cpu", weights_only=True)  # checkpoint của chính dự án
    cfg = payload["config"]
    model_cfg = dict(cfg["model"])
    if model_cfg["name"] == "segformer_b2_pre":  # checkpoint đã có đủ trọng số, không tải lại từ mạng
        model_cfg = {"name": "segformer_b2_scratch"}
    model = build_model(**model_cfg)
    model.load_state_dict(payload["model"], strict=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    tf = get_eval_tf(cfg["data"]["img_size"])
    out = {}
    with torch.inference_mode():
        for id_ in ids:
            img = np.array(Image.open(root / "images" / f"{id_}.jpg").convert("RGB"))
            x = tf(image=img)["image"].unsqueeze(0).to(device)
            logits = model(x).float()
            logits = F.interpolate(logits, size=img.shape[:2], mode="bilinear", align_corners=False)
            out[id_] = (logits[0, 0] > 0).cpu().numpy()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    print(f"Đã dự đoán {len(out)} ảnh bằng {run_name} (dùng làm prompt cho SAM)")
    return out


# ----------------------------------------------------------------------------- chạy đánh giá
def load_pair(root: Path, id_: str):
    img = np.array(Image.open(root / "images" / f"{id_}.jpg").convert("RGB"))
    mask = (np.array(Image.open(root / "masks" / f"{id_}.jpg").convert("L")) > 127).astype(np.uint8)
    return img, mask


def make_variants(prompts, seeds, pred_run=None):
    """Mỗi biến thể = (tên run, loại prompt, seed). box_noisy được lặp cho từng seed (nhiễu khác nhau);
    box_pred lặp cho từng seed của mô hình nguồn (mỗi seed 1 checkpoint)."""
    out = []
    for kind in prompts:
        if kind == "box_noisy":
            out += [(f"E6_sam_vitb_box_noisy_s{s}", kind, s) for s in seeds]
        elif kind == PRED_PROMPT:
            if not pred_run:
                raise ValueError("prompt box_pred cần --pred-run (tên run của mô hình nguồn, không có _s{seed})")
            out += [(f"E6_sam_vitb_boxpred_{pred_run}_s{s}", kind, s) for s in seeds]
        else:
            out.append((f"E6_sam_vitb_{kind}", kind, 0))
    return out


def summarize(df: pd.DataFrame, run_name: str, kind: str, seed: int, ms: float) -> dict:
    row = {"run": run_name, "prompt": kind, "seed": seed, "n": len(df),
           "dice": df["dice"].mean(), "dice_std": df["dice"].std(ddof=0), "iou": df["iou"].mean(),
           "precision": df["precision"].mean(), "recall": df["recall"].mean(), "ms_per_image": ms}
    for _, g in SIZE_BINS:
        sub = df[df["size_group"] == g]
        row[f"dice_{g}"] = sub["dice"].mean() if len(sub) else float("nan")
        row[f"n_{g}"] = len(sub)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def upsert_csv(path: Path, rows: list, key="run"):
    """Ghi các dòng vào CSV; dòng cùng `run` với lần chạy trước bị thay thế (chạy lại không bị trùng)."""
    new = pd.DataFrame(rows).astype(str).replace("nan", "")
    if path.exists():  # đọc dạng chuỗi để giữ nguyên dòng của người khác (không biến 40 thành 40.0)
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        new = pd.concat([old[~old[key].isin(new[key])], new], ignore_index=True)
    new.to_csv(path, index=False)


def run(prompts=("box",), root="data/raw/Kvasir-SEG", splits="data/splits/splits.csv", split="test",
        limit=None, seeds=(0,), model_name="facebook/sam-vit-base", out_dir="results/sam",
        results_csv="results/results.csv", predictor=None, save_vis=0, pred_run=None):
    """Chạy SAM cho mọi biến thể prompt trên tập `split`. Trả dict {tên run: (summary, df từng ảnh)}."""
    prompts = [prompts] if isinstance(prompts, str) else list(prompts)
    root, out = Path(root), Path(out_dir)
    ids = pd.read_csv(splits).query("split == @split")["id"].tolist()
    if limit:
        ids = ids[:limit]
    predictor = predictor or SamPredictor(model_name)
    variants = make_variants(prompts, seeds, pred_run)
    # mask dự đoán của mô hình nguồn (chỉ cho box_pred), tính trước rồi giải phóng mô hình đó khỏi GPU
    src_masks = {s: predict_source_masks(f"{pred_run}_s{s}", root, ids) for s in seeds} \
        if PRED_PROMPT in prompts else {}
    rngs = {s: np.random.default_rng(s) for s in seeds}  # mỗi seed 1 dòng ngẫu nhiên riêng → lặp lại được
    rows = {v[0]: [] for v in variants}
    t_dec = {v[0]: 0.0 for v in variants}
    t_emb, vis = 0.0, {}

    for i, id_ in enumerate(ids, 1):
        img, gt = load_pair(root, id_)
        gt_small, area = to_eval_size(gt), float(gt.mean())
        t = time.perf_counter()
        emb = predictor.embed(img) if hasattr(predictor, "embed") else None
        t_emb += time.perf_counter() - t
        msg = []
        for name, kind, seed in variants:
            src_mask = src_masks[seed][id_] if kind == PRED_PROMPT else None
            prs = make_prompts(src_mask if src_mask is not None else gt, kind, rngs[seed] if kind == "box_noisy" else None)
            t = time.perf_counter()
            pred = predictor.predict(img, prs, kind, emb=emb)
            t_dec[name] += time.perf_counter() - t
            pred_small = to_eval_size(pred)
            m = binary_metrics(pred_small, gt_small)
            extra = {} if src_mask is None else {f"src_{k}": v for k, v in binary_metrics(to_eval_size(src_mask), gt_small).items()}
            rows[name].append({"id": id_, "n_prompts": len(prs), "gt_area_frac": area,
                               "size_group": size_group(area), **m, **extra})
            if save_vis:
                vis.setdefault(id_, {"img": cv2.resize(img, (EVAL_SIZE, EVAL_SIZE)), "gt": gt_small,
                                     "hw": gt.shape})[name] = (pred_small, prs, kind)
            msg.append(f"{name.replace('E6_sam_vitb_', '')} {m['dice']:.3f}")
        print(f"[{i:3d}/{len(ids)}] {id_} ({size_group(area)}): Dice " + " | ".join(msg))

    out.mkdir(parents=True, exist_ok=True)
    tag = f"_limit{limit}" if limit else ""
    results, summaries = {}, []
    for name, kind, seed in variants:
        df = pd.DataFrame(rows[name])
        ms = 1000 * (t_emb + t_dec[name]) / len(ids)  # thời gian thật của 1 ảnh = encoder + decoder
        s = summarize(df, name, kind, seed, ms)
        summaries.append(s)
        results[name] = (s, df)
        df.to_csv(out / f"per_image_{name}{tag}.csv", index=False)
        print(f"\n{name} trên {len(ids)} ảnh {split}: Dice {s['dice']:.4f} ± {s['dice_std']:.4f} | IoU {s['iou']:.4f} | "
              f"P {s['precision']:.4f} | R {s['recall']:.4f} | nhỏ/vừa/lớn {s['dice_small']}/{s['dice_medium']}/"
              f"{s['dice_large']} | {s['ms_per_image']:.1f} ms/ảnh")
        print("5 ảnh SAM làm kém nhất:\n" + df.nsmallest(5, "dice")[["id", "dice", "gt_area_frac", "n_prompts"]]
              .to_string(index=False))

    upsert_csv(out / f"summary_E6{tag}.csv", summaries)
    if not limit and split == "test":  # chạy thử (--limit) thì không ghi vào bảng kết quả chung
        from src.train import RESULT_COLUMNS
        rows_main = [{"run": s["run"], "model": "sam_vit_b", "img_size": EVAL_SIZE, "seed": s["seed"],
                      "test_dice": s["dice"], "test_iou": s["iou"], "precision": s["precision"],
                      "recall": s["recall"], "params": getattr(predictor, "n_params", ""),
                      "ms_per_image": round(s["ms_per_image"], 1)} for s in summaries]
        rc = Path(results_csv)
        rc.parent.mkdir(parents=True, exist_ok=True)
        upsert_csv(rc, [{c: r.get(c, "") for c in RESULT_COLUMNS} for r in rows_main])  # chạy lại thì thay dòng cũ
    if save_vis:
        # hình của box_pred đặt tên riêng để không ghi đè hình overlay của các prompt từ GT
        fig_tag = tag + ("_boxpred" if PRED_PROMPT in prompts else "")
        save_overlays(vis, results, out / "figures", n_worst=save_vis, tag=fig_tag)
    return results


# ----------------------------------------------------------------------------- hình định tính
def overlay(img: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha=0.5) -> np.ndarray:
    """Tô màu theo §6.7: TP xanh lá, FP đỏ, FN vàng."""
    out = img.astype(np.float32).copy()
    p, g = pred.astype(bool), gt.astype(bool)
    for sel, color in ((p & g, (0, 200, 0)), (p & ~g, (230, 0, 0)), (~p & g, (255, 215, 0))):
        out[sel] = (1 - alpha) * out[sel] + alpha * np.array(color, np.float32)
    return out.astype(np.uint8)


def save_overlays(vis: dict, results: dict, out_dir: Path, n_worst=6, n_best=2, tag=""):
    """Lưới ảnh: hàng = ảnh test (n_worst ca Dice thấp nhất theo biến thể đầu tiên + n_best ca tốt nhất),
    cột = ảnh gốc kèm viền GT, rồi overlay của từng biến thể prompt (prompt vẽ màu xanh dương)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(results)
    ref = results[names[0]][1]
    chosen = ref.nsmallest(n_worst, "dice")["id"].tolist() + ref.nlargest(n_best, "dice")["id"].tolist()
    fig, axes = plt.subplots(len(chosen), len(names) + 1, figsize=(2.6 * (len(names) + 1), 2.6 * len(chosen)),
                             squeeze=False)
    for r, id_ in enumerate(chosen):
        v = vis[id_]
        sy, sx = EVAL_SIZE / v["hw"][0], EVAL_SIZE / v["hw"][1]
        base = v["img"].copy()
        cnts, _ = cv2.findContours(v["gt"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(base, cnts, -1, (255, 255, 0), 1)
        axes[r, 0].imshow(base)
        axes[r, 0].set_title(f"{id_[:10]}… GT {100 * ref.set_index('id').loc[id_, 'gt_area_frac']:.0f}%", fontsize=8)
        for c, name in enumerate(names, 1):
            pred, prs, kind = v[name]
            ax = axes[r, c]
            ax.imshow(overlay(v["img"], pred, v["gt"]))
            for p in prs:
                if kind.startswith("box"):
                    x0, y0, x1, y1 = p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy
                    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="deepskyblue", lw=1.2))
                else:
                    ax.plot(p[0] * sx, p[1] * sy, "*", color="deepskyblue", ms=10, mec="k")
            d = results[name][1].set_index("id").loc[id_, "dice"]
            ax.set_title(f"{name.replace('E6_sam_vitb_', '')}: Dice {d:.3f}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("SAM ViT-B zero-shot — TP xanh lá, FP đỏ, FN vàng, prompt xanh dương "
                 f"({n_worst} ca tệ nhất theo {names[0].replace('E6_sam_vitb_', '')} + {n_best} ca tốt nhất)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"E6_sam_overlays{tag}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Đã lưu hình {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="E6: SAM zero-shot trên Kvasir-SEG.")
    ap.add_argument("--prompt", nargs="+", default=["box"], choices=PROMPTS + (PRED_PROMPT, "all"),
                    help="một hoặc nhiều loại prompt; 'all' = cả 3 prompt từ GT")
    ap.add_argument("--pred-run", default=None,
                    help="với box_pred: tên run mô hình nguồn, checkpoint runs/{pred-run}_s{seed}/best.pth")
    ap.add_argument("--root", default="data/raw/Kvasir-SEG")
    ap.add_argument("--splits", default="data/splits/splits.csv")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N ảnh đầu (thử nhanh)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="các seed cho nhiễu hộp (box_noisy)")
    ap.add_argument("--model", default="facebook/sam-vit-base")
    ap.add_argument("--out-dir", default="results/sam")
    ap.add_argument("--save-vis", type=int, default=0, metavar="N", help="lưu lưới overlay cho N ca tệ nhất")
    args = ap.parse_args(argv)
    prompts = list(PROMPTS) + [p for p in args.prompt if p == PRED_PROMPT] if "all" in args.prompt else args.prompt
    return run(prompts, args.root, args.splits, args.split, args.limit, args.seeds, args.model,
               args.out_dir, save_vis=args.save_vis, pred_run=args.pred_run)


if __name__ == "__main__":
    main()
