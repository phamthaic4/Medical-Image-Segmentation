"""Test cho src/sam_eval.py KHÔNG cần tải SAM: kiểm tra phần tạo prompt, metric và vòng đánh giá
(dùng một predictor giả thay cho SAM). Chạy từ gốc repo: python tests/test_sam_eval.py"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.sam_eval import binary_metrics, components, inner_point, jitter_box, make_prompts, mask_to_box, run


def _two_blobs():
    m = np.zeros((100, 200), np.uint8)
    m[10:40, 20:60] = 1      # vùng lớn: 30×40
    m[60:80, 150:170] = 1    # vùng nhỏ: 20×20
    m[95, 5] = 1             # 1 pixel nhiễu (sẽ bị bỏ)
    return m


def test_components_and_boxes():
    comps = components(_two_blobs())
    assert len(comps) == 2 and comps[0].sum() == 1200 and comps[1].sum() == 400
    assert make_prompts(_two_blobs(), "box") == [[20, 10, 59, 39], [150, 60, 169, 79]]


def test_point_is_inside_even_for_c_shape():
    m = np.zeros((100, 100), np.uint8)
    m[10:90, 10:30] = 1; m[10:30, 10:90] = 1; m[70:90, 10:90] = 1   # hình chữ C: trọng tâm nằm ngoài
    ys, xs = np.nonzero(m)
    assert m[int(ys.mean()), int(xs.mean())] == 0          # trọng tâm rơi ra ngoài polyp
    x, y = inner_point(m)
    assert m[int(y), int(x)] == 1                          # điểm của ta luôn nằm trong


def test_jitter_box_stays_close_and_inside():
    rng = np.random.default_rng(0)
    box = mask_to_box(components(_two_blobs())[0])
    for _ in range(100):
        x0, y0, x1, y1 = jitter_box(box, 100, 200, rng)
        assert 0 <= x0 < x1 <= 199 and 0 <= y0 < y1 <= 99
        assert abs(x0 - box[0]) <= 0.21 * 40 and abs(y1 - box[3]) <= 0.21 * 30


def test_binary_metrics_match_plan_unit_test():
    # §6.5: TP = 800, FP = 100, FN = 200 → IoU ≈ 0.727, Dice ≈ 0.842
    gt = np.zeros(2000, bool); gt[:1000] = True
    pred = np.zeros(2000, bool); pred[:800] = True; pred[1000:1100] = True
    m = binary_metrics(pred, gt)
    assert abs(m["iou"] - 800 / 1100) < 1e-6 and abs(m["dice"] - 1600 / 1900) < 1e-6
    assert abs(binary_metrics(gt, gt)["dice"] - 1) < 1e-9


class BoxFillPredictor:
    """'SAM giả': tô kín hộp prompt. Đủ để kiểm tra toàn bộ vòng đánh giá mà không cần tải mô hình."""
    n_params = 0

    def predict(self, image, prompts, kind):
        out = np.zeros(image.shape[:2], bool)
        for p in prompts:
            if kind.startswith("box"):
                x0, y0, x1, y1 = map(int, p)
                out[y0:y1 + 1, x0:x1 + 1] = True
        return out


def test_run_loop_end_to_end():
    from PIL import Image
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "images").mkdir(); (tmp / "masks").mkdir()
        lines = ["id,split"]
        for i in range(3):
            m = np.zeros((120, 160), np.uint8); m[20 + i:70, 30:100 + i] = 255   # mask hình chữ nhật
            Image.fromarray(np.full((120, 160, 3), 100, np.uint8)).save(tmp / "images" / f"a{i}.jpg")
            Image.fromarray(m).save(tmp / "masks" / f"a{i}.jpg", quality=100)
            lines.append(f"a{i},test")
        (tmp / "s.csv").write_text("\n".join(lines))
        summary, df = run("box", root=tmp, splits=tmp / "s.csv", out_dir=tmp / "out",
                          results_csv=tmp / "results.csv", predictor=BoxFillPredictor())
        assert len(df) == 3 and summary["test_dice"] > 0.97   # hộp tô kín ≈ mask chữ nhật
        assert (tmp / "results.csv").exists() and (tmp / "out" / "per_image_E6_sam_vitb_box.csv").exists()
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("OK ", k)
    print("Tất cả test đều qua")
