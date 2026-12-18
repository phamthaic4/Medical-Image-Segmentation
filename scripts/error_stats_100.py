"""Thống kê lỗi trên TOÀN BỘ 100 ảnh test × 4 mô hình chính × 3 seed (không train, không infer lại).

Mở rộng phân tích worst-10 của B (results/long/analysis_20261123, mẫu số 25 ảnh lỗi): ở đây mẫu số là
100 ảnh test nên có thể tính TỶ LỆ lỗi theo từng đặc điểm ảnh.

Đầu vào:
  - per_image.csv chính thức của 12 run: E1/E2 (results/a_track/test), E3/E4 (results/long/test_20261123).
  - Ảnh + mask gốc Kvasir-SEG, resize 256×256 đúng giao thức (ảnh bilinear, mask nearest).

Hai loại nhãn, tính tự động, có ngưỡng ghi rõ:
  1. Loại lỗi mỗi (mô hình, seed, ảnh), loại trừ nhau, từ Dice/Precision/Recall:
       Dice >= 0,80            -> Đạt
       Dice <  0,10            -> Hỏng (bỏ sót / sai vị trí)
       còn lại: FP > 2·FN      -> Thừa vùng (FP trội)
                FN > 2·FP      -> Thiếu vùng (FN trội)
                khác           -> Lẫn lộn
     FN, FP tính theo tỷ lệ diện tích GT: FN = 1 − R, FP = R(1 − P)/P (giống quy tắc FP > 2FN của B).
  2. Đặc điểm ảnh (chỉ từ ảnh + GT, không phụ thuộc mô hình):
       kích thước (<5%, 5–20%, >20%), chạm mép ảnh, số thành phần GT (8 hướng, bỏ vùng < max(16 px, 1%)),
       và ba đại lượng liên tục chia tam phân vị (thấp/vừa/cao, ~33 ảnh mỗi nhóm):
       phản quang (tỷ lệ pixel rất sáng, ít bão hòa quanh polyp), tương phản (ΔE Lab trong–ngoài GT),
       độ sắc biên (gradient trung bình dọc biên GT).
     Đây là số đo proxy, không phải đánh giá lâm sàng; quan hệ với lỗi là tương quan, không phải nhân quả.

Chạy từ gốc repo:  venv/Scripts/python.exe scripts/error_stats_100.py
Kết quả: results/error_stats_100/
"""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib.pyplot as plt  # noqa: E402
from fig_style import COL, SEGFORMER_SCRATCH_COL, TEXT2, UNET, UNET_R34, fmt  # noqa: E402

OUT = ROOT / "results/error_stats_100"
DATA = ROOT / "data/raw/Kvasir-SEG"
IMG_SIZE = 256
SEEDS = (0, 1, 2)
GOOD, FAIL = 0.80, 0.10

SEG_PRE, SEG_SCR = "SegFormer-B2 (pretrain)", "SegFormer-B2 (từ đầu)"
MODELS = {
    UNET: "results/a_track/test/E1_unet_scratch_bcedice_s{s}/per_image.csv",
    UNET_R34: "results/a_track/test/E2_unet_r34_bcedice_s{s}/per_image.csv",
    SEG_PRE: "results/long/test_20261123/E3_s{s}_test/per_image.csv",
    SEG_SCR: "results/long/test_20261123/E4_s{s}_test/per_image.csv",
}
MODEL_COL = {UNET: COL[UNET], UNET_R34: COL[UNET_R34], SEG_PRE: COL["SegFormer-B2"], SEG_SCR: SEGFORMER_SCRATCH_COL}

LABELS = ["Đạt", "Thiếu vùng (FN trội)", "Thừa vùng (FP trội)", "Lẫn lộn", "Hỏng (bỏ sót / sai vị trí)"]
LABEL_COL = ["#d9dde2", "#2f6fdf", "#e0453a", "#9a6fd6", "#2b2f36"]  # FN xanh dương, FP đỏ như overlay


# ---------------------------------------------------------------- đặc điểm ảnh
def load_pair(ident):
    img = cv2.imread(str(DATA / "images" / f"{ident}.jpg"))[..., ::-1]
    mask = cv2.imread(str(DATA / "masks" / f"{ident}.jpg"), cv2.IMREAD_GRAYSCALE) > 127
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask.astype(np.uint8), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) > 0
    return img, mask


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def attributes(ident):
    img, gt = load_pair(ident)
    m = gt.astype(np.uint8)
    fg = int(gt.sum())
    area = fg / gt.size

    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = max(16, 0.01 * fg)
    n_comp = int(sum(stats[k, cv2.CC_STAT_AREA] >= keep for k in range(1, n)))

    border = bool(gt[0].any() or gt[-1].any() or gt[:, 0].any() or gt[:, -1].any())

    # Phản quang: pixel rất sáng và gần trắng, trong vùng polyp nới rộng 15 px.
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    region = cv2.dilate(m, disk(15)) > 0
    spec = (hsv[..., 2] >= 230) & (hsv[..., 1] <= 60)
    specular = float(spec[region].mean())

    # Tương phản: ΔE (CIE76) giữa màu trung bình trong polyp và vành mô 3–15 px bên ngoài, bỏ pixel phản quang.
    lab_img = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_img[..., 0] *= 100 / 255
    lab_img[..., 1:] -= 128
    inner = (cv2.erode(m, disk(3)) > 0) & ~spec
    ring = (cv2.dilate(m, disk(15)) > 0) & ~(cv2.dilate(m, disk(3)) > 0) & ~spec
    if inner.sum() < 10:
        inner = gt & ~spec
    contrast = float(np.linalg.norm(lab_img[inner].mean(0) - lab_img[ring].mean(0))) if ring.any() else np.nan

    # Độ sắc biên: gradient Sobel trung bình (ảnh xám làm mượt) trên các pixel biên GT không nằm ở mép ảnh.
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32), (5, 5), 1.0)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    edge = (m - cv2.erode(m, disk(1))) > 0
    edge[:2], edge[-2:], edge[:, :2], edge[:, -2:] = False, False, False, False
    sharp = float(grad[edge].mean()) if edge.any() else np.nan

    return dict(id=ident, gt_fraction=area, n_components=n_comp, touches_border=border,
                specular_fraction=specular, contrast_deltaE=contrast, boundary_gradient=sharp)


def size_group(a):
    return "Nhỏ (<5%)" if a < 0.05 else "Vừa (5–20%)" if a <= 0.20 else "Lớn (>20%)"


# ---------------------------------------------------------------- loại lỗi
def error_label(d, p, r):
    if d >= GOOD:
        return LABELS[0]
    if d < FAIL:
        return LABELS[4]
    fn = 1 - r
    fp = r * (1 - p) / p if p > 0 else np.inf
    if fp > 2 * fn:
        return LABELS[2]
    if fn > 2 * fp:
        return LABELS[1]
    return LABELS[3]


def load_runs():
    rows = []
    for model, pattern in MODELS.items():
        for s in SEEDS:
            df = pd.read_csv(ROOT / pattern.format(s=s))
            assert len(df) == 100 and df.id.is_unique, pattern
            for t in df.itertuples():
                fn = 1 - t.recall
                fp = t.recall * (1 - t.precision) / t.precision if t.precision > 0 else np.nan
                rows.append(dict(model=model, seed=s, id=t.id, dice=t.dice, precision=t.precision,
                                 recall=t.recall, fn_over_gt=fn, fp_over_gt=fp, csv_gt_fraction=t.foreground_fraction,
                                 error_type=error_label(t.dice, t.precision, t.recall)))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- bảng
def counts_table(runs):
    c = runs.groupby(["model", "seed", "error_type"]).size().unstack(fill_value=0).reindex(columns=LABELS, fill_value=0)
    out = []
    for model in MODELS:
        sub = c.loc[model]
        for lab in LABELS:
            v = sub[lab]
            out.append(dict(model=model, error_type=lab, mean_count_per_100=v.mean(), std_over_seeds=v.std(ddof=1),
                            min=int(v.min()), max=int(v.max())))
    return pd.DataFrame(out)


def attribute_table(runs, attrs):
    groups = {
        "Kích thước": attrs.size_group,
        "Chạm mép ảnh": attrs.touches_border.map({True: "Có", False: "Không"}),
        "Số thành phần GT": attrs.n_components.map(lambda k: "1" if k == 1 else "≥2"),
        "Phản quang": attrs.specular_tertile,
        "Tương phản": attrs.contrast_tertile,
        "Độ sắc biên": attrs.sharpness_tertile,
    }
    merged = runs.merge(attrs[["id"]], on="id")
    out = []
    for attr, series in groups.items():
        g = series.set_axis(attrs.id)
        merged["grp"] = merged.id.map(g)
        order = ["Nhỏ (<5%)", "Vừa (5–20%)", "Lớn (>20%)", "Thấp", "Vừa", "Cao", "Không", "Có", "1", "≥2"]
        for level in sorted(g.unique(), key=order.index):
            ids = g.index[g == level]
            for model in MODELS:
                sub = merged[(merged.model == model) & (merged.grp == level)]
                per_seed_fail = sub.groupby("seed").apply(lambda x: (x.dice < GOOD).mean() * 100, include_groups=False)
                per_seed_dice = sub.groupby("seed").dice.mean()
                out.append(dict(attribute=attr, group=level, n_images=len(ids), model=model,
                                dice_mean=per_seed_dice.mean(), dice_std_over_seeds=per_seed_dice.std(ddof=1),
                                fail_rate_pct=per_seed_fail.mean(), fail_rate_std=per_seed_fail.std(ddof=1)))
    return pd.DataFrame(out)


def correlation_table(per_image, attrs):
    out = []
    cont = {"Diện tích GT": "gt_fraction", "Phản quang": "specular_fraction",
            "Tương phản ΔE": "contrast_deltaE", "Độ sắc biên": "boundary_gradient"}
    for model in MODELS:
        for name, col in cont.items():
            x = attrs.set_index("id")[col]
            y = per_image.set_index("id")[f"{model} | dice"]
            rho, p = spearmanr(x.loc[y.index], y, nan_policy="omit")
            out.append(dict(model=model, attribute=name, spearman_rho=rho, p_value=p, n=int(y.notna().sum())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- hình
def fig_error_types(counts):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    models = list(MODELS)[::-1]
    left = np.zeros(len(models))
    for lab, col in zip(LABELS, LABEL_COL):
        v = np.array([counts[(counts.model == m) & (counts.error_type == lab)].mean_count_per_100.iloc[0] for m in models])
        ax.barh(models, v, left=left, color=col, label=lab, height=0.62)
        for i, (x, w) in enumerate(zip(left, v)):
            if w >= 4:
                ax.text(x + w / 2, i, f"{w:.0f}", va="center", ha="center", fontsize=11,
                        color="white" if lab != LABELS[0] else TEXT2)
        left += v
    ax.set_xlim(0, 100)
    ax.set_xlabel("Số ảnh / 100 ảnh test (trung bình 3 seed)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.25), frameon=False, fontsize=11)
    ax.set_title(f"Loại lỗi trên 100 ảnh test (Đạt: Dice ≥ {fmt(GOOD, 2)})", loc="left", fontsize=14)
    fig.savefig(OUT / "fig_error_types.png", bbox_inches="tight", dpi=200)
    fig.savefig(OUT / "fig_error_types.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_fail_heatmap(attr_tab):
    tab = attr_tab.copy()
    tab["row"] = tab.attribute + ": " + tab.group.astype(str) + " (n=" + tab.n_images.astype(str) + ")"
    order = list(dict.fromkeys(tab.row))
    pv = tab.pivot(index="row", columns="model", values="fail_rate_pct").loc[order, list(MODELS)]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(pv) + 1.2))
    im = ax.imshow(pv.values, cmap="Reds", vmin=0, vmax=max(60, pv.values.max()), aspect="auto")
    ax.set_xticks(range(len(MODELS)), [m.replace(" (", "\n(") for m in MODELS], fontsize=11)
    ax.set_yticks(range(len(pv)), pv.index, fontsize=10.5)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10, color="white" if v > 35 else "#191919")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Tỷ lệ ảnh lỗi (Dice < {fmt(GOOD, 2)}, %) theo đặc điểm ảnh", loc="left", fontsize=13)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.savefig(OUT / "fig_fail_rate_by_attribute.png", bbox_inches="tight", dpi=200)
    fig.savefig(OUT / "fig_fail_rate_by_attribute.pdf", bbox_inches="tight")
    plt.close(fig)


def contact_sheet(per_image, ids, name, title):
    """Ảnh RGB + viền GT (vàng), kèm Dice trung bình 3 seed từng mô hình, để rà soát bằng mắt."""
    if not ids:
        return
    cols, tile = 5, 256
    rows = int(np.ceil(len(ids) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.75))
    axes = np.atleast_2d(axes)
    pi = per_image.set_index("id")
    for ax, ident in zip(axes.flat, ids):
        img, gt = load_pair(ident)
        contours, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        img = np.ascontiguousarray(img)
        cv2.drawContours(img, contours, -1, (255, 230, 0), 2)
        ax.imshow(img)
        dice = " · ".join(f"{pi.loc[ident, f'{m} | dice']:.2f}" for m in MODELS)
        ax.set_title(f"{ident[:12]}…\n{dice}", fontsize=8.5)
        ax.axis("off")
    for ax in list(axes.flat)[len(ids):]:
        ax.axis("off")
    fig.suptitle(title + "\nDice: " + " · ".join(MODELS), fontsize=10, y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def md_table(df, floatfmt=3):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else fmt(v, floatfmt))
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.values) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    test_ids = sorted(runs.id.unique())
    assert len(test_ids) == 100

    attrs = pd.DataFrame([attributes(i) for i in test_ids])
    # Kiểm tra: diện tích GT tự tính phải khớp foreground_fraction trong CSV chính thức.
    csv_frac = runs.groupby("id").csv_gt_fraction.first()
    gap = (attrs.set_index("id").gt_fraction - csv_frac).abs().max()
    assert gap < 1e-6, f"GT resize không khớp giao thức (lệch {gap})"
    attrs["size_group"] = attrs.gt_fraction.map(size_group)
    tert = ["Thấp", "Vừa", "Cao"]
    attrs["specular_tertile"] = pd.qcut(attrs.specular_fraction.rank(method="first"), 3, labels=tert).astype(str)
    attrs["contrast_tertile"] = pd.qcut(attrs.contrast_deltaE.rank(method="first"), 3, labels=tert).astype(str)
    attrs["sharpness_tertile"] = pd.qcut(attrs.boundary_gradient.rank(method="first"), 3, labels=tert).astype(str)

    # Bảng theo ảnh: Dice trung bình 3 seed + loại lỗi theo đa số seed của mỗi mô hình.
    per_image = attrs.copy()
    for model in MODELS:
        sub = runs[runs.model == model]
        per_image[f"{model} | dice"] = per_image.id.map(sub.groupby("id").dice.mean())
        per_image[f"{model} | error_type_majority"] = per_image.id.map(
            sub.groupby("id").error_type.agg(lambda s: s.value_counts().idxmax()))
        per_image[f"{model} | n_seeds_fail"] = per_image.id.map(sub.groupby("id").dice.agg(lambda s: int((s < GOOD).sum())))
    per_image["n_models_fail_meanDice"] = sum((per_image[f"{m} | dice"] < GOOD).astype(int) for m in MODELS)
    per_image = per_image.sort_values(["n_models_fail_meanDice", f"{SEG_PRE} | dice"], ascending=[False, True])

    counts = counts_table(runs)
    attr_tab = attribute_table(runs, attrs)
    corr = correlation_table(per_image, attrs)

    runs.drop(columns="csv_gt_fraction").to_csv(OUT / "per_run_image_errors.csv", index=False, encoding="utf-8-sig")
    per_image.to_csv(OUT / "per_image_summary.csv", index=False, encoding="utf-8-sig")
    counts.to_csv(OUT / "error_type_counts.csv", index=False, encoding="utf-8-sig")
    attr_tab.to_csv(OUT / "fail_rate_by_attribute.csv", index=False, encoding="utf-8-sig")
    corr.to_csv(OUT / "spearman_attribute_vs_dice.csv", index=False, encoding="utf-8-sig")

    fig_error_types(counts)
    fig_fail_heatmap(attr_tab)
    hard_all = per_image[per_image.n_models_fail_meanDice == len(MODELS)].id.tolist()
    hard_any = per_image[per_image.n_models_fail_meanDice >= 1].id.tolist()
    contact_sheet(per_image, hard_all, "contact_hard_all_models.png",
                  f"Ảnh mà cả 4 mô hình đều lỗi (Dice TB 3 seed < {fmt(GOOD, 2)}) — viền vàng = GT")
    for k in range(0, len(hard_any), 20):
        contact_sheet(per_image, hard_any[k:k + 20], f"contact_hard_any_{k // 20 + 1}.png",
                      f"Ảnh có ít nhất 1 mô hình lỗi, trang {k // 20 + 1} (sắp theo số mô hình lỗi)")

    # Tóm tắt markdown
    wide = counts.pivot(index="model", columns="error_type", values="mean_count_per_100").loc[list(MODELS), LABELS]
    wide = wide.reset_index().rename(columns={"model": "Mô hình"})
    att = attr_tab.pivot_table(index=["attribute", "group", "n_images"], columns="model", values="fail_rate_pct",
                               sort=False)[list(MODELS)].reset_index()
    att.columns = ["Đặc điểm", "Nhóm", "Số ảnh"] + list(MODELS)
    cr = corr.pivot(index="attribute", columns="model", values="spearman_rho")[list(MODELS)].reset_index()
    summary = dict(test_images=100, models=list(MODELS), seeds=list(SEEDS), good_threshold=GOOD, fail_threshold=FAIL,
                   images_fail_all_models=len(hard_all), images_fail_any_model=len(hard_any),
                   images_fail_none=100 - len(hard_any))
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# Thống kê lỗi trên 100 ảnh test — 4 mô hình chính × 3 seed

Sinh tự động bởi `scripts/error_stats_100.py` (không train, không infer lại; đọc `per_image.csv` chính thức).
Mẫu số là **toàn bộ 100 ảnh test**, khác bản worst-10 (25 ảnh lỗi) nên các con số dưới đây là **tỷ lệ**.

Quy ước: **lỗi** = Dice < {fmt(GOOD, 2)}; **hỏng** = Dice < {fmt(FAIL, 2)}. Loại lỗi dùng FN = 1 − R và
FP = R(1 − P)/P (theo diện tích GT); FP > 2·FN → thừa vùng, FN > 2·FP → thiếu vùng, còn lại lẫn lộn.

## 1. Phân bố loại lỗi (số ảnh / 100, trung bình 3 seed)

{md_table(wide, 1)}
- Không mô hình nào lỗi: **{summary['images_fail_none']}** ảnh; ít nhất 1 mô hình lỗi: **{len(hard_any)}**;
  cả 4 mô hình đều lỗi: **{len(hard_all)}** ảnh (theo Dice trung bình 3 seed).

## 2. Tỷ lệ ảnh lỗi (%) theo đặc điểm ảnh

Trung bình 3 seed. Phản quang / tương phản / độ sắc biên chia **tam phân vị** trên 100 ảnh (thấp/vừa/cao),
nên mỗi nhóm ~33 ảnh. Nhóm nhỏ (vài ảnh) cho tỷ lệ dao động mạnh, đọc kèm cột “Số ảnh”.

{md_table(att, 1)}
## 3. Tương quan Spearman giữa đặc điểm (liên tục) và Dice trung bình 3 seed (n = 100)

{md_table(cr, 2)}
p-value đầy đủ ở `spearman_attribute_vs_dice.csv`. Tương quan không chứng minh nhân quả; các đặc điểm còn
tương quan với nhau (vd polyp nhỏ thường có vành mô quanh lớn hơn).

## 4. Tệp

| Tệp | Nội dung |
|---|---|
| `per_run_image_errors.csv` | 1 200 dòng (4 mô hình × 3 seed × 100 ảnh): Dice, P, R, FN/FP theo GT, loại lỗi |
| `per_image_summary.csv` | 100 ảnh: đặc điểm ảnh, Dice TB và loại lỗi đa số của từng mô hình, số mô hình lỗi |
| `error_type_counts.csv` | Số ảnh mỗi loại lỗi, mean ± std qua seed |
| `fail_rate_by_attribute.csv` | Dice và tỷ lệ lỗi theo nhóm đặc điểm, kèm std qua seed |
| `spearman_attribute_vs_dice.csv` | ρ và p-value |
| `fig_error_types.*`, `fig_fail_rate_by_attribute.*` | Hình cho báo cáo/slide |
| `contact_hard_all_models.png`, `contact_hard_any_*.png` | Ảnh + viền GT để rà soát bằng mắt |

## 5. Giới hạn

- Đặc điểm ảnh là **proxy tự động** (ngưỡng HSV cho phản quang, ΔE Lab, gradient Sobel), chưa có bác sĩ xác nhận.
  Các nhãn thị giác như nhầm nếp gấp/cuống vẫn cần rà soát bằng mắt (dùng contact sheet).
- Ngưỡng Dice 0,80 / 0,10 do nhóm chọn để mô tả, không tối ưu trên test.
- SegFormer-B2 pretrain và từ đầu khác ngân sách train (xem ghi chú của B), nên chênh lệch không quy hết cho pretrain.
"""
    (OUT / "README.md").write_text(md, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(wide.to_string(index=False))


if __name__ == "__main__":
    main()
