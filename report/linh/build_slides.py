"""Dựng slide thuyết trình chung của nhóm (A Thái, B Long, C Linh) — 16 slide, có ghi chú người nói.

Số liệu đọc thẳng từ results/results_final.csv, results/stats_paired.csv, results/eda_stats.csv.
Thông tin nhóm (họ tên, MSSV, lớp, giảng viên) điền trong biến TEAM ở mục "slide bìa".

Chạy từ thư mục gốc repo (cần python-pptx, Pillow, numpy):
    python report/linh/build_slides.py
Ra file: report/Slide_Nhom_PhanDoanPolyp.pptx
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "Slide_Nhom_PhanDoanPolyp.pptx"
ASSETS = ROOT / "report" / "linh" / "slides_assets"

# Phong cách học thuật đơn giản: nền trắng, chữ đen/xám, một màu nhấn xanh navy, khung chữ nhật phẳng.
INK = RGBColor(0x1A, 0x1A, 0x1A)
INK2 = RGBColor(0x40, 0x40, 0x40)
MUTED = RGBColor(0x70, 0x70, 0x70)
LINE = RGBColor(0xD9, 0xDC, 0xE1)
CARD = RGBColor(0xF4, 0xF5, 0xF7)
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
ACCENT_SOFT = RGBColor(0xE6, 0xEC, 0xF3)
AMBER = RGBColor(0xC2, 0x7A, 0x00)
GREY = RGBColor(0xA6, 0xAB, 0xB3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEAD = "Roboto"
BODY = "Roboto"


def read_results() -> dict[str, dict]:
    with (ROOT / "results" / "results_final.csv").open(encoding="utf-8") as f:
        return {r["experiment"]: r for r in csv.DictReader(f)}


R = read_results()


def v(exp: str, col: str) -> float:
    return float(R[exp][col])


def vn(x: float, d: int = 3) -> str:
    """Số kiểu Việt (dấu phẩy), làm tròn nửa lên như bảng kết quả (0,9005 → 0,901)."""
    return f"{x + 1e-9:.{d}f}".replace(".", ",").replace("-", "−")


def read_paired() -> dict[tuple[str, str], dict]:
    with (ROOT / "results" / "stats_paired.csv").open(encoding="utf-8") as f:
        return {(r["A"], r["B"]): r for r in csv.DictReader(f)}


P = read_paired()


def pv(a: str, b: str, col: str) -> float:
    return float(P[(a, b)][col])


def pwins(a: str, b: str) -> str:
    r = P[(a, b)]
    return f"{r['A_better']}/{int(r['A_better']) + int(r['B_better'])}"


def read_eda() -> dict:
    with (ROOT / "results" / "eda_stats.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    area = sorted(float(r["area_pct"]) for r in rows)
    n = len(area)
    med = lambda xs: (xs[(len(xs) - 1) // 2] + xs[len(xs) // 2]) / 2  # noqa: E731
    ws = sorted(int(r["w"]) for r in rows)
    hs = sorted(int(r["h"]) for r in rows)
    groups = {}
    for r in rows:
        g = {"nho(<5%)": "nhỏ", "vua(5-20%)": "vừa", "lon(>20%)": "lớn"}[r["size_group"]]
        groups.setdefault(r["split"], {}).setdefault(g, 0)
        groups[r["split"]][g] += 1
    return {
        "n": n, "area_min": area[0], "area_max": area[-1], "area_med": med(area), "area_mean": sum(area) / n,
        "multi": sum(int(r["n_polyp"]) > 1 for r in rows), "multi_max": max(int(r["n_polyp"]) for r in rows),
        "w_min": ws[0], "w_max": ws[-1], "h_min": hs[0], "h_max": hs[-1], "w_med": med(ws), "h_med": med(hs),
        "groups": groups,
    }


EDA = read_eda()


def vp(x: float, d: int = 2) -> str:
    return vn(x, d)


def signed(x: float, d: int = 3) -> str:
    return ("+" if x >= 0 else "−") + vn(abs(x), d)


# ── tiện ích vẽ ──────────────────────────────────────────────────────────
def text(slide, x, y, w, h, runs, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, spacing=None, name=None):
    """runs: str | list[str | (str, dict)] — mỗi phần tử list là một đoạn (paragraph)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        parts = para if isinstance(para, tuple) and isinstance(para[0], tuple) else (para,)
        for part in parts:
            t, opt = (part, {}) if isinstance(part, str) else part
            r = p.add_run()
            r.text = t
            r.font.name = opt.get("font", font)
            r.font.size = Pt(opt.get("size", size))
            r.font.bold = opt.get("bold", bold)
            r.font.italic = opt.get("italic", italic)
            r.font.color.rgb = opt.get("color", color)
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.08, line=None, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))  # khung phẳng
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line:
        shp.line.color.rgb = line
        shp.line.width = Pt(1)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def circle_num(slide, x, y, d, label, fill=ACCENT, color=WHITE, size=14):
    c = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = fill
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.name = BODY
    r.font.color.rgb = color
    return c


SLIDE_NO = [0]


def header(slide, eyebrow, title, presenter):
    """Tiêu đề + chân trang (người trình bày, số slide). Số slide đánh tự động theo thứ tự dựng."""
    SLIDE_NO[0] += 1
    text(slide, 0.6, 0.32, 9, 0.3, eyebrow, size=12, color=MUTED, name="Eyebrow")
    text(slide, 0.6, 0.6, 12.1, 0.7, title, size=28, font=HEAD, bold=True, color=ACCENT, name="Title")
    hline(slide, 0.6, 1.36, 12.13, color=ACCENT, weight=1.25)
    hline(slide, 0.6, 6.93, 12.13, color=LINE, weight=0.75)
    text(slide, 0.6, 7.02, 8, 0.25, "Phân đoạn polyp nội soi · Kvasir-SEG", size=10, color=MUTED, name="Footer")
    text(slide, 8.9, 7.02, 3.83, 0.25,
         [(("Trình bày: ", {"color": MUTED}), (presenter, {"color": INK2, "bold": True}),
           (f"   |   {SLIDE_NO[0] + 1}", {"color": MUTED}))],
         size=10, align=PP_ALIGN.RIGHT, name="SlideNo")


def hline(slide, x, y, w, color=LINE, weight=0.75):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y), Inches(x + w), Inches(y))
    ln.line.color.rgb = color
    ln.line.width = Pt(weight)
    return ln


def grid(slide, x, y, widths, rows, row_h=0.36, size=12, header_rows=1, aligns=None, bold_cells=(), name="Table"):
    """Bảng vẽ bằng textbox: hàng đầu là tiêu đề (chữ teal đậm), kẻ ngang mảnh giữa các hàng."""
    aligns = aligns or [PP_ALIGN.LEFT] + [PP_ALIGN.RIGHT] * (len(widths) - 1)
    total = sum(widths)
    for i, row in enumerate(rows):
        cx = x
        for j, cell in enumerate(row):
            is_head = i < header_rows
            bold = is_head or (i, j) in bold_cells
            color = ACCENT if is_head else INK
            text(slide, cx + 0.06, y + 0.05, widths[j] - 0.12, row_h - 0.06, cell, size=size - (1 if is_head else 0),
                 color=color, bold=bold, align=aligns[j], anchor=MSO_ANCHOR.MIDDLE, name=f"{name} r{i}c{j}")
            cx += widths[j]
        y += row_h
        hline(slide, x, y, total, color=ACCENT if i == header_rows - 1 else LINE)
    return y


def arrow_right(slide, x, y, w=0.28, h=0.26, color=ACCENT):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = color
    a.line.fill.background()
    a.shadow.inherit = False
    return a


def callout(slide, x, y, big, k, t, big_w=1.6, w=4.6, big_size=26):
    text(slide, x, y, big_w, 0.6, big, size=big_size, font=HEAD, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + big_w + 0.1, y + 0.02, w - big_w - 0.1, 0.3, k, size=14, bold=True, color=INK)
    text(slide, x + big_w + 0.1, y + 0.33, w - big_w - 0.1, 0.6, t, size=12, color=INK2)


def notes(slide, presenter, body):
    slide.notes_slide.notes_text_frame.text = f"[{presenter}] {body}"


def style_chart_text(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.font.color.rgb = INK2


def label_points(ser, values, color, pos, size=11):
    """Nhãn số kiểu Việt (0,898) cho từng điểm — định dạng số của Excel sẽ ra dấu chấm."""
    for i, val in enumerate(values):
        dl = ser.points[i].data_label
        dl.position = pos
        tf = dl.text_frame
        tf.text = vn(val)
        r = tf.paragraphs[0].runs[0]
        r.font.size = Pt(size)
        r.font.color.rgb = color
        r.font.name = BODY


def hide_value_labels(chart):
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    chart.value_axis.tick_label_position = XL_TICK_LABEL_POSITION.NONE


# ── ảnh minh họa ────────────────────────────────────────────────────────
def make_assets() -> dict[str, Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    sid = "cju772304yw5t0818vbw8kkjf"
    img = Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "images" / f"{sid}.jpg").convert("RGB")
    mask = np.array(Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "masks" / f"{sid}.jpg").convert("L")) > 127
    img.save(ASSETS / "input.jpg", quality=92)
    Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB").save(ASSETS / "mask.png")

    # ảnh bìa: phủ mask GT màu xanh lá (đậm 40%) và viền trắng lên ảnh nội soi
    rgb = np.array(img).astype(np.float32)
    green = np.array([40, 170, 90], dtype=np.float32)
    rgb[mask] = rgb[mask] * 0.6 + green * 0.4
    edge = mask & ~(np.roll(mask, 2, 0) & np.roll(mask, -2, 0) & np.roll(mask, 2, 1) & np.roll(mask, -2, 1))
    rgb[edge] = 255
    Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).save(ASSETS / "cover.jpg", quality=92)

    sam = ASSETS / "sam_row_large.png"
    if not sam.exists():
        fig = Image.open(ROOT / "results" / "sam" / "figures" / "E6_sam_overlays.png").convert("RGB")
        fig.crop((20, 905, 1700, 1175)).save(sam)

    # Slide 7: panel Validation Dice trong hình đường cong học tập của Thái (cột thứ 3)
    fa = ROOT / "results" / "figures" / "a_track"
    Image.open(fa / "e1_e2_curves.png").convert("RGB").crop((1740, 0, 2610, 756)).save(ASSETS / "e1e2_valdice.png")
    # Slide 7: ca khó nhất (hàng 1 của hình định tính) — 4 ô: ảnh · GT · E1 · E2
    qual = Image.open(fa / "e1_e2_qualitative.png").convert("RGB")
    for i, x0 in enumerate((63, 532, 1001, 1470)):
        qual.crop((x0, 98, x0 + 342, 441)).save(ASSETS / f"e1e2_hard_{i}.png")

    # Slide 5: ảnh train gốc (chỉ resize) + 2 lần augmentation "basic" thật từ src/transforms.py, viền mask màu lime.
    # (results/figures/aug_check.png dùng mức "strong" nên không dùng ở đây.)
    import random
    import sys

    import torch
    sys.path.insert(0, str(ROOT))
    from src.transforms import MEAN, STD, get_eval_tf, get_train_tf
    with (ROOT / "data" / "splits" / "splits.csv").open(encoding="utf-8") as f:
        aug_id = next(r for r in csv.DictReader(f) if r["split"] == "train")["id"]
    a_img = np.array(Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "images" / f"{aug_id}.jpg").convert("RGB"))
    a_msk = (np.array(Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "masks" / f"{aug_id}.jpg").convert("L")) > 127)
    a_msk = a_msk.astype(np.uint8)

    def _render(tf, seed, out):
        random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
        o = tf(image=a_img, mask=a_msk)
        im = (o["image"].permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)).clip(0, 1)
        mk = np.asarray(o["mask"]).squeeze() > 0.5
        rgb_ = (im * 255).astype(np.uint8)
        ed = mk & ~(np.roll(mk, 1, 0) & np.roll(mk, -1, 0) & np.roll(mk, 1, 1) & np.roll(mk, -1, 1))
        ed = ed | np.roll(ed, 1, 0) | np.roll(ed, 1, 1)
        rgb_[ed] = (0, 255, 0)
        Image.fromarray(rgb_).save(out)

    _render(get_eval_tf(256), 0, ASSETS / "aug_0.png")
    for i, seed in ((1, 3), (2, 11)):
        _render(get_train_tf("basic", 256), seed, ASSETS / f"aug_{i}.png")

    # Slide 5: vì sao mask phải resize bằng nearest — phóng to một góc biên polyp sau khi đưa về 256×256
    m = Image.fromarray((mask * 255).astype(np.uint8))
    near = np.array(m.resize((256, 256), Image.NEAREST))
    bil = np.array(m.resize((256, 256), Image.BILINEAR))
    # chọn ô 14×14 có nhiều pixel xám trung gian nhất (đoạn biên chéo) để thấy rõ khác biệt
    r = 7
    gray = ((bil > 0) & (bil < 255)).astype(np.int32)
    ii = np.pad(gray, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win = ii[2 * r:, 2 * r:] - ii[:-2 * r, 2 * r:] - ii[2 * r:, :-2 * r] + ii[:-2 * r, :-2 * r]
    cy, cx = np.unravel_index(int(win.argmax()), win.shape)
    cy, cx = int(cy) + r, int(cx) + r
    for tag, arr in (("nearest", near), ("bilinear", bil)):
        crop = arr[cy - r:cy + r, cx - r:cx + r]
        Image.fromarray(crop).resize((400, 400), Image.NEAREST).convert("RGB").save(ASSETS / f"resize_{tag}.png")
    n_bil = len(np.unique(bil))
    return {"input": ASSETS / "input.jpg", "mask": ASSETS / "mask.png", "cover": ASSETS / "cover.jpg", "sam": sam,
            "unet": ASSETS / "unet_architecture.png", "web": ASSETS / "web_benchmark.png",
            "valdice": ASSETS / "e1e2_valdice.png", "hard": [ASSETS / f"e1e2_hard_{i}.png" for i in range(4)],
            "aug": [ASSETS / f"aug_{i}.png" for i in range(3)],
            "nearest": ASSETS / "resize_nearest.png", "bilinear": ASSETS / "resize_bilinear.png", "n_bil": n_bil}


def picture_fit(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


# ── slide bìa ───────────────────────────────────────────────────────────
# Điền thông tin nhóm ở đây rồi chạy lại script (hoặc sửa thẳng trong PowerPoint).
# Ô nào còn để "[...]" sẽ hiện màu cam để dễ thấy chỗ chưa điền.
TEAM = {
    "group": "[Nhóm XX]",
    "course": "[Tên lớp / mã học phần]",
    "teacher": "[Giảng viên hướng dẫn]",
    "date": "12/2026",
    "members": [
        ("A", "[Họ và tên — Thái]", "[MSSV]", "Dữ liệu · U-Net, U-Net-R34 · Backend FastAPI"),
        ("B", "[Họ và tên — Long]", "[MSSV]", "Metric · SegFormer-B2 · Phân tích lỗi, Grad-CAM"),
        ("C", "[Họ và tên — Linh]", "[MSSV]", "Huấn luyện · Hàm loss · SAM · Web demo"),
    ],
}


def _fill(value: str) -> tuple[str, dict]:
    """Chữ placeholder "[...]" tô cam để không quên điền."""
    return (value, {"color": AMBER} if value.startswith("[") else {})


def slide_cover(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])

    text(s, 0.75, 0.75, 7.0, 0.3, "Bài tập lớn Học sâu · Đề tài 2 — Phân đoạn ảnh y tế", size=14, color=MUTED,
         name="Eyebrow")
    text(s, 0.75, 1.15, 6.9, 1.7, ["Phân đoạn polyp", "trên ảnh nội soi"], size=40, font=HEAD, bold=True, color=ACCENT,
         name="Title")
    hline(s, 0.75, 2.85, 6.7, color=ACCENT, weight=1.5)
    text(s, 0.75, 3.0, 6.7, 0.8,
         "CNN, Transformer và SAM zero-shot trên Kvasir-SEG: pretraining, hàm loss, augmentation",
         size=18, color=INK2, name="Subtitle")

    # thành viên
    y = 4.05
    for letter, name, mssv, role in TEAM["members"]:
        circle_num(s, 0.75, y + 0.04, 0.46, letter, size=15)
        text(s, 1.4, y, 6.3, 0.34, [(_fill(name), ("   ·   MSSV ", {"color": MUTED, "bold": False, "size": 14}),
                                     (_fill(mssv)[0], {**_fill(mssv)[1], "bold": False, "size": 14}))],
             size=18, bold=True, color=INK, name=f"Member {letter}")
        text(s, 1.4, y + 0.37, 6.3, 0.3, role, size=13, color=INK2, name=f"Role {letter}")
        y += 0.82

    text(s, 0.75, 6.75, 7.0, 0.3,
         [(_fill(TEAM["group"]), ("  ·  ", {"color": MUTED}), _fill(TEAM["course"]), ("  ·  ", {"color": MUTED}),
           _fill(TEAM["teacher"]), ("  ·  " + TEAM["date"], {"color": MUTED}))],
         size=12, color=INK2, name="Course line")

    # ảnh bên phải: ảnh nội soi có phủ mask polyp
    pw = 4.95
    ph = pw * 546 / 622
    px, py = 7.85, (7.5 - ph) / 2 - 0.2
    picture_fit(s, assets["cover"], px, py, w=pw, name="Cover image")
    text(s, px, py + ph + 0.12, pw, 0.3, "Ảnh test Kvasir-SEG, vùng polyp (ground truth) tô xanh lá.", size=11,
         color=MUTED, name="Cover caption")

    s.notes_slide.notes_text_frame.text = (
        "Chào thầy cô và các bạn. Nhóm em trình bày đề tài phân đoạn polyp trên ảnh nội soi đại tràng, dùng bộ dữ liệu Kvasir-SEG. "
        "Nhóm so sánh mạng CNN và Transformer, có và không có pretraining, thử các hàm loss, mức augmentation, "
        "và đánh giá SAM zero-shot. Nhóm có ba thành viên; mỗi người sẽ trình bày phần mình phụ trách."
    )


# ── slide: bài toán (Linh) ─────────────────────────────────────────────────────────────
def slide_problem(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Bài toán & động lực", "Bỏ sót polyp là bỏ lỡ cơ hội ngăn ung thư", "Linh")

    rows = [
        ("Vì sao quan trọng", "Phần lớn ung thư đại trực tràng phát triển từ polyp lành tính qua nhiều năm. Nội soi phát hiện và cắt bỏ sớm là cách phòng bệnh hiệu quả."),
        ("Khó ở đâu", "Polyp nhỏ, phẳng, viền mờ hoặc nằm cạnh vùng phản quang rất dễ bị bỏ sót, kể cả với bác sĩ có kinh nghiệm."),
        ("Mục tiêu", "Khoanh vùng polyp tự động đến từng pixel, làm “cặp mắt thứ hai” khi nội soi."),
    ]
    y = 1.9
    for i, (k, t) in enumerate(rows):
        circle_num(s, 0.6, y + 0.02, 0.42, str(i + 1))
        text(s, 1.2, y, 4.9, 0.32, k, size=18, bold=True, color=INK)
        text(s, 1.2, y + 0.38, 4.9, 0.9, t, size=15, color=INK2)
        y += 1.38

    # bên phải: ảnh → mask
    px, py, pw = 6.75, 1.9, 2.75
    ph = pw * 546 / 622
    picture_fit(s, assets["input"], px, py, w=pw, name="Input image")
    picture_fit(s, assets["mask"], px + pw + 0.5, py, w=pw, name="Mask image")
    arrow = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(px + pw + 0.1), Inches(py + ph / 2 - 0.15), Inches(0.3), Inches(0.3))
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = ACCENT
    arrow.line.fill.background()
    text(s, px, py + ph + 0.12, pw, 0.3, "Đầu vào: ảnh nội soi RGB", size=13, color=MUTED)
    text(s, px + pw + 0.5, py + ph + 0.12, pw, 0.3, "Đầu ra: mask nhị phân H×W", size=13, color=MUTED)

    # dải pipeline
    box(s, px, 4.85, 2 * pw + 0.5, 0.62, fill=CARD, radius=0.2)
    text(s, px + 0.25, 4.85, 2 * pw, 0.62,
         [(("logits → sigmoid → ", {}), ("ngưỡng τ = 0,5", {"bold": True, "color": ACCENT}), (" → mask nhị phân → Dice, IoU", {}))],
         size=14, color=INK2, anchor=MSO_ANCHOR.MIDDLE)

    # stat
    text(s, px, 5.75, 1.6, 0.8, "85%", size=40, font=HEAD, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
    text(s, px + 1.65, 5.78, 4.3, 0.8,
         "pixel trên ảnh test là nền (polyp trung bình chiếm 15% ảnh) — đoán toàn nền đã đạt accuracy 85% nhưng Dice = 0, nên nhóm đo bằng Dice và IoU.",
         size=13, color=INK2, anchor=MSO_ANCHOR.MIDDLE)

    s.notes_slide.notes_text_frame.text = (
        "Ung thư đại trực tràng phần lớn bắt đầu từ polyp lành tính, nên phát hiện và cắt polyp khi nội soi là cách phòng bệnh. "
        "Cái khó là polyp nhỏ, phẳng, viền mờ hay cạnh vùng phản quang dễ bị bỏ sót. "
        "Bài toán của nhóm: đầu vào là ảnh nội soi RGB, đầu ra là mask nhị phân cùng kích thước, mỗi pixel là polyp hoặc nền. "
        "Mô hình xuất logits, qua sigmoid và ngưỡng 0,5 thành mask. Vì nền chiếm khoảng 85% pixel, "
        "một mô hình đoán toàn nền vẫn đạt accuracy 85% nhưng Dice bằng 0, nên nhóm dùng Dice và IoU tính theo từng ảnh."
    )


# ── slide: loss & aug (Linh) ─────────────────────────────────────────────────────────────
def slide_loss(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Ablation hàm loss (E5) & augmentation (E7)", "Hàm loss đổi kiểu lỗi, không đổi Dice", "Linh")

    from pptx.chart.data import XyChartData

    losses = [  # (nhãn, thí nghiệm, màu, kiểu điểm, vị trí nhãn)
        ("BCE+Dice (E2)", "E2", INK2, XL_MARKER_STYLE.CIRCLE, XL_LABEL_POSITION.RIGHT),
        ("Dice", "E5_dice", GREY, XL_MARKER_STYLE.CIRCLE, XL_LABEL_POSITION.RIGHT),
        ("Focal", "E5_focal", ACCENT, XL_MARKER_STYLE.SQUARE, XL_LABEL_POSITION.LEFT),
        ("Tversky", "E5_tversky", ACCENT, XL_MARKER_STYLE.DIAMOND, XL_LABEL_POSITION.LEFT),
    ]

    # trái-trên: Precision–Recall (đơn vị %, để trục không hiện dấu chấm thập phân)
    text(s, 0.6, 1.55, 6.6, 0.28, "Precision – Recall trên tập test (U-Net-R34, trung bình 3 seed)", size=12, bold=True,
         color=INK)
    cd = XyChartData()
    for lab, e, *_ in losses:
        cd.add_series(lab).add_data_point(100 * v(e, "precision_mean"), 100 * v(e, "recall_mean"))
    gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.5), Inches(1.82), Inches(6.7), Inches(2.75), cd)
    gf.name = "Precision-Recall scatter"
    ch = gf.chart
    style_chart_text(ch, 11)
    ch.has_legend = False
    for ax, title in ((ch.category_axis, "Precision (%) — ít tô thừa →"), (ch.value_axis, "Recall (%) — ít bỏ sót →")):
        ax.minimum_scale, ax.maximum_scale, ax.major_unit = 87.0, 95.0, 2.0
        ax.has_major_gridlines = True
        ax.major_gridlines.format.line.color.rgb = LINE
        ax.format.line.color.rgb = LINE
        ax.tick_labels.font.size = Pt(10)
        ax.tick_labels.font.color.rgb = MUTED
        ax.tick_labels.number_format = '0'
        ax.tick_labels.number_format_is_linked = False
        ax.has_title = True
        ax.axis_title.text_frame.text = title
        r = ax.axis_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(10), False, INK2, BODY
    for ser, (lab, e, color, marker, pos) in zip(ch.plots[0].series, losses):
        ser.marker.style = marker
        ser.marker.size = 12
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = WHITE
        ser.format.line.fill.background()
        dl = ser.points[0].data_label
        dl.position = pos
        dl.text_frame.text = lab
        rr = dl.text_frame.paragraphs[0].runs[0]
        rr.font.size, rr.font.color.rgb, rr.font.name, rr.font.bold = Pt(11), color if color != GREY else INK2, BODY, True

    # trái-dưới: bảng đối chiếu 4 loss
    rows = [["Hàm loss", "Dice", "IoU", "Precision", "Recall", "Dice nhỏ"]]
    for lab, e, *_ in losses:
        rows.append([lab, vn(v(e, "test_dice_mean")), vn(v(e, "test_iou_mean")), vn(v(e, "precision_mean")),
                     vn(v(e, "recall_mean")), vn(v(e, "dice_small_mean"))])
    best = set()
    for j, col in enumerate(("test_dice_mean", "test_iou_mean", "precision_mean", "recall_mean", "dice_small_mean"), start=1):
        best.add((1 + max(range(4), key=lambda i: v(losses[i][1], col)), j))
    grid(s, 0.6, 4.62, [1.9, 0.9, 0.9, 0.95, 0.9, 0.95], rows, row_h=0.31, size=12, bold_cells=best, name="Loss table")
    text(s, 0.6, 6.25, 6.5, 0.6,
         f"In đậm: tốt nhất mỗi cột. Dice 4 loss chỉ chênh {vn(v('E5_tversky','test_dice_mean') - v('E5_dice','test_dice_mean'))}, "
         "nhỏ hơn dao động giữa seed (Wilcoxon + Holm: không khác biệt có ý nghĩa). Dice nhỏ: 18 ảnh.",
         size=10.5, color=MUTED)

    # callouts
    cx = 8.15
    calls = [
        (vn(v("E5_tversky", "recall_mean")), "Recall cao nhất — Tversky", "β = 0,7 phạt bỏ sót (FN) nặng hơn vẽ thừa (FP)."),
        (vn(v("E5_focal", "precision_mean")), "Precision cao nhất — Focal", "Mask gọn nhưng hụt viền: Recall thấp nhất."),
        (vn(v("E5_tversky", "dice_small_mean")), "Dice polyp nhỏ — Tversky", f"so với {vn(v('E2','dice_small_mean'))} của BCE+Dice (18 ảnh, xu hướng)."),
    ]
    y = 1.6
    for big, k, t in calls:
        text(s, cx, y, 1.55, 0.6, big, size=28, font=HEAD, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
        text(s, cx + 1.65, y + 0.02, 2.95, 0.3, k, size=14, bold=True, color=INK)
        text(s, cx + 1.65, y + 0.34, 2.95, 0.55, t, size=12, color=INK2)
        y += 1.05

    # E7
    box(s, cx, 4.95, 4.6, 1.6, fill=CARD, line=LINE, name="E7 card")
    text(s, cx + 0.25, 5.07, 4.1, 0.3, "Augmentation (E7, 1 seed) — Dice test", size=14, bold=True, color=INK)
    aug = [("none", "E7_none"), ("basic", "E7_basic"), ("strong", "E7_strong")]
    for i, (lab, e) in enumerate(aug):
        x = cx + 0.25 + i * 1.4
        text(s, x, 5.5, 1.3, 0.45, vn(v(e, "test_dice_mean")), size=22, font=HEAD, bold=True, color=INK)
        text(s, x, 5.95, 1.3, 0.25, lab, size=12, color=MUTED)
    text(s, cx + 0.25, 6.22, 4.1, 0.3, "Chênh < 0,01 — không kết luận được aug mạnh giúp hay hại.", size=11, color=INK2)

    s.notes_slide.notes_text_frame.text = (
        "Giữ nguyên U-Net-R34 và chỉ đổi hàm loss; bảng bên trái đặt BCE+Dice của E2 làm mốc cạnh Dice, Focal và Tversky. "
        "Dice tổng gần như không đổi, từ 0,887 đến 0,901, chênh nhỏ hơn dao động giữa các seed. "
        "Khác biệt thật nằm ở kiểu lỗi, nhìn rõ trên biểu đồ Precision–Recall: Focal nằm bên phải-dưới, Tversky nằm trên cùng-trái. "
        "Tversky với beta 0,7 phạt bỏ sót nặng hơn nên Recall cao nhất 0,942 và nhỉnh nhất trên polyp nhỏ, 0,878 so với 0,858 của BCE+Dice; "
        "Focal cho Precision cao nhất 0,939 nhưng hụt viền nên Recall thấp nhất. Trên lâm sàng, bỏ sót polyp nguy hiểm hơn vẽ thừa nên Tversky là lựa chọn hợp lý. "
        "Với augmentation, ba mức chênh dưới 0,01 và mới có 1 seed, nên nhóm không kết luận."
    )


# ── slide: SAM (Linh) ─────────────────────────────────────────────────────────────
def slide_sam(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "SAM zero-shot (E6)", "SAM giỏi khi được chỉ đúng chỗ", "Linh")

    rows = [
        ("Hộp GT", v("E6_box", "test_dice_mean")),
        ("Hộp nhiễu ±10%", v("E6_box_noisy", "test_dice_mean")),
        ("Một điểm", v("E6_point", "test_dice_mean")),
        ("U-Net-R34, không prompt", v("E2", "test_dice_mean")),
    ]
    cd = CategoryChartData()
    cd.categories = [r[0] for r in rows][::-1]
    cd.add_series("Dice test", [r[1] for r in rows][::-1])
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.7), Inches(7.0), Inches(2.85), cd)
    gf.name = "SAM Dice chart"
    ch = gf.chart
    style_chart_text(ch, 12)
    ch.has_legend = False
    plot = ch.plots[0]
    plot.gap_width = 55
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.0, 1.0, 0.2
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = '0.0'
    va.tick_labels.number_format_is_linked = False
    ch.category_axis.format.line.color.rgb = LINE
    ch.category_axis.tick_labels.font.size = Pt(12)
    ser = plot.series[0]
    hide_value_labels(ch)
    label_points(ser, [r[1] for r in rows][::-1], INK, XL_LABEL_POSITION.OUTSIDE_END, size=12)
    for idx in range(4):
        pt = ser.points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = GREY if idx == 0 else ACCENT
        pt.format.line.fill.background()

    cx = 8.0
    calls = [
        (f"−{vn(round(v('E6_box','test_dice_mean') + 1e-9, 3) - round(v('E6_box_noisy','test_dice_mean') + 1e-9, 3))}", "khi hộp chỉ lệch ±10%",
         f"Polyp lớn bị nặng nhất: {vn(v('E6_box','dice_large_mean'))} → {vn(v('E6_box_noisy','dice_large_mean'))}."),
        (vn(v("E6_point", "test_dice_mean")), "với một điểm", "Một điểm quá mơ hồ: SAM tô một phần polyp hoặc tràn ra mô lành."),
    ]
    y = 1.8
    for big, k, t in calls:
        text(s, cx, y, 1.7, 0.6, big, size=28, font=HEAD, bold=True, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)
        text(s, cx + 1.8, y + 0.02, 2.95, 0.3, k, size=14, bold=True, color=INK)
        text(s, cx + 1.8, y + 0.34, 2.95, 0.6, t, size=12, color=INK2)
        y += 1.1
    box(s, cx, 4.0, 4.75, 0.62, fill=ACCENT_SOFT, radius=0.15, name="Caveat")
    text(s, cx + 0.2, 4.0, 4.4, 0.62, "Prompt lấy từ ground truth ⇒ cận trên lạc quan, không so ngang hàng với mô hình tự tìm polyp.",
         size=12, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)

    strip_w = 10.6
    picture_fit(s, assets["sam"], 0.6, 4.85, w=strip_w, name="SAM case strip")
    text(s, 0.6, 4.85 + strip_w * 270 / 1680 + 0.08, 12.1, 0.3,
         "Polyp lớn (38% ảnh): GT · hộp GT · 3 hộp nhiễu · 1 điểm. Xanh lá = đúng, đỏ = vẽ thừa, vàng = bỏ sót, khung xanh dương = prompt.",
         size=11, color=MUTED)

    s.notes_slide.notes_text_frame.text = (
        "SAM ViT-B không được huấn luyện thêm, chỉ nhận prompt sinh từ mask thật. Với hộp bao chuẩn, Dice 0,916 — còn cao hơn U-Net-R34. "
        "Nhưng chỉ cần hộp lệch ±10% Dice giảm còn 0,873, nặng nhất ở polyp lớn; với một điểm chỉ còn 0,576. "
        "Ví dụ bên dưới: cùng một polyp lớn, một lần hộp lệch làm Dice rơi về gần 0. "
        "Vì prompt lấy từ nhãn thật, đây là cận trên lạc quan; trong thực tế bác sĩ phải tự vẽ hộp, nên SAM chưa thay được mô hình có giám sát."
    )


# ── slide: câu hỏi nghiên cứu (Linh) ───────────────────────────────────
def slide_questions(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Câu hỏi nghiên cứu", "Bốn câu hỏi, một giao thức so sánh công bằng", "Linh")

    qs = [
        ("Kiến trúc hay pretraining?", "CNN (U-Net) vs Transformer (SegFormer-B2); train từ đầu vs khởi tạo ImageNet.", "E1–E4 · Bảng 2×2"),
        ("Hàm loss đổi được gì?", "BCE+Dice, Dice, Focal, Tversky trên cùng U-Net-R34; chú ý polyp nhỏ.", "E5 · 3 loss × 3 seed"),
        ("Augmentation có giúp?", "Ba mức none / basic / strong khi chỉ có 800 ảnh huấn luyện.", "E7 · ablation"),
        ("SAM zero-shot tới đâu?", "Không huấn luyện thêm; prompt hộp GT, hộp lệch ±10%, một điểm.", "E6 · zero-shot"),
    ]
    cw, ch, gap = 2.845, 2.6, 0.25
    for i, (q, d, tag) in enumerate(qs):
        x = 0.6 + i * (cw + gap)
        box(s, x, 1.7, cw, ch, fill=CARD, radius=0.06, name=f"Q{i+1} card")
        circle_num(s, x + 0.25, 1.9, 0.46, f"Q{i+1}", size=12)
        text(s, x + 0.25, 2.45, cw - 0.45, 0.62, q, size=16, bold=True, color=INK, anchor=MSO_ANCHOR.BOTTOM)
        text(s, x + 0.25, 3.15, cw - 0.45, 0.8, d, size=12, color=INK2)
        text(s, x + 0.25, 1.7 + ch - 0.36, cw - 0.45, 0.25, tag, size=11, color=ACCENT, bold=True)

    text(s, 0.6, 4.55, 6, 0.32, "Thứ tự trình bày", size=15, bold=True, color=INK)
    steps = [("Linh", "Bài toán, câu hỏi"), ("Thái", "Dữ liệu, CNN"), ("Long", "SegFormer, 2×2, lỗi"),
             ("Linh", "Loss, aug, SAM"), ("Long", "Demo web"), ("Cả nhóm", "Kết luận")]
    bw, ag = 1.75, 0.33
    for i, (who, what) in enumerate(steps):
        x = 0.6 + i * (bw + ag)
        box(s, x, 4.95, bw, 0.95, fill=ACCENT_SOFT if who != "Cả nhóm" else CARD, radius=0.12, name=f"Step {i+1}")
        text(s, x, 5.04, bw, 0.35, who, size=15, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        text(s, x, 5.42, bw, 0.4, what, size=12, color=INK2, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            arrow_right(s, x + bw + 0.03, 5.29, w=0.27, h=0.26)
    text(s, 0.6, 6.2, 12.1, 0.5,
         "Mọi so sánh dùng chung: split cố định 800/100/100 · ảnh 256×256 · cùng vòng lặp huấn luyện · LR chọn trên validation · "
         "3 seed · tập test chỉ chạy một lần.", size=13, color=MUTED)

    notes(s, "Linh", (
        "Nhóm đặt bốn câu hỏi. Q1: với bài toán này, kiến trúc hay pretraining quan trọng hơn — nhóm dựng bảng 2×2 gồm CNN và Transformer, "
        "train từ đầu và khởi tạo ImageNet. Q2: hàm loss thay đổi được gì, nhất là với polyp nhỏ. Q3: augmentation mạnh hơn có giúp khi chỉ có 800 ảnh. "
        "Q4: SAM không huấn luyện thêm thì làm được tới đâu. Để so sánh công bằng, mọi cấu hình dùng chung split, cùng 256×256, cùng vòng lặp "
        "huấn luyện, chọn learning rate trên validation, chạy 3 seed và chỉ chạy test một lần. Tiếp theo Thái trình bày dữ liệu và nhánh CNN, "
        "Long trình bày SegFormer và bảng 2×2, mình quay lại với loss, augmentation và SAM, Long demo web, cuối cùng cả nhóm kết luận."
    ))


# ── slide: dữ liệu (Thái) ──────────────────────────────────────────────
def slide_data(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Dữ liệu Kvasir-SEG", "1.000 ảnh nội soi, kích thước polyp rất khác nhau", "Thái")

    iw = 6.0
    ih = iw * 1170 / 1820
    picture_fit(s, ROOT / "results" / "figures" / "eda_samples.png", 0.6, 1.7, w=iw, name="EDA samples")
    text(s, 0.6, 1.7 + ih + 0.08, iw, 0.5,
         "Ảnh và mask mẫu theo ba nhóm diện tích polyp: nhỏ < 5%, vừa 5–20%, lớn > 20% diện tích ảnh.", size=11, color=MUTED)

    x, w = 7.05, 5.68
    th = lambda n: f"{n:,}".replace(",", ".")  # noqa: E731
    calls = [
        (th(EDA["n"]), "cặp ảnh – mask", "Ảnh nội soi đại tràng và mask polyp nhị phân; không có ảnh rỗng.", 1.6),
        (f"{vp(EDA['area_min'])}–{vp(EDA['area_max'])}%", "diện tích polyp trên ảnh",
         f"Trung vị {vp(EDA['area_med'])}%, trung bình {vp(EDA['area_mean'])}% — nền chiếm phần lớn pixel.", 2.55),
        (f"{round(100 * EDA['multi'] / EDA['n'])}%", f"ảnh có 2–{EDA['multi_max']} vùng polyp",
         f"{EDA['multi']} ảnh có nhiều vùng rời nhau; còn lại một vùng.", 1.6),
        (f"{th(EDA['w_min'])}–{th(EDA['w_max'])} px", "chiều rộng ảnh gốc",
         f"Trung vị {int(EDA['w_med'])}×{int(EDA['h_med'])} px; mọi ảnh đưa về 256×256.", 2.55),
    ]
    y = 1.7
    for big, k, t, bw in calls:
        callout(s, x, y, big, k, t, big_w=2.45, w=w, big_size=22)
        y += 0.86

    G = EDA["groups"]
    rows = [["Tập", "Nhỏ", "Vừa", "Lớn", "Tổng"]]
    for sp, lab in (("train", "train"), ("val", "val"), ("test", "test")):
        g = G[sp]
        rows.append([lab, str(g.get("nhỏ", 0)), str(g.get("vừa", 0)), str(g.get("lớn", 0)), str(sum(g.values()))])
    grid(s, x, 5.2, [1.48, 1.05, 1.05, 1.05, 1.05], rows, row_h=0.32, size=12, name="Split table")

    notes(s, "Thái", (
        f"Bộ Kvasir-SEG có {th(EDA['n'])} ảnh nội soi đại tràng kèm mask polyp nhị phân, không có ảnh nào thiếu polyp. "
        f"Kích thước polyp rất chênh lệch: từ {vp(EDA['area_min'])}% đến {vp(EDA['area_max'])}% diện tích ảnh, trung vị khoảng {vp(EDA['area_med'], 1)}%. "
        f"Khoảng {round(100 * EDA['multi'] / EDA['n'])}% ảnh có nhiều vùng polyp rời nhau. Ảnh gốc có độ phân giải khác nhau, trung vị khoảng "
        f"{int(EDA['w_med'])}×{int(EDA['h_med'])}, nên tất cả được đưa về 256×256. Nhóm chia cố định 800/100/100 theo ảnh với seed 42 và dùng chung cho mọi thí nghiệm. "
        "Nhóm chia polyp thành ba nhóm theo diện tích — nhỏ dưới 5%, vừa 5 đến 20%, lớn trên 20% — để phân tích lỗi theo kích thước; "
        "tập test có 18 ảnh nhỏ, 57 vừa, 25 lớn."
    ))


# ── slide: tiền xử lý và giao thức (Thái) ──────────────────────────────
def slide_protocol(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Tiền xử lý & giao thức huấn luyện", "Cùng một quy trình cho mọi mô hình", "Thái")

    text(s, 0.6, 1.6, 6.1, 0.35, "Tiền xử lý (src/dataset.py, src/transforms.py)", size=15, bold=True, color=INK)
    steps = [
        ("Nhị phân hóa mask", "Mask lưu dạng JPEG bị nén nên biên không thuần 0/255 → ngưỡng > 127."),
        ("Resize 256 × 256", "Ảnh dùng bilinear; mask dùng nearest để không sinh giá trị trung gian ở biên."),
        ("Chuẩn hóa ImageNet", "mean (0,485; 0,456; 0,406), std (0,229; 0,224; 0,225)."),
        ("Augmentation basic — chỉ tập train", "Lật ngang/dọc, xoay ±30°, co giãn 0,9–1,1, dịch ±6%, sáng/tương phản ±0,2."),
    ]
    y = 2.02
    for i, (k, t) in enumerate(steps):
        circle_num(s, 0.6, y + 0.02, 0.36, str(i + 1), size=12)
        text(s, 1.1, y, 5.6, 0.28, k, size=14, bold=True, color=INK)
        text(s, 1.1, y + 0.3, 5.6, 0.42, t, size=12, color=INK2)
        y += 0.73

    # hình minh họa bước 2 và bước 4
    sz, fy = 1.1, 5.12
    text(s, 0.6, fy - 0.3, 2.4, 0.25, "② Mask sau resize (phóng to biên)", size=11, bold=True, color=INK)
    text(s, 3.2, fy - 0.3, 3.6, 0.25, "④ Ảnh gốc và 2 lần augmentation basic", size=11, bold=True, color=INK)
    figs = [
        (assets["nearest"], 0.6, "nearest ✓"),
        (assets["bilinear"], 1.8, "bilinear ✗"),
        (assets["aug"][0], 3.2, "gốc (chỉ resize)"),
        (assets["aug"][1], 4.4, "aug 1"),
        (assets["aug"][2], 5.6, "aug 2"),
    ]
    for path, fx, cap in figs:
        box(s, fx - 0.01, fy - 0.01, sz + 0.02, sz + 0.02, fill=WHITE, line=LINE)
        picture_fit(s, path, fx, fy, w=sz, h=sz)
        text(s, fx - 0.1, fy + sz + 0.04, sz + 0.2, 0.22, cap, size=10, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, 0.6, fy + sz + 0.28, 2.4, 0.4, f"nearest chỉ có 0/255; bilinear sinh {assets['n_bil'] - 2} mức xám ở biên.",
         size=10, color=MUTED)
    text(s, 3.2, fy + sz + 0.28, 3.6, 0.22, "Viền xanh lá = mask, biến đổi đồng bộ với ảnh.", size=10, color=MUTED)

    x = 7.0
    text(s, x, 1.6, 5.7, 0.35, "Huấn luyện (src/train.py)", size=15, bold=True, color=INK)
    rows = [
        ["Thành phần", "Thiết lập"],
        ["Optimizer", "AdamW, weight decay 1e-4"],
        ["Lịch LR", "warmup 3 epoch → cosine"],
        ["Loss mặc định", "0,5·BCE + 0,5·Dice"],
        ["Tốc độ", "AMP (FP16) + GradScaler"],
        ["Dừng sớm", "theo val Dice, patience 15, tối đa 100 epoch"],
        ["Chọn LR", "dò trên val, 40 epoch, seed 0"],
        ["Đánh giá", "3 seed; test 1 lần trên best.pth"],
    ]
    grid(s, x, 2.02, [1.75, 3.98], rows, row_h=0.36, size=13, aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT], name="Train table")

    lrs = "   ".join(f"{e} {float(R[e]['lr']):.0e}".replace("e-0", "e-") for e in ("E1", "E2", "E3", "E4"))
    text(s, x, 5.1, 5.7, 0.3, [(("LR đã chọn:  ", {"bold": True, "color": INK}), (lrs, {"color": ACCENT, "bold": True}))], size=13)
    text(s, x, 5.45, 5.7, 0.6,
         "Batch 16 cho E1, E2, E5, E7; batch 4 cho E3, E4. E3 dùng ngân sách 40 epoch đã chốt trên validation.",
         size=12, color=INK2)
    text(s, x, 6.15, 5.7, 0.6,
         "Phần cứng: Kaggle T4/P100 (E1, E2) · GPU local (E3) · Colab T4 (E4) · RTX 4060 Laptop (E5–E7).",
         size=11, color=MUTED)

    notes(s, "Thái", (
        "Mask gốc lưu dạng JPEG nên bị nén mất mát, biên không thuần 0 và 255, vì vậy nhóm nhị phân hóa ở ngưỡng 127. "
        "Ảnh resize bằng bilinear, còn mask bắt buộc dùng nearest: hình dưới phóng to một đoạn biên polyp sau khi đưa về 256×256 — "
        f"resize mask bằng nearest chỉ còn hai giá trị 0 và 255, còn nếu dùng bilinear sẽ sinh ra {assets['n_bil'] - 2} mức xám trung gian ở biên, "
        "tức là nhãn không còn nhị phân. "
        "Ảnh được chuẩn hóa theo thống kê ImageNet vì encoder pretrain học trên phân bố đó. Augmentation basic chỉ áp dụng cho tập train: "
        "ba ảnh nhỏ là ảnh gốc và hai lần biến đổi ngẫu nhiên, viền mask đi theo đúng phép lật, xoay của ảnh. "
        "Mọi mô hình train bằng cùng một train.py: AdamW, warmup 3 epoch rồi cosine, mixed precision, loss mặc định BCE cộng Dice, "
        "dừng sớm khi val Dice không tăng sau 15 epoch. Learning rate được dò trên validation, sau đó chạy 3 seed và chỉ chạy test một lần trên checkpoint tốt nhất. "
        "Lưu ý E3, E4 dùng batch 4 và E3 dùng ngân sách 40 epoch — nhóm ghi rõ điều này trong phần hạn chế."
    ))


# ── slide: kiến trúc CNN (Thái) ────────────────────────────────────────
def slide_cnn_arch(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Kiến trúc CNN (M1, M2)", "U-Net tự cài và U-Net với encoder ResNet-34", "Thái")

    iw = 7.7
    ih = iw * 1240 / 2720
    picture_fit(s, assets["unet"], 0.5, 1.7, w=iw, name="U-Net diagram")

    p1, p2 = float(R["E1"]["params"]) / 1e6, float(R["E2"]["params"]) / 1e6
    x, w = 8.5, 4.23
    cards = [
        ("M1 · U-Net tự cài", [
            "Encoder 4 tầng 64→512 kênh, MaxPool 2×2",
            "Bottleneck 1.024 kênh ở 16×16 + Dropout 0,3",
            "Decoder: ConvTranspose 2×2 + skip (torch.cat)",
            f"Khởi tạo ngẫu nhiên · {vn(p1, 2)}M tham số",
        ], 1.7),
        ("M2 · U-Net-R34", [
            "Encoder ResNet-34 pretrain ImageNet (smp)",
            "Bottleneck 512 kênh ở 8×8",
            "Decoder kiểu U-Net, khởi tạo mới",
            f"{vn(p2, 2)}M tham số, ít hơn M1 ~{round(100 * (1 - p2 / p1))}%",
        ], 3.95),
    ]
    for title, lines, y in cards:
        box(s, x, y, w, 2.05, fill=CARD, radius=0.06, name=title)
        text(s, x + 0.22, y + 0.16, w - 0.4, 0.32, title, size=16, bold=True, color=ACCENT)
        text(s, x + 0.22, y + 0.56, w - 0.4, 1.4, ["• " + ln for ln in lines], size=12, color=INK2, spacing=3)

    pts = [
        ("Đầu ra", "Logits 1 kênh 256×256, chưa qua sigmoid — để dùng BCEWithLogits ổn định số."),
        ("Skip connection", "Nối kênh đặc trưng encoder vào decoder, giữ chi tiết độ phân giải cao cho biên polyp."),
        ("So sánh công bằng", "Cùng dạng decoder, chỉ khác encoder và khởi tạo → tách riêng tác dụng của pretraining."),
    ]
    y0 = 1.7 + ih + 0.25
    for i, (k, t) in enumerate(pts):
        xx = 0.6 + i * 2.6
        text(s, xx, y0, 2.45, 0.3, k, size=13, bold=True, color=INK)
        text(s, xx, y0 + 0.32, 2.45, 1.0, t, size=11, color=INK2)

    notes(s, "Thái", (
        f"M1 là U-Net nhóm tự cài bằng PyTorch: encoder 4 tầng, số kênh tăng từ 64 đến 512, mỗi tầng giảm độ phân giải bằng MaxPool; "
        f"bottleneck 1.024 kênh ở 16×16 có Dropout 0,3 để giảm quá khớp. Decoder tăng độ phân giải bằng ConvTranspose và nối đặc trưng encoder qua skip connection "
        f"bằng torch.cat — khác phép cộng trong ResNet — để giữ chi tiết biên. M1 khởi tạo ngẫu nhiên, khoảng {vn(p1, 2)} triệu tham số. "
        f"M2 giữ decoder kiểu U-Net nhưng thay encoder bằng ResNet-34 đã pretrain ImageNet qua thư viện segmentation-models-pytorch, "
        f"khoảng {vn(p2, 2)} triệu tham số. Vì hai mô hình chỉ khác encoder và khởi tạo, chênh lệch kết quả phản ánh tác dụng của pretraining. "
        "Cả hai xuất logits một kênh, chưa qua sigmoid, để loss dùng BCEWithLogits ổn định số học."
    ))


# ── slide: kết quả CNN (Thái) ──────────────────────────────────────────
def slide_cnn_results(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Kết quả CNN (E1, E2)", "Pretrain giúp U-Net tốt hơn và hội tụ nhanh hơn", "Thái")

    # trái-trên: đường cong Val Dice (3 seed mỗi mô hình) — minh họa "hội tụ nhanh hơn"
    cw_ = 3.15
    ch_ = cw_ * 756 / 870
    text(s, 0.6, 1.55, cw_, 0.28, "Val Dice theo epoch (3 seed)", size=12, bold=True, color=INK)
    box(s, 0.59, 1.84, cw_ + 0.02, ch_ + 0.02, fill=WHITE, line=LINE)
    picture_fit(s, assets["valdice"], 0.6, 1.85, w=cw_, name="Val Dice curves")
    text(s, 0.6, 1.88 + ch_, cw_, 0.4, "Cam: E1 từ đầu · xanh: E2 pretrain. E2 vượt 0,85 sau khoảng 10 epoch, E1 cần khoảng 50 epoch.",
         size=10, color=MUTED)

    # phải của hình: Dice theo kích thước polyp — minh họa "polyp lớn tăng +0,071"
    text(s, 3.95, 1.55, 3.3, 0.28, "Dice test theo kích thước polyp", size=12, bold=True, color=INK)
    cd = CategoryChartData()
    cd.categories = ["Nhỏ (n=18)", "Vừa (n=57)", "Lớn (n=25)"]
    cd.add_series("E1 · U-Net", [v("E1", c) for c in ("dice_small_mean", "dice_medium_mean", "dice_large_mean")])
    cd.add_series("E2 · U-Net-R34", [v("E2", c) for c in ("dice_small_mean", "dice_medium_mean", "dice_large_mean")])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(3.85), Inches(1.8), Inches(3.4), Inches(2.95), cd)
    gf.name = "CNN size chart"
    ch = gf.chart
    style_chart_text(ch, 11)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(10)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.82, 0.94, 0.02
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = '0.00'
    va.tick_labels.number_format_is_linked = False
    ch.category_axis.format.line.color.rgb = LINE
    ch.category_axis.tick_labels.font.size = Pt(12)
    hide_value_labels(ch)
    for ser, color, marker, pos, e in zip(ch.plots[0].series, (GREY, ACCENT), (XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.DIAMOND),
                                          (XL_LABEL_POSITION.BELOW, XL_LABEL_POSITION.ABOVE), ("E1", "E2")):
        ser.format.line.fill.background()
        ser.smooth = False
        ser.marker.style = marker
        ser.marker.size = 11
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = WHITE
        label_points(ser, [v(e, c) for c in ("dice_small_mean", "dice_medium_mean", "dice_large_mean")],
                     INK2 if color == GREY else ACCENT, pos)

    rows = [["Test (3 seed)", "Dice", "IoU", "Precision", "Recall", "Epoch"]]
    for e, lab in (("E1", "E1 · U-Net"), ("E2", "E2 · U-Net-R34")):
        rows.append([lab, f"{vn(v(e, 'test_dice_mean'))} ± {vn(v(e, 'test_dice_std'))}", vn(v(e, "test_iou_mean")),
                     vn(v(e, "precision_mean")), vn(v(e, "recall_mean")), vn(v(e, "epochs_mean"), 1)])
    grid(s, 0.6, 5.2, [1.75, 1.45, 0.8, 1.0, 0.85, 0.75], rows, row_h=0.34, size=12, bold_cells={(2, 1)}, name="CNN table")

    x, w = 7.55, 5.18
    d = pv("E2", "E1", "mean_diff")
    calls = [
        (signed(d), "Dice nhờ pretrain (E2 − E1)",
         f"CI 95% [{vn(pv('E2','E1','ci95_low'))}; {vn(pv('E2','E1','ci95_high'))}], thắng {pwins('E2','E1')} ảnh, p Holm < 0,001."),
        (vn(v("E2", "epochs_mean"), 1), f"epoch dừng trung bình (E1: {vn(v('E1', 'epochs_mean'), 1)})",
         f"Std val Dice giữa 3 seed: {vn(v('E2', 'val_dice_std'), 4)} so với {vn(v('E1', 'val_dice_std'), 4)}."),
        (signed(v("E2", "dice_large_mean") - v("E1", "dice_large_mean")), "ở polyp lớn",
         f"Polyp nhỏ không tăng: {vn(v('E1', 'dice_small_mean'))} → {vn(v('E2', 'dice_small_mean'))}."),
    ]
    y = 1.58
    for big, k, t in calls:
        callout(s, x, y, big, k, t, big_w=1.55, w=w)
        y += 0.86

    # ca lỗi điển hình: ảnh · GT · E1 · E2 (TP xanh lá, FP đỏ, FN vàng)
    text(s, x, 4.18, w, 0.3, "Ca lỗi điển hình: polyp 0,9% ảnh, sát mép, cạnh vùng lóa", size=13, bold=True, color=INK)
    psz, pg = 1.2, 0.08
    caps = ["Ảnh nội soi", "Ground truth", "E1 · Dice 0,138", "E2 · Dice 0,157"]
    for i in range(4):
        px_ = x + i * (psz + pg)
        picture_fit(s, assets["hard"][i], px_, 4.5, w=psz, h=psz, name=f"Hard case {i}")
        text(s, px_ - 0.05, 4.5 + psz + 0.03, psz + 0.1, 0.22, caps[i], size=10, color=INK2, align=PP_ALIGN.CENTER)
    text(s, x, 5.98, w, 0.9, [
        "Xanh lá = đúng (TP), đỏ = tô thừa (FP), vàng = bỏ sót (FN). Cả hai nhận nhầm vùng lóa; trung bình 3 seed E2 chỉ 0,083.",
        "Lỗi khác trong 10 ảnh tệ nhất: nếp gấp/cuống giống polyp → tô tràn; polyp nhiều thùy → bỏ sót thùy phẳng.",
    ], size=10.5, color=INK2, spacing=2)

    notes(s, "Thái", (
        f"Chuyển từ U-Net train từ đầu sang U-Net-R34 pretrain, Dice test tăng từ {vn(v('E1','test_dice_mean'))} lên {vn(v('E2','test_dice_mean'))}, "
        f"trung bình hơn {vn(d)}; kiểm định Wilcoxon theo cặp trên 100 ảnh cho thấy khác biệt có ý nghĩa, E2 thắng {pwins('E2','E1')} ảnh. "
        f"E2 cũng hội tụ nhanh hơn, dừng trung bình ở epoch {vn(v('E2','epochs_mean'), 1)} so với {vn(v('E1','epochs_mean'), 1)}, và ổn định hơn giữa các seed: "
        "trên hình Val Dice, đường xanh của E2 vượt 0,85 chỉ sau khoảng 10 epoch, trong khi đường cam của E1 cần khoảng 50 epoch. "
        f"Theo kích thước, pretrain giúp nhiều nhất ở polyp lớn — từ {vn(v('E1','dice_large_mean'))} lên {vn(v('E2','dice_large_mean'))} — vì encoder pretrain cho ngữ cảnh rộng "
        f"để giữ trọn khối lớn; còn polyp nhỏ thì không tăng, đều khoảng {vn(v('E2','dice_small_mean'))}. Đây là lý do phần loss của Linh thử Tversky cho polyp nhỏ. "
        "Ví dụ bên phải là ca khó nhất: polyp chỉ chiếm 0,9% ảnh, nằm sát mép và cạnh vùng lóa sáng; cả hai mô hình tô đỏ vào vùng lóa, "
        "trung bình 3 seed E2 chỉ đạt Dice 0,083. Các lỗi khác là nếp gấp hoặc cuống giống polyp bị tô tràn, và polyp nhiều thùy bị bỏ sót phần phẳng."
    ))


# ── slide: SegFormer (Long) ────────────────────────────────────────────
def slide_segformer(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Kiến trúc Transformer (M3, M4)", "SegFormer-B2: encoder phân tầng, decoder toàn MLP", "Long")

    blocks = [
        ("Ảnh", "3 × 256 × 256", CARD),
        ("Stage 1", "H/4 · 64 kênh\n3 khối", ACCENT_SOFT),
        ("Stage 2", "H/8 · 128 kênh\n4 khối", ACCENT_SOFT),
        ("Stage 3", "H/16 · 320 kênh\n6 khối", ACCENT_SOFT),
        ("Stage 4", "H/32 · 512 kênh\n3 khối", ACCENT_SOFT),
        ("Decoder", "All-MLP\n768 kênh", CARD),
        ("Logits", "1 × H/4 × W/4", CARD),
        ("Upsample", "bilinear →\n256 × 256", CARD),
    ]
    bw, ag, y = 1.25, 0.3, 1.75
    for i, (k, t, fill) in enumerate(blocks):
        x = 0.6 + i * (bw + ag)
        box(s, x, y, bw, 1.15, fill=fill, radius=0.1, name=f"Block {k}")
        text(s, x, y + 0.12, bw, 0.3, k, size=13, bold=True, color=ACCENT if fill == ACCENT_SOFT else INK, align=PP_ALIGN.CENTER)
        text(s, x + 0.05, y + 0.45, bw - 0.1, 0.65, t.split("\n"), size=11, color=INK2, align=PP_ALIGN.CENTER)
        if i < len(blocks) - 1:
            arrow_right(s, x + bw + 0.03, y + 0.45, w=0.24, h=0.24)
    text(s, 0.6, 3.0, 12.1, 0.3, "Encoder MiT-B2 (4 stage, đặc trưng đa tỉ lệ) · decoder gộp đặc trưng cả 4 stage rồi dự đoán ở H/4.",
         size=12, color=MUTED)

    ideas = [
        ("Overlapping patch embedding", "Mỗi stage giảm độ phân giải (×4 ở stage đầu, rồi ×2) bằng patch chồng lấp — tạo đặc trưng đa tỉ lệ như CNN."),
        ("Efficient self-attention", "Rút gọn chuỗi key/value trước khi tính attention, nên rẻ hơn ViT thường trên ảnh độ phân giải cao."),
        ("Mix-FFN, không positional encoding cố định", "Conv 3×3 depthwise trong FFN mang thông tin vị trí; đổi kích thước ảnh không cần nội suy PE."),
    ]
    yy = 3.5
    for i, (k, t) in enumerate(ideas):
        circle_num(s, 0.6, yy + 0.02, 0.4, str(i + 1), size=13)
        text(s, 1.15, yy, 5.6, 0.3, k, size=14, bold=True, color=INK)
        text(s, 1.15, yy + 0.32, 5.6, 0.6, t, size=12, color=INK2)
        yy += 1.0

    rows = [
        ["Cấu hình", "E3 (M3)", "E4 (M4)"],
        ["Encoder", "nvidia/mit-b2", "ngẫu nhiên"],
        ["Decoder", "khởi tạo mới", "khởi tạo mới"],
        ["LR", "3e-4", "1e-4"],
        ["Epoch tối đa", "40", "100"],
        ["Batch", "4", "4"],
        ["Best epoch (s0/1/2)", "24 / 5 / 11", "78 / 65 / 59"],
        ["Tham số", f"{vn(float(R['E3']['params']) / 1e6, 2)}M", f"{vn(float(R['E4']['params']) / 1e6, 2)}M"],
    ]
    grid(s, 7.45, 3.45, [2.1, 1.6, 1.58], rows, row_h=0.36, size=12,
         aligns=[PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.CENTER], name="SegFormer config")

    notes(s, "Long", (
        "Nhánh Transformer dùng SegFormer-B2. Encoder MiT-B2 có 4 stage, độ phân giải giảm dần từ H/4 đến H/32, số kênh 64, 128, 320, 512, "
        "số khối 3, 4, 6, 3 — nên giống CNN ở chỗ cho đặc trưng đa tỉ lệ. Ba điểm chính: patch embedding chồng lấp; self-attention hiệu quả nhờ rút gọn "
        "chuỗi key/value; và Mix-FFN dùng conv 3×3 depthwise thay positional encoding cố định. Decoder toàn MLP gộp đặc trưng 4 stage, ra logits ở H/4, "
        "và wrapper của nhóm nội suy bilinear lên 256×256 trước khi tính loss và metric. E3 nạp encoder pretrain từ nvidia/mit-b2, decoder khởi tạo mới; "
        "E4 khởi tạo ngẫu nhiên toàn bộ. Cả hai khoảng 27,35 triệu tham số. Lưu ý E3 dùng ngân sách 40 epoch và batch 4."
    ))


# ── slide: bảng 2×2 (Long) ─────────────────────────────────────────────
def slide_2x2(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Bảng 2×2 — trả lời Q1", "Pretraining quan trọng hơn kiến trúc", "Long")

    cx, cw, chh, g = 2.05, 2.45, 1.4, 0.15
    text(s, cx, 1.7, cw, 0.3, "Train từ đầu", size=13, color=MUTED, align=PP_ALIGN.CENTER)
    text(s, cx + cw + g, 1.7, cw, 0.3, "Pretrain ImageNet", size=13, color=MUTED, align=PP_ALIGN.CENTER)
    cells = [("CNN", [("E1", "U-Net", False), ("E2", "U-Net-R34", True)]),
             ("Transformer", [("E4", "SegFormer-B2", False), ("E3", "SegFormer-B2", True)])]
    for r, (rowlab, items) in enumerate(cells):
        y = 2.05 + r * (chh + g)
        text(s, 0.6, y, 1.35, chh, rowlab, size=14, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        for c, (e, name, strong) in enumerate(items):
            x = cx + c * (cw + g)
            box(s, x, y, cw, chh, fill=ACCENT if strong else CARD, radius=0.08, name=f"Cell {e}")
            fg = WHITE if strong else INK
            text(s, x + 0.2, y + 0.12, cw - 0.3, 0.3, f"{e} · {name}", size=12, color=fg)
            text(s, x + 0.2, y + 0.4, cw - 0.3, 0.55, vn(v(e, "test_dice_mean")), size=30, font=HEAD, bold=True, color=fg)
            text(s, x + 0.2, y + 0.98, cw - 0.3, 0.3, f"± {vn(v(e, 'test_dice_std'))} · IoU {vn(v(e, 'test_iou_mean'))}",
                 size=11, color=fg)

    rows = [["Dice theo nhóm", "Nhỏ", "Vừa", "Lớn"]]
    for e, lab in (("E1", "E1 · U-Net"), ("E2", "E2 · U-Net-R34"), ("E4", "E4 · SegFormer từ đầu"), ("E3", "E3 · SegFormer pretrain")):
        rows.append([lab] + [vn(v(e, c)) for c in ("dice_small_mean", "dice_medium_mean", "dice_large_mean")])
    grid(s, 0.6, 5.1, [2.6, 1.2, 1.2, 1.15], rows, row_h=0.31, size=12, bold_cells={(3, 1)}, name="Size table")

    def p_txt(a, b):
        p = pv(a, b, "p_holm")
        return "p Holm < 0,001" if p < 0.001 else f"p Holm = {vn(p, 2)}"

    x, w = 7.55, 5.18
    rowsx = [
        ("E2", "E1", "Pretrain giúp CNN", ""),
        ("E3", "E4", "Pretrain giúp Transformer gần gấp 3", ""),
        ("E1", "E4", "Train từ đầu: CNN hơn Transformer", " Tích chập cục bộ có lợi khi ít dữ liệu."),
        ("E2", "E3", "Cùng pretrain: chưa khác biệt", ""),
    ]
    y = 1.75
    for a, b, k, extra in rowsx:
        ci = f"CI [{vn(pv(a, b, 'ci95_low'))}; {vn(pv(a, b, 'ci95_high'))}]" if (a, b) == ("E2", "E3") else f"thắng {pwins(a, b)} ảnh"
        callout(s, x, y, signed(pv(a, b, "mean_diff")), k, f"{a} − {b} · {ci} · {p_txt(a, b)}.{extra}", big_w=1.45, w=w, big_size=24)
        y += 0.93
    box(s, x, 5.6, w, 0.95, fill=ACCENT_SOFT, radius=0.1, name="Caveat")
    text(s, x + 0.2, 5.6, w - 0.4, 0.95,
         "E3 chạy ngân sách 40 epoch, batch 4, khác môi trường với E1/E2 — chênh E2/E3 cần đọc thận trọng.",
         size=12, color=ACCENT, anchor=MSO_ANCHOR.MIDDLE)

    notes(s, "Long", (
        f"Đây là kết quả trọng tâm. Train từ đầu, CNN hơn Transformer rõ rệt: U-Net {vn(v('E1','test_dice_mean'))} so với SegFormer {vn(v('E4','test_dice_mean'))}, "
        f"thắng {pwins('E1','E4')} ảnh. Khi có pretrain ImageNet, Transformer tăng {vn(pv('E3','E4','mean_diff'))}, gần gấp ba mức tăng {vn(pv('E2','E1','mean_diff'))} của CNN, "
        f"và hai họ kiến trúc về sát nhau: {vn(v('E2','test_dice_mean'))} so với {vn(v('E3','test_dice_mean'))}. Chênh {vn(pv('E2','E3','mean_diff'))} này có khoảng tin cậy chứa 0 "
        f"và p sau hiệu chỉnh Holm là {vn(pv('E2','E3','p_holm'), 2)}, nên chưa đủ bằng chứng nói kiến trúc nào tốt hơn. Kết luận: với 800 ảnh train, pretraining quan trọng hơn chọn kiến trúc. "
        "Giải thích: tích chập có thiên kiến quy nạp cục bộ nên học được từ ít dữ liệu, còn Transformer cần pretrain để bù. "
        f"Theo kích thước, SegFormer từ đầu yếu nhất ở polyp nhỏ, chỉ {vn(v('E4','dice_small_mean'))}. Lưu ý E3 dùng ngân sách 40 epoch và batch 4 nên so sánh E2, E3 cần thận trọng."
    ))


# ── slide: phân tích lỗi (Long) ────────────────────────────────────────
def slide_errors(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Phân tích lỗi & Grad-CAM (E3, E4)", "Lỗi tập trung ở polyp nhỏ, phản quang và biên khó", "Long")

    iw = 6.3
    ih = iw * 900 / 1800
    picture_fit(s, ROOT / "results" / "long" / "gradcam_20261123" / "case_cju5xjn5mm78b09871spyqhhr.png", 0.5, 1.65, w=iw,
                name="Grad-CAM specular case")
    text(s, 0.6, 1.65 + ih + 0.05, iw, 0.5,
         "Ca phản quang (seed 0): hàng trên E3 (Dice 0,859), hàng dưới E4 (0,717). Cột: ảnh · GT · mask dự đoán · Grad-CAM.",
         size=11, color=MUTED)
    box(s, 0.6, 5.45, 6.1, 1.25, fill=CARD, radius=0.08, name="Small case")
    text(s, 0.8, 5.55, 5.7, 0.3, "Ca nhỏ sát mép (polyp 0,87% ảnh)", size=13, bold=True, color=INK)
    text(s, 0.8, 5.88, 5.7, 0.8,
         "E3 Dice 0,052, E4 bằng 0: cả hai dự đoán nếp gấp lớn phía trên thay vì polyp. Đây cũng là ca khó nhất của U-Net-R34.",
         size=12, color=INK2)

    x, w = 7.3, 5.43
    sm = [v("E3", c) - v("E4", c) for c in ("dice_small_mean", "dice_medium_mean", "dice_large_mean")]
    callout(s, x, 1.7, pwins("E3", "E4"), "ảnh E3 tốt hơn E4",
            f"Chênh lớn nhất ở polyp nhỏ: {signed(sm[0])} (vừa {signed(sm[1])}, lớn {signed(sm[2])}).", big_w=1.55, w=w)
    text(s, x, 2.75, w, 0.3, "Dấu hiệu trong 25 ảnh lỗi nặng nhất (có thể trùng)", size=13, bold=True, color=INK)
    rows = [["Dấu hiệu", "Số ảnh"], ["Phản quang / điểm sáng", "19"], ["Biên khó phân định", "11"], ["Polyp nhỏ", "6"],
            ["Polyp lớn", "6"], ["Nhầm nếp gấp / cuống", "5 / 4"], ["GT bị cắt ở mép ảnh", "4"], ["Tương phản thấp", "4"]]
    grid(s, x, 3.1, [4.0, 1.43], rows, row_h=0.3, size=12, name="Signs table")
    text(s, x, 5.65, w, 1.1,
         "Grad-CAM tính theo vùng GT, bản đồ thô 8×8: cho biết vùng đóng góp vào logit polyp, không phải attention hay bằng chứng nhân quả.",
         size=11, color=MUTED)

    notes(s, "Long", (
        f"Long rà soát 25 ảnh là hợp của 10 ảnh tệ nhất trong 6 run E3 và E4. Tổng thể, E3 tốt hơn E4 trên {pwins('E3','E4')} ảnh, "
        f"chênh lớn nhất ở polyp nhỏ, {signed(sm[0])} Dice. Trong 25 ảnh lỗi, dấu hiệu hay gặp nhất là phản quang, 19 ảnh, và biên khó phân định, 11 ảnh; "
        "ngoài ra có nhầm nếp gấp, cuống và polyp bị cắt ở mép ảnh. Đây là quan sát trên ảnh lỗi, không phải tỉ lệ của toàn tập. "
        "Hình là ca phản quang: E3 có vùng đáp ứng rộng quanh tổn thương, E4 một điểm nóng nhỏ, nhưng cả hai đều thiếu phần trên phải của polyp. "
        "Ca nhỏ sát mép thì cả hai mô hình nhận nhầm nếp gấp phía trên. Grad-CAM ở đây tính theo vùng GT trên bản đồ 8×8 của stage cuối, "
        "nên chỉ dùng để mô tả, không coi là attention hay bằng chứng nhân quả."
    ))


# ── slide: demo (Long) ─────────────────────────────────────────────────
def slide_demo(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Demo hệ thống", "Web Next.js gọi FastAPI để chạy mô hình", "Long")

    iw = 6.6
    ih = iw * 900 / 1440
    box(s, 0.55, 1.65, iw + 0.1, ih + 0.1, fill=WHITE, radius=0.02, line=LINE, name="Screenshot frame")
    picture_fit(s, assets["web"], 0.6, 1.7, w=iw, name="Web screenshot")
    text(s, 0.6, 1.7 + ih + 0.15, iw, 0.3, "Trang Benchmark: số liệu E1–E7 và SAM tính sẵn, đọc thẳng từ results_final.csv.",
         size=11, color=MUTED)

    x, w = 7.55, 5.18
    flow = [("Trình duyệt", "ảnh ≤ 1024 px"), ("Next.js", ":3000"), ("FastAPI", ":7860"), ("PyTorch", "checkpoint")]
    fw, fg = 1.07, 0.3
    for i, (k, t) in enumerate(flow):
        xx = x + i * (fw + fg)
        box(s, xx, 1.7, fw, 0.8, fill=ACCENT_SOFT, radius=0.12, name=f"Flow {k}")
        text(s, xx, 1.78, fw, 0.3, k, size=12, bold=True, color=ACCENT, align=PP_ALIGN.CENTER)
        text(s, xx, 2.1, fw, 0.3, t, size=10, color=INK2, align=PP_ALIGN.CENTER)
        if i < len(flow) - 1:
            arrow_right(s, xx + fw + 0.03, 1.98, w=0.24, h=0.24)

    pages = [
        ("Phân đoạn", "Chọn ảnh test mẫu hoặc tải ảnh; chọn mô hình; kéo ngưỡng τ; xem mask, heatmap, Dice so với GT, thời gian suy luận."),
        ("So sánh mô hình", "2–3 mô hình cạnh nhau trên cùng ảnh, cùng τ; độ đồng thuận giữa các mask."),
        ("Benchmark", "Kết quả E1–E7 và SAM vẽ sẵn, không cần backend."),
    ]
    y = 2.8
    for i, (k, t) in enumerate(pages):
        circle_num(s, x, y + 0.02, 0.4, str(i + 1), size=13)
        text(s, x + 0.55, y, w - 0.55, 0.3, k, size=14, bold=True, color=INK)
        text(s, x + 0.55, y + 0.32, w - 0.55, 0.65, t, size=12, color=INK2)
        y += 0.95
    text(s, x, 5.7, w, 0.6,
         [(("Chạy: ", {"bold": True, "color": INK}), ("run_demo.bat", {"bold": True, "color": ACCENT}),
           (" (trên máy) · ", {}), ("run_demo.bat -Public", {"bold": True, "color": ACCENT}), (" (link công khai)", {}))],
         size=12, color=INK2)
    text(s, x, 6.1, w, 0.6, "SAM không chạy trực tiếp (CPU chậm). Sản phẩm học tập, không dùng để chẩn đoán.", size=11, color=MUTED)

    notes(s, "Long", (
        "Phần demo gồm frontend Next.js và backend FastAPI của nhóm. Trình duyệt thu nhỏ ảnh xuống tối đa 1024 pixel rồi gửi qua Next.js tới FastAPI; "
        "FastAPI nạp sẵn ba checkpoint U-Net, U-Net-R34 và SegFormer, trả về mask, heatmap xác suất, diện tích polyp và thời gian suy luận. "
        "Trang Phân đoạn cho chọn ảnh mẫu, chọn mô hình, kéo ngưỡng τ và so mask với ground truth; trang So sánh chạy 2 đến 3 mô hình trên cùng ảnh; "
        "trang Benchmark hiển thị kết quả tính sẵn. Bây giờ mình demo trực tiếp. "
        "[Nếu demo lỗi: mở video dự phòng.] SAM không đưa vào demo vì chạy CPU chậm, chỉ trình bày kết quả tính sẵn."
    ))


# ── slide: kết luận (cả nhóm) ──────────────────────────────────────────
def slide_conclusion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Kết luận", "Trả lời bốn câu hỏi", "Cả nhóm")

    items = [
        ("Q1", "Pretraining quan trọng hơn kiến trúc.",
         f"Cùng pretrain: U-Net-R34 {vn(v('E2','test_dice_mean'))} ≈ SegFormer-B2 {vn(v('E3','test_dice_mean'))} (không khác biệt). "
         f"Bỏ pretrain: CNN −{vn(pv('E2','E1','mean_diff'))}, Transformer −{vn(pv('E3','E4','mean_diff'))}.", vn(v("E2", "test_dice_mean"))),
        ("Q2", "Loss không đổi Dice tổng, nhưng đổi kiểu lỗi.",
         f"Dice {vn(v('E5_dice','test_dice_mean'))}–{vn(v('E5_tversky','test_dice_mean'))}, không khác biệt có ý nghĩa. "
         f"Tversky Recall {vn(v('E5_tversky','recall_mean'))} — hợp sàng lọc; Focal Precision {vn(v('E5_focal','precision_mean'))}.",
         vn(v("E5_tversky", "recall_mean"))),
        ("Q3", "Augmentation: chưa kết luận được.",
         "Ba mức chênh ≤ 0,007 Dice test, chỉ 1 seed; basic cao nhất trên validation nên giữ làm mặc định.", "≤ 0,007"),
        ("Q4", "SAM chỉ mạnh khi được chỉ đúng chỗ.",
         f"Hộp GT {vn(v('E6_box','test_dice_mean'))} → hộp lệch ±10% {vn(v('E6_box_noisy','test_dice_mean'))} → một điểm "
         f"{vn(v('E6_point','test_dice_mean'))}; là cận trên vì prompt lấy từ GT.", vn(v("E6_box", "test_dice_mean"))),
    ]
    y = 1.75
    for q, k, t, big in items:
        circle_num(s, 0.6, y + 0.1, 0.5, q, size=13)
        text(s, 1.3, y + 0.02, 8.6, 0.35, k, size=17, bold=True, color=INK)
        text(s, 1.3, y + 0.42, 8.6, 0.55, t, size=13, color=INK2)
        text(s, 10.2, y, 2.55, 0.8, big, size=30, font=HEAD, bold=True, color=ACCENT, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE)
        hline(s, 0.6, y + 1.03, 12.13)
        y += 1.13
    box(s, 0.6, 6.33, 12.13, 0.5, fill=ACCENT_SOFT, radius=0.2, name="Recommendation")
    text(s, 0.85, 6.33, 11.7, 0.5,
         f"Khuyến nghị: U-Net-R34 pretrain + Tversky loss khi ưu tiên không bỏ sót polyp (Dice {vn(v('E5_tversky','test_dice_mean'))}, "
         f"Recall {vn(v('E5_tversky','recall_mean'))}).", size=13, color=ACCENT, bold=True, anchor=MSO_ANCHOR.MIDDLE)

    notes(s, "Cả nhóm", (
        "Gợi ý chia lời: Long nói Q1, Linh nói Q2 đến Q4. "
        f"Q1: pretraining quan trọng hơn kiến trúc — khi cùng pretrain, U-Net-R34 và SegFormer-B2 gần như ngang nhau; bỏ pretrain thì Transformer mất nhiều hơn hẳn CNN. "
        "Q2: đổi hàm loss không làm Dice tổng khác biệt có ý nghĩa, nhưng đổi cân bằng Precision và Recall; Tversky cho Recall cao nhất, phù hợp sàng lọc vì bỏ sót polyp nguy hiểm hơn báo nhầm. "
        "Q3: ba mức augmentation chênh nhau nhỏ hơn dao động giữa seed và mới chạy 1 seed, nên nhóm chưa kết luận. "
        "Q4: SAM rất tốt khi có hộp chuẩn nhưng tụt nhanh khi prompt kém, và vì prompt lấy từ nhãn thật nên đây chỉ là cận trên. "
        "Nếu cần chọn một cấu hình để sàng lọc, nhóm đề xuất U-Net-R34 pretrain với Tversky loss."
    ))


# ── slide: hạn chế (cả nhóm) ───────────────────────────────────────────
def slide_limits(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Hạn chế & hướng phát triển", "Những điều kết quả chưa nói được", "Cả nhóm")

    lim = [
        ("Chia theo ảnh, chưa theo bệnh nhân", "Ảnh cùng bệnh nhân có thể nằm ở cả train và test → kết quả có thể lạc quan."),
        ("Một bộ dữ liệu, 1.000 ảnh", "Chưa kiểm tra trên dữ liệu bệnh viện hay thiết bị khác."),
        ("Ảnh 256 × 256", "Thu nhỏ có thể mất chi tiết polyp nhỏ; metric cũng tính ở 256×256."),
        ("Ngân sách huấn luyện chưa đồng đều", "E3 40 epoch, batch 4, khác môi trường; E7 chỉ 1 seed; polyp nhỏ chỉ 18 ảnh test."),
        ("SAM dùng prompt từ GT", "Chỉ là cận trên; chưa có đánh giá lâm sàng hay bác sĩ xác nhận."),
    ]
    text(s, 0.6, 1.7, 6.6, 0.35, "Hạn chế", size=17, bold=True, color=INK)
    y = 2.15
    for k, t in lim:
        text(s, 0.6, y, 6.6, 0.3, k, size=14, bold=True, color=INK)
        text(s, 0.6, y + 0.31, 6.6, 0.5, t, size=12, color=INK2)
        y += 0.9

    fut = [
        ("Kiểm định chéo miền", "Đánh giá trên CVC-ClinicDB và các bộ khác."),
        ("SAM hai bước", "Mô hình có giám sát sinh hộp → SAM tinh chỉnh biên; fine-tune mask decoder."),
        ("Độ phân giải cao hơn", "Huấn luyện ở 352–512 px cho polyp nhỏ."),
        ("Chia theo bệnh nhân", "Khi có thông tin bệnh nhân hoặc video."),
    ]
    x = 7.7
    box(s, x - 0.25, 1.65, 5.3, 4.95, fill=CARD, radius=0.04, name="Future card")
    text(s, x, 1.8, 4.8, 0.35, "Hướng phát triển", size=17, bold=True, color=ACCENT)
    y = 2.3
    for i, (k, t) in enumerate(fut):
        circle_num(s, x, y + 0.02, 0.38, str(i + 1), size=12)
        text(s, x + 0.52, y, 4.3, 0.3, k, size=14, bold=True, color=INK)
        text(s, x + 0.52, y + 0.31, 4.3, 0.6, t, size=12, color=INK2)
        y += 1.0

    notes(s, "Cả nhóm", (
        "Gợi ý: Thái nói hạn chế về dữ liệu, Long nói ngân sách huấn luyện, Linh nói SAM và hướng phát triển. "
        "Hạn chế lớn nhất là chia tập theo ảnh: Kvasir-SEG không cho mã bệnh nhân, nên ảnh gần giống nhau của cùng bệnh nhân có thể nằm ở cả train và test. "
        "Nhóm chỉ dùng một bộ dữ liệu 1.000 ảnh, chưa kiểm tra trên dữ liệu khác, và đánh giá ở 256×256. Ngân sách chưa hoàn toàn đồng đều: "
        "E3 chạy 40 epoch với batch 4, E7 chỉ 1 seed. SAM dùng prompt từ nhãn thật nên chỉ là cận trên. "
        "Hướng tiếp theo: kiểm định chéo miền, dùng mô hình có giám sát sinh hộp cho SAM, huấn luyện độ phân giải cao hơn và chia theo bệnh nhân khi có thông tin."
    ))


# ── slide: đóng góp & hỏi đáp (cả nhóm) ────────────────────────────────
def slide_contrib(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Đóng góp thành viên", "Mỗi người 33,3% — cảm ơn thầy cô", "Cả nhóm")

    cols = [
        ("A", "Thái", [
            "Dữ liệu: chia tập, EDA, dataset.py, tiền xử lý",
            "U-Net tự cài (M1), U-Net-R34 (M2); E1, E2, dò LR",
            "Backend FastAPI, infer.py",
            "results_final.csv, kiểm định Wilcoxon",
            "Báo cáo §3.1, §4, §5.1, References",
        ]),
        ("B", "Long", [
            "metrics.py, evaluate.py",
            "SegFormer-B2 (M3, M4); E3, E4",
            "Phân tích lỗi 25 ảnh, Grad-CAM",
            "Báo cáo §2, §3.2, §4.3, §5.2",
        ]),
        ("C", "Linh", [
            "train.py, losses.py (dùng chung cả nhóm)",
            "E5 loss, E7 augmentation, E6 SAM",
            "Web demo Next.js, slide",
            "Báo cáo Abstract, §1, §3.3–3.4, §5.3, §6",
            "Ghép Proposal, Milestone",
        ]),
    ]
    cw, gap = 3.88, 0.24
    for i, (letter, name, items) in enumerate(cols):
        x = 0.6 + i * (cw + gap)
        box(s, x, 1.7, cw, 2.85, fill=CARD, radius=0.05, name=f"Contrib {letter}")
        circle_num(s, x + 0.25, 1.9, 0.48, letter, size=15)
        text(s, x + 0.88, 1.92, cw - 1.0, 0.45, name, size=20, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE)
        text(s, x + 0.25, 2.55, cw - 0.45, 1.95, ["• " + it for it in items], size=13, color=INK2, spacing=4)

    text(s, 0.6, 4.85, 12.1, 0.5,
         [(("Công cụ AI: ", {"bold": True, "color": INK}),
           ("[điền công cụ cả nhóm đã dùng]", {"color": AMBER}),
           (" — hỗ trợ viết mã, soạn nháp và dựng slide; nhóm tự chạy, kiểm tra kết quả và chịu trách nhiệm toàn bộ.", {}))],
         size=12, color=INK2)
    hline(s, 0.6, 5.5, 12.13)
    text(s, 0.6, 5.75, 12.1, 0.9, "Cảm ơn thầy cô và các bạn đã lắng nghe — mời đặt câu hỏi.", size=26, font=HEAD, bold=True,
         color=ACCENT, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    notes(s, "Cả nhóm", (
        "Mỗi thành viên đóng góp đều 33,3%. Thái phụ trách dữ liệu, nhánh CNN, backend và tổng hợp kết quả, kiểm định. "
        "Long phụ trách metric, nhánh SegFormer, phân tích lỗi và Grad-CAM. Linh phụ trách vòng lặp huấn luyện và hàm loss dùng chung, "
        "các thí nghiệm loss, augmentation, SAM và web demo. Nhóm có dùng công cụ AI hỗ trợ và đã khai báo trong báo cáo. Cảm ơn thầy cô, mời đặt câu hỏi."
    ))


def main() -> None:
    assets = make_assets()
    prs = Presentation()
    prs.slide_width = Emu(Inches(13.333))
    prs.slide_height = Emu(Inches(7.5))
    prs.core_properties.title = "Phân đoạn polyp trên ảnh nội soi — Kvasir-SEG"
    prs.core_properties.author = "Nhóm: Thái (A), Long (B), Linh (C)"
    slide_cover(prs, assets)          # 1  Linh
    slide_problem(prs, assets)        # 2  Linh
    slide_questions(prs)              # 3  Linh
    slide_data(prs)                   # 4  Thái
    slide_protocol(prs, assets)       # 5  Thái
    slide_cnn_arch(prs, assets)       # 6  Thái
    slide_cnn_results(prs, assets)    # 7  Thái
    slide_segformer(prs)              # 8  Long
    slide_2x2(prs)                    # 9  Long
    slide_errors(prs)                 # 10 Long
    slide_loss(prs)                   # 11 Linh
    slide_sam(prs, assets)            # 12 Linh
    slide_demo(prs, assets)           # 13 Long
    slide_conclusion(prs)             # 14 cả nhóm
    slide_limits(prs)                 # 15 cả nhóm
    slide_contrib(prs)                # 16 cả nhóm
    prs.save(OUT)
    print(f"Đã lưu {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
