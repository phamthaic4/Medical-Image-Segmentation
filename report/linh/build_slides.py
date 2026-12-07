"""Dựng 4 slide phần C (Linh): Bài toán & Động lực (2), Loss/Aug & SAM (2) — §10.5 kế hoạch.

Chạy từ thư mục gốc repo (cần python-pptx, Pillow, numpy):
    python report/linh/build_slides.py
Ra file: report/linh/slides_C_Linh.pptx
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
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report" / "linh" / "slides_C_Linh.pptx"
ASSETS = ROOT / "report" / "linh" / "slides_assets"

INK = RGBColor(0x17, 0x19, 0x1E)
INK2 = RGBColor(0x3A, 0x3F, 0x49)
MUTED = RGBColor(0x6B, 0x71, 0x7C)
LINE = RGBColor(0xE3, 0xE3, 0xDF)
CARD = RGBColor(0xF3, 0xF5, 0xF4)
TEAL = RGBColor(0x0E, 0x7C, 0x74)
TEAL_SOFT = RGBColor(0xDF, 0xF1, 0xEE)
AMBER = RGBColor(0xC2, 0x7A, 0x00)
GREY = RGBColor(0xA9, 0xAE, 0xB6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEAD = "Cambria"
BODY = "Calibri"


def read_results() -> dict[str, dict]:
    with (ROOT / "results" / "results_final.csv").open(encoding="utf-8") as f:
        return {r["experiment"]: r for r in csv.DictReader(f)}


R = read_results()


def v(exp: str, col: str) -> float:
    return float(R[exp][col])


def vn(x: float, d: int = 3) -> str:
    """Số kiểu Việt (dấu phẩy), làm tròn nửa lên như bảng kết quả (0,9005 → 0,901)."""
    return f"{x + 1e-9:.{d}f}".replace(".", ",")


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
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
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


def circle_num(slide, x, y, d, label, fill=TEAL, color=WHITE, size=14):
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


def header(slide, eyebrow, title, n):
    text(slide, 0.6, 0.42, 9, 0.3, eyebrow.upper(), size=11, color=TEAL, bold=True, name="Eyebrow")
    text(slide, 0.6, 0.72, 12.1, 0.8, title, size=34, font=HEAD, bold=True, color=INK, name="Title")
    text(slide, 0.6, 7.0, 8, 0.25, "Phân đoạn polyp nội soi · Kvasir-SEG · Phần C (Linh)", size=10, color=MUTED, name="Footer")
    text(slide, 11.9, 7.0, 0.83, 0.25, str(n), size=10, color=MUTED, align=PP_ALIGN.RIGHT, name="SlideNo")


def style_chart_text(chart, size=12):
    chart.font.size = Pt(size)
    chart.font.name = BODY
    chart.font.color.rgb = INK2


# ── ảnh minh họa ────────────────────────────────────────────────────────
def make_assets() -> dict[str, Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    sid = "cju772304yw5t0818vbw8kkjf"
    img = Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "images" / f"{sid}.jpg").convert("RGB")
    mask = np.array(Image.open(ROOT / "data" / "raw" / "Kvasir-SEG" / "masks" / f"{sid}.jpg").convert("L")) > 127
    img.save(ASSETS / "input.jpg", quality=92)
    Image.fromarray((mask * 255).astype(np.uint8)).convert("RGB").save(ASSETS / "mask.png")

    sam = ASSETS / "sam_row_large.png"
    if not sam.exists():
        fig = Image.open(ROOT / "results" / "sam" / "figures" / "E6_sam_overlays.png").convert("RGB")
        fig.crop((20, 905, 1700, 1175)).save(sam)
    return {"input": ASSETS / "input.jpg", "mask": ASSETS / "mask.png", "sam": sam}


def picture_fit(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


# ── slide 1 ─────────────────────────────────────────────────────────────
def slide_problem(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Bài toán & động lực", "Bỏ sót polyp là bỏ lỡ cơ hội ngăn ung thư", 1)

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
    arrow.fill.fore_color.rgb = TEAL
    arrow.line.fill.background()
    text(s, px, py + ph + 0.12, pw, 0.3, "Đầu vào: ảnh nội soi RGB", size=13, color=MUTED)
    text(s, px + pw + 0.5, py + ph + 0.12, pw, 0.3, "Đầu ra: mask nhị phân H×W", size=13, color=MUTED)

    # dải pipeline
    box(s, px, 4.85, 2 * pw + 0.5, 0.62, fill=CARD, radius=0.2)
    text(s, px + 0.25, 4.85, 2 * pw, 0.62,
         [(("logits → sigmoid → ", {}), ("ngưỡng τ = 0,5", {"bold": True, "color": TEAL}), (" → mask nhị phân → Dice, IoU", {}))],
         size=14, color=INK2, anchor=MSO_ANCHOR.MIDDLE)

    # stat
    text(s, px, 5.75, 1.6, 0.8, "85%", size=40, font=HEAD, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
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


# ── slide 2 ─────────────────────────────────────────────────────────────
def slide_questions(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Câu hỏi nghiên cứu", "Bốn câu hỏi, một giao thức có kiểm soát", 2)

    qs = [
        ("Kiến trúc hay pretraining?", "U-Net vs SegFormer-B2 × train từ đầu vs ImageNet", "E1–E4 · Bảng 2×2"),
        ("Hàm loss đổi được gì?", "BCE+Dice, Dice, Focal, Tversky trên cùng U-Net-R34, chú ý polyp nhỏ", "E5 · 9 run"),
        ("Augmentation có giúp?", "none / basic / strong khi chỉ có 800 ảnh huấn luyện", "E7 · 2 run"),
        ("SAM zero-shot tới đâu?", "Không huấn luyện; prompt hộp GT, hộp nhiễu ±10%, một điểm", "E6 · zero-shot"),
    ]
    cw, ch, gx, gy = 3.55, 2.25, 0.3, 0.3
    for i, (q, d, tag) in enumerate(qs):
        x = 0.6 + (i % 2) * (cw + gx)
        y = 1.85 + (i // 2) * (ch + gy)
        box(s, x, y, cw, ch, fill=CARD, radius=0.06, name=f"Q{i+1} card")
        circle_num(s, x + 0.3, y + 0.25, 0.44, f"Q{i+1}", size=12)
        text(s, x + 0.3, y + 0.82, cw - 0.5, 0.35, q, size=17, bold=True, color=INK)
        text(s, x + 0.3, y + 1.2, cw - 0.5, 0.6, d, size=13, color=INK2)
        text(s, x + 0.3, y + ch - 0.38, cw - 0.6, 0.25, tag, size=11, color=TEAL, bold=True)

    # giao thức
    gx0 = 8.35
    text(s, gx0, 1.85, 4.4, 0.35, "Giao thức chung", size=18, bold=True, color=INK)
    proto = [
        ("800 / 100 / 100", "ảnh train / val / test, chia cố định"),
        ("256 × 256", "cùng độ phân giải cho mọi mô hình"),
        ("1 yếu tố", "mỗi thí nghiệm chỉ đổi 1 thứ so với mốc E2"),
        ("LR trên val", "chọn từ {3e-4, 1e-4, 3e-5}"),
        ("3 seed", "báo cáo mean ± std; test chỉ chạy 1 lần"),
    ]
    y = 2.35
    for big, small in proto:
        text(s, gx0, y, 4.4, 0.4, big, size=20, font=HEAD, bold=True, color=TEAL)
        text(s, gx0, y + 0.42, 4.4, 0.3, small, size=13, color=INK2)
        y += 0.88

    s.notes_slide.notes_text_frame.text = (
        "Nhóm đặt bốn câu hỏi. Một: kiến trúc hay pretraining quan trọng hơn — bảng 2×2 CNN và Transformer, train từ đầu và từ ImageNet. "
        "Hai: hàm loss ảnh hưởng thế nào, nhất là với polyp nhỏ. Ba: augmentation mạnh có giúp khi chỉ có 800 ảnh. "
        "Bốn: SAM không huấn luyện thêm thì làm được tới đâu. "
        "Để so sánh công bằng, mọi cấu hình dùng chung vòng lặp huấn luyện, cùng split, cùng 256×256, mỗi thí nghiệm chỉ đổi một yếu tố, "
        "chọn learning rate trên validation, chạy 3 seed và chỉ đánh giá test một lần."
    )


# ── slide 3 ─────────────────────────────────────────────────────────────
def slide_loss(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "Ablation hàm loss (E5) & augmentation (E7)", "Hàm loss đổi kiểu lỗi, không đổi Dice", 3)

    cats = ["BCE+Dice (E2)", "Dice", "Focal", "Tversky"]
    exps = ["E2", "E5_dice", "E5_focal", "E5_tversky"]
    cd = CategoryChartData()
    cd.categories = cats
    cd.add_series("Precision", [v(e, "precision_mean") for e in exps])
    cd.add_series("Recall", [v(e, "recall_mean") for e in exps])
    gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.75), Inches(7.2), Inches(4.0), cd)
    gf.name = "Precision-Recall chart"
    ch = gf.chart
    style_chart_text(ch, 12)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(12)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0.86, 0.96, 0.02
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = LINE
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.font.color.rgb = MUTED
    va.tick_labels.number_format = '0.00'
    va.tick_labels.number_format_is_linked = False
    ca = ch.category_axis
    ca.format.line.color.rgb = LINE
    ca.tick_labels.font.size = Pt(12)
    for ser, color, marker in zip(ch.plots[0].series, (INK, TEAL), (XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.DIAMOND)):
        ser.format.line.fill.background()  # chỉ chấm, không nối — các loss không có thứ tự
        ser.smooth = False
        ser.marker.style = marker
        ser.marker.size = 11
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = WHITE
        ser.data_labels.show_value = True
        ser.data_labels.number_format = '0.000'
        ser.data_labels.number_format_is_linked = False
        ser.data_labels.position = XL_LABEL_POSITION.ABOVE if color == INK else XL_LABEL_POSITION.BELOW
        ser.data_labels.font.size = Pt(11)
        ser.data_labels.font.color.rgb = color
    text(s, 0.6, 5.8, 7.0, 0.5,
         f"Dice test của 4 loss: {vn(v('E5_dice','test_dice_mean'))}–{vn(v('E5_tversky','test_dice_mean'))}, chênh nhỏ hơn dao động giữa seed (Wilcoxon + Holm: không khác biệt có ý nghĩa).",
         size=12, color=MUTED)

    # callouts
    cx = 8.15
    calls = [
        (vn(v("E5_tversky", "recall_mean")), "Recall cao nhất — Tversky", "β = 0,7 phạt bỏ sót (FN) nặng hơn vẽ thừa (FP)."),
        (vn(v("E5_focal", "precision_mean")), "Precision cao nhất — Focal", "Mask gọn nhưng hụt viền: Recall thấp nhất."),
        (vn(v("E5_tversky", "dice_small_mean")), "Dice polyp nhỏ — Tversky", f"so với {vn(v('E2','dice_small_mean'))} của BCE+Dice (18 ảnh, xu hướng)."),
    ]
    y = 1.8
    for big, k, t in calls:
        text(s, cx, y, 1.55, 0.6, big, size=28, font=HEAD, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
        text(s, cx + 1.65, y + 0.02, 2.95, 0.3, k, size=14, bold=True, color=INK)
        text(s, cx + 1.65, y + 0.34, 2.95, 0.55, t, size=12, color=INK2)
        y += 1.05

    # E7
    box(s, cx, 5.0, 4.6, 1.55, fill=CARD, radius=0.08, name="E7 card")
    text(s, cx + 0.25, 5.12, 4.1, 0.3, "Augmentation (E7, 1 seed)", size=14, bold=True, color=INK)
    aug = [("none", "E7_none"), ("basic", "E7_basic"), ("strong", "E7_strong")]
    for i, (lab, e) in enumerate(aug):
        x = cx + 0.25 + i * 1.4
        text(s, x, 5.5, 1.3, 0.45, vn(v(e, "test_dice_mean")), size=22, font=HEAD, bold=True, color=INK)
        text(s, x, 5.95, 1.3, 0.25, lab, size=12, color=MUTED)
    text(s, cx + 0.25, 6.22, 4.1, 0.3, "Chênh < 0,01 — không kết luận được aug mạnh giúp hay hại.", size=11, color=INK2)

    s.notes_slide.notes_text_frame.text = (
        "Giữ nguyên U-Net-R34 và chỉ đổi hàm loss. Dice tổng gần như không đổi, từ 0,887 đến 0,901, chênh nhỏ hơn dao động giữa các seed. "
        "Khác biệt thật nằm ở kiểu lỗi: Tversky với beta 0,7 phạt bỏ sót nặng hơn nên Recall cao nhất 0,942 và nhỉnh nhất trên polyp nhỏ; "
        "Focal cho Precision cao nhất 0,939 nhưng hụt viền. Trên lâm sàng, bỏ sót polyp nguy hiểm hơn vẽ thừa nên Tversky là lựa chọn hợp lý. "
        "Với augmentation, ba mức chênh dưới 0,01 và mới có 1 seed, nên nhóm không kết luận."
    )


# ── slide 4 ─────────────────────────────────────────────────────────────
def slide_sam(prs, assets):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    header(s, "SAM zero-shot (E6)", "SAM giỏi khi được chỉ đúng chỗ", 4)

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
    ser.data_labels.show_value = True
    ser.data_labels.number_format = '0.000'
    ser.data_labels.number_format_is_linked = False
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    ser.data_labels.font.size = Pt(12)
    ser.data_labels.font.color.rgb = INK
    for idx in range(4):
        pt = ser.points[idx]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = GREY if idx == 0 else TEAL
        pt.format.line.fill.background()

    cx = 8.0
    calls = [
        (f"−{vn(round(v('E6_box','test_dice_mean') + 1e-9, 3) - round(v('E6_box_noisy','test_dice_mean') + 1e-9, 3))}", "khi hộp chỉ lệch ±10%",
         f"Polyp lớn bị nặng nhất: {vn(v('E6_box','dice_large_mean'))} → {vn(v('E6_box_noisy','dice_large_mean'))}."),
        (vn(v("E6_point", "test_dice_mean")), "với một điểm", "Một điểm quá mơ hồ: SAM tô một phần polyp hoặc tràn ra mô lành."),
    ]
    y = 1.8
    for big, k, t in calls:
        text(s, cx, y, 1.7, 0.6, big, size=28, font=HEAD, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)
        text(s, cx + 1.8, y + 0.02, 2.95, 0.3, k, size=14, bold=True, color=INK)
        text(s, cx + 1.8, y + 0.34, 2.95, 0.6, t, size=12, color=INK2)
        y += 1.1
    box(s, cx, 4.0, 4.75, 0.62, fill=TEAL_SOFT, radius=0.15, name="Caveat")
    text(s, cx + 0.2, 4.0, 4.4, 0.62, "Prompt lấy từ ground truth ⇒ cận trên lạc quan, không so ngang hàng với mô hình tự tìm polyp.",
         size=12, color=TEAL, anchor=MSO_ANCHOR.MIDDLE)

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


def main() -> None:
    assets = make_assets()
    prs = Presentation()
    prs.slide_width = Emu(Inches(13.333))
    prs.slide_height = Emu(Inches(7.5))
    prs.core_properties.title = "Phân đoạn polyp — phần C: Bài toán, Loss/Aug, SAM"
    prs.core_properties.author = "Linh (Thành viên C)"
    slide_problem(prs, assets)
    slide_questions(prs)
    slide_loss(prs)
    slide_sam(prs, assets)
    prs.save(OUT)
    print(f"Đã lưu {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
