"""Builds the 15-Slide Data Science Project Presentation Deck (Part 4 & Part 5)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import nsdecls
from pptx.util import Inches, Pt

ROOT = Path(r"D:\VSF\Sentiment_Topic_Classification")
PRES_DIR = ROOT / "presentation"
FIG_DIR = PRES_DIR / "figures"
OUT_PPTX = PRES_DIR / "BERT_Twitter_Topic_Modeling_Evaluation_v3.pptx"
OUT_PPTX_PRIMARY = PRES_DIR / "BERT_Twitter_Topic_Modeling_Evaluation.pptx"

# Sky Blue & White Clouds Editorial Color System (100% synced with figures)
INK = RGBColor(12, 59, 110)            # #0C3B6E Deep Sky Navy
INK_SOFT = RGBColor(14, 116, 178)      # #0E74B2 Clear Azure
CANVAS = RGBColor(255, 255, 255)       # #FFFFFF Pure Cloud White
SURFACE = RGBColor(255, 255, 255)      # #FFFFFF Floating White Cloud Cards
SURFACE_ALT = RGBColor(242, 249, 255)  # #F2F9FF Soft Cloud-Sky Tint
BORDER = RGBColor(186, 230, 253)       # #BAE6FD Soft Sky Hairline
TEXT_DARK = RGBColor(15, 41, 66)       # #0F2942
TEXT_MUTED = RGBColor(75, 107, 138)    # #4B6B8A
TEXT_DIM = RGBColor(232, 246, 255)     # #E8F6FF
WHITE = RGBColor(255, 255, 255)

TEAL = RGBColor(2, 132, 199)           # #0284C7 Rich Sky Azure
TEAL_BRIGHT = RGBColor(56, 189, 248)   # #38BDF8 Vivid Sky Blue
TEAL_TINT = RGBColor(224, 242, 254)    # #E0F2FE Clear Sky Tint
EMERALD = RGBColor(5, 150, 105)        # #059669 Fresh Emerald
EMERALD_TINT = RGBColor(236, 253, 245) # #ECFDF5
CORAL = RGBColor(225, 73, 73)          # #E14949
CORAL_TINT = RGBColor(254, 242, 242)   # #FEF2F2
AMBER = RGBColor(217, 119, 6)          # #D97706
AMBER_TINT = RGBColor(255, 251, 235)   # #FFFBEB

FONT_MAIN = "Segoe UI"
FONT_CODE = "Consolas"
TOTAL_SLIDES = 15


def strip_shadow(shp) -> None:
    """Explicitly removes PowerPoint default drop shadow so shapes remain flat and editorial."""
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    old_eff = spPr.find("{http://schemas.openxmlformats.org/drawingml/2006/main}effectLst")
    if old_eff is not None:
        spPr.remove(old_eff)
    spPr.append(parse_xml(f'<a:effectLst {nsdecls("a")}/>'))


def set_bg(slide, color: RGBColor) -> None:
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    strip_shadow(shp)


def add_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor | None,
    line: RGBColor | None = None,
    lw: float = 0.8,
    radius: float | None = None,
):
    kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius is not None else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None and len(shp.adjustments) > 0:
        shp.adjustments[0] = radius
    if fill is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    else:
        shp.fill.background()
    if line is not None:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
    else:
        shp.line.fill.background()
    strip_shadow(shp)
    return shp


def add_zone(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    fill: RGBColor = SURFACE,
    accent_left: RGBColor | None = None,
    accent_top: RGBColor | None = None,
    border: RGBColor | None = None,
) -> None:
    """Floating cloud-white editorial surface zone with delicate sky hairline (zero drop shadows)."""
    eff_border = BORDER if border is None else border
    add_rect(slide, x, y, w, h, fill=fill, line=eff_border, lw=0.75)
    if accent_left is not None:
        add_rect(slide, x, y, 0.055, h, fill=accent_left, line=None)
    if accent_top is not None:
        add_rect(slide, x, y, w, 0.045, fill=accent_top, line=None)


def add_text_runs(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    paragraphs_spec: Sequence[Tuple[Sequence[Tuple[str, dict]], dict]],
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0

    for idx, (runs, p_opts) in enumerate(paragraphs_spec):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = p_opts.get("align", PP_ALIGN.LEFT)
        if "space_after" in p_opts:
            p.space_after = Pt(p_opts["space_after"])
        if "space_before" in p_opts:
            p.space_before = Pt(p_opts["space_before"])
        if "line_spacing" in p_opts:
            p.line_spacing = p_opts["line_spacing"]
        for rtext, ropts in runs:
            r = p.add_run()
            r.text = rtext
            r.font.name = ropts.get("font", FONT_MAIN)
            r.font.size = Pt(ropts.get("size", 10.5))
            r.font.bold = ropts.get("bold", False)
            r.font.italic = ropts.get("italic", False)
            r.font.color.rgb = ropts.get("color", TEXT_DARK)
    return tb


def add_bullets(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    items: Sequence[Tuple[str, str]],
    font_size: float = 10.0,
    space_after: float = 5.0,
    lead_color: RGBColor = INK,
    body_color: RGBColor = TEXT_DARK,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if lead:
            r0 = p.add_run()
            r0.text = f"\u25aa {lead} "
            r0.font.name = FONT_MAIN
            r0.font.size = Pt(font_size)
            r0.font.bold = True
            r0.font.color.rgb = lead_color
        r1 = p.add_run()
        r1.text = ("" if lead else "\u25aa ") + body
        r1.font.name = FONT_MAIN
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = body_color
    return tb


def add_chrome(slide, kicker: str, action_title: str, slide_num: int, title_size: float = 17.5) -> None:
    """Airy Sky Blue & White Clouds header backdrop & clean bottom tracking rule."""
    slide.shapes.add_picture(str(FIG_DIR / "sky_content_bg.png"), 0, 0, width=Inches(13.333), height=Inches(7.5))
    add_rect(slide, 0, 0, 2.8, 0.055, fill=INK)
    add_rect(slide, 2.8, 0, 6.0, 0.055, fill=TEAL)
    add_rect(slide, 8.8, 0, 4.533, 0.055, fill=TEAL_BRIGHT)

    add_text_runs(slide, 0.55, 0.14, 12.23, 0.90, [
        ([(kicker.upper(), {"size": 8.8, "bold": True, "color": TEAL})], {"space_after": 2}),
        ([(action_title, {"size": title_size, "bold": True, "color": INK})], {"line_spacing": 1.08}),
    ])
    add_rect(slide, 0.55, 1.08, 12.233, 0.012, fill=BORDER)

    # Bottom footer
    add_rect(slide, 0.55, 7.13, 12.233, 0.008, fill=BORDER)
    add_text_runs(slide, 0.55, 7.18, 10.5, 0.24, [
        ([("Dự án Phân loại Chủ đề Twitter (cardiffnlp/tweet_topic_multi)  \u2022  Mô hình BERT (10 Epochs + Early Stopping)",
           {"size": 8.3, "color": TEXT_MUTED})], {}),
    ])
    add_text_runs(slide, 11.40, 7.18, 1.38, 0.24, [
        ([(f"{slide_num} / {TOTAL_SLIDES}", {"size": 8.5, "bold": True, "color": INK})], {"align": PP_ALIGN.RIGHT}),
    ])


def add_image_fitted(slide, path: Path, x: float, y: float, max_w: float, max_h: float):
    px_w, px_h = Image.open(path).size
    scale = min(max_w / px_w, max_h / px_h)
    w = px_w * scale
    h = px_h * scale
    left = x + (max_w - w) / 2.0
    top = y + (max_h - h) / 2.0
    return slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _style_booktabs_cell(cell, border_hex: str = "BAE6FD", top_pt: float = 0.0, bot_pt: float = 0.6) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("lnL", "lnR", "lnT", "lnB"):
        old = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{tag}")
        if old is not None:
            tcPr.remove(old)
    tcPr.append(parse_xml(f'<a:lnL {nsdecls("a")} w="0"><a:noFill/></a:lnL>'))
    tcPr.append(parse_xml(f'<a:lnR {nsdecls("a")} w="0"><a:noFill/></a:lnR>'))
    if top_pt > 0:
        w_emu = int(top_pt * 12700)
        tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="{w_emu}"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:lnT>'))
    else:
        tcPr.append(parse_xml(f'<a:lnT {nsdecls("a")} w="0"><a:noFill/></a:lnT>'))
    if bot_pt > 0:
        w_emu = int(bot_pt * 12700)
        tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="{w_emu}"><a:solidFill><a:srgbClr val="{border_hex}"/></a:solidFill></a:lnB>'))
    else:
        tcPr.append(parse_xml(f'<a:lnB {nsdecls("a")} w="0"><a:noFill/></a:lnB>'))


def add_booktabs_table(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    font_size: float = 8.8,
    highlight_rows: dict[int, RGBColor] | None = None,
    left_align_cols: set[int] = {0},
):
    highlight_rows = highlight_rows or {}
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = TEAL_TINT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = cell.margin_right = Inches(0.06)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci in left_align_cols else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = INK
        _style_booktabs_cell(cell, "0C3B6E", top_pt=1.6, bot_pt=1.2)

    last_ri = len(rows) - 1
    for ri, row in enumerate(rows):
        row_bg = highlight_rows.get(ri, CANVAS if ri % 2 == 0 else SURFACE_ALT)
        is_hl = ri in highlight_rows
        for ci, val in enumerate(row):
            cell = tbl.cell(ri + 1, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.025)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci in left_align_cols else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (ci == 0 and (val.startswith("S") or val.startswith("Mean")))
            r.font.color.rgb = INK if is_hl else TEXT_DARK
            bot_pt = 1.6 if ri == last_ri else 0.55
            bhex = "0C3B6E" if ri == last_ri else ("7DD3FC" if is_hl else "D6EEFE")
            _style_booktabs_cell(cell, bhex, top_pt=0.0, bot_pt=bot_pt)
    return tbl


def build_deck() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: SKY BLUE & WHITE CLOUDS EDITORIAL COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    s1.shapes.add_picture(str(FIG_DIR / "sky_cover_bg.png"), 0, 0, width=Inches(13.333), height=Inches(7.5))

    # Top white cloud pill kicker
    add_rect(s1, 0.78, 0.72, 5.25, 0.34, fill=CANVAS, line=BORDER, lw=0.75, radius=0.45)
    add_text_runs(s1, 0.90, 0.72, 5.01, 0.34, [
        ([("BÁO CÁO DỰ ÁN KHOA HỌC DỮ LIỆU  \u2022  MÔ HÌNH HÓA & ĐÁNH GIÁ",
           {"size": 9.5, "bold": True, "color": TEAL})], {"align": PP_ALIGN.CENTER}),
    ], valign=MSO_ANCHOR.MIDDLE)

    add_text_runs(s1, 0.78, 1.30, 8.45, 2.45, [
        ([("Phân loại Chủ đề Đa nhãn trên Twitter (X)\nbằng BERT Cải tiến Dựa trên Phân tích Lỗi",
           {"size": 26, "bold": True, "color": WHITE})], {"space_after": 16, "line_spacing": 1.15}),
        ([("Thí nghiệm một biến (S0 \u2192 S5)  \u2022  10 Epochs + Early Stopping  \u2022  Phân tích Lỗi & Khuyến nghị Triển khai",
           {"size": 12.4, "bold": True, "color": TEXT_DIM})], {"line_spacing": 1.25}),
    ])

    # Floating pure white cloud spec card
    add_rect(s1, 0.78, 4.00, 8.35, 1.14, fill=CANVAS, line=BORDER, lw=1.0, radius=0.08)
    add_rect(s1, 0.92, 4.16, 0.055, 0.82, fill=TEAL)
    add_text_runs(s1, 1.10, 4.10, 7.85, 0.94, [
        ([("Kiến trúc duy nhất: ", {"size": 10.6, "bold": True, "color": TEAL}),
          ("bert-base-uncased (110M tham số, 12 tầng, d = 768)", {"size": 10.6, "bold": True, "color": INK})], {"space_after": 5}),
        ([("Dữ liệu & Giao thức: ", {"size": 10.6, "bold": True, "color": TEAL}),
          ("cardiffnlp/tweet_topic_multi (19 chủ đề, 7,410 tweets, Temporal Split 2020 \u2192 2021)", {"size": 10.6, "color": TEXT_DARK})], {}),
    ], valign=MSO_ANCHOR.MIDDLE)

    add_text_runs(s1, 0.78, 6.68, 8.45, 0.36, [
        ([("Phạm vi báo cáo: Giai đoạn Mô hình hóa BERT (Phần 4)  \u2192  Đánh giá, Đối chứng & Phân tích lỗi (Phần 5)",
           {"size": 10.2, "bold": True, "color": INK})], {}),
    ])

    # Right Floating White Cloud KPI Panel
    add_zone(s1, 9.56, 0.56, 3.26, 6.38, fill=CANVAS, accent_top=TEAL, border=BORDER)
    hero_kpis = [
        ("0.7186", "Micro-F1 (S4 Global) trên test_2021", "Vượt Antypas et al. (2022) +6.36 pts", TEAL),
        ("0.5842", "Macro-F1 (S5 Shrinkage) trên test_2021", "Vượt mốc COLING 2022 +13.32 pts", EMERALD),
        ("0 / 19", "Lớp Sụp đổ Hoàn toàn (F1 = 0)", "Xóa sổ từ 6/19 (@0.50) & 1/19 (S0)", INK),
        ("-1.74 pts", "Độ Suy giảm Thời gian 2020 \u2192 2021", "Bền bỉ gấp >4\u00d7 so với TF-IDF (-7.36)", EMERALD),
    ]
    for i, (val, lbl, sub, col) in enumerate(hero_kpis):
        ky = 0.80 + i * 1.54
        add_text_runs(s1, 9.80, ky, 2.82, 1.30, [
            ([(val, {"size": 27, "bold": True, "color": col})], {"space_after": 2}),
            ([(lbl, {"size": 9.8, "bold": True, "color": INK})], {"space_after": 2}),
            ([(sub, {"size": 8.5, "color": TEXT_MUTED})], {}),
        ])
        if i < 3:
            add_rect(s1, 9.80, ky + 1.38, 2.78, 0.012, fill=BORDER)

    set_notes(s1, "Trang bìa chủ đề xanh dương bầu trời & mây trắng: tóm tắt thành tựu cốt lõi của mô hình BERT của dự án (Micro-F1 0.7186, Macro-F1 0.5842, 0 lớp sụp đổ trên test_2021).")

    # =========================================================================
    # SLIDE 2: CHIẾN LƯỢC MÔ HÌNH HÓA (S0 -> S5)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_chrome(
        s2,
        "Phần 4 \u2022 Chiến lược Mô hình hóa (Thiết kế Dự án)",
        "Chỉ Dùng 1 Mô hình BERT, Cải tiến Tuần tự 6 Bước theo Bài toán Thực tế (S0 \u2192 S5)",
        2,
        title_size=17.2,
    )

    bridges = [
        ("Tại sao Chọn Duy nhất BERT?", TEAL,
         "Self-Attention hai chiều hiểu ngữ cảnh thực thể & tiếng lóng mới, chống trôi dạt (-1.74 pts vs -7.36 TF-IDF) với chi phí 110M gọn nhẹ."),
        ("3 Ràng buộc Khám phá từ EDA", INK,
         "Lệch 20.18:1 (91.01% ô 0), 51.78% tweet có \u22652 nhãn (LC=1.708), và trôi dạt thời gian d_JS=0.1377 kèm mặt nạ Cardiff & 741 ký tự BMP."),
        ("Quy trình Cải tiến Từng bước", EMERALD,
         "Mỗi vòng lặp chỉ đổi đúng 1 yếu tố trên Kaggle T4 (10 epochs, patience=3, cosine warmup) để đo chính xác giá trị của từng quyết định thiết kế."),
    ]
    for i, (t, col, body) in enumerate(bridges):
        bx = 0.55 + i * 4.18
        add_zone(s2, bx, 1.24, 3.88, 1.24, fill=SURFACE, accent_left=col)
        add_text_runs(s2, bx + 0.18, 1.32, 3.58, 1.08, [
            ([(t, {"size": 10.8, "bold": True, "color": col})], {"space_after": 4}),
            ([(body, {"size": 9.3, "color": TEXT_DARK})], {"line_spacing": 1.15}),
        ])

    # Horizontal editorial 6-step ladder (2 rows x 3 sleek borderless zones)
    ladder_items = [
        ("S0", "Stock Head + BCE", "Mốc chuẩn HuggingFace",
         "AutoModel ([CLS]+tanh), lr = 2e-5 đồng nhất toàn mạng.",
         "Hạn chế: Head thiếu khớp đến ep 8/10; 1\u20136 lớp chết F1=0.", CORAL),
        ("S1", "+ Custom Head & Diff LR", "Mở khóa gradient lớp hiếm",
         "Head Linear trực tiếp với head_lr = 5e-4 (25\u00d7), khởi tạo tái lập cố định.",
         "Kết quả: 0/19 lớp chết; Macro 2021 tăng +11.63 pts (0.5786).", TEAL),
        ("S2", "+ TweetTextCleaner", "Chuẩn hóa hướng WordPiece",
         "Đổi @user, @ Entity, http link, tách #camelCase, diễn giải Emoji.",
         "Kết quả: Xóa 0 [UNK]; cắt 67 FP trên 2021 (816 \u2192 749).", TEAL),
        ("S3", "+ Hybrid Pool & MSD", "Thu hồi đa chủ đề đồng thời",
         "LayerNorm(CLS + w_m*Mean + w_a*Attn) + MSD K=5 (p=0.2).",
         "Kết quả: Thu hồi +62 TP; tweet 3+ nhãn tăng +3.65 pts (0.710).", EMERALD),
        ("S4", "+ Damped W-BCE", "Cân bằng đuôi dài ổn định",
         "Lũy thừa 0.5, chặn trần 6.0: trọng số [1.44, 6.00] vs [2.07, 30].",
         "Kết quả: Đỉnh Micro 2021 (0.7186), EM 45.32%, drift chỉ -1.74 pts.", EMERALD),
        ("S5", "+ Shrinkage (k = 20)", "Chống Overfitting ngưỡng Val",
         "Co cụm ngưỡng Emp-Bayes về tau_g=0.60 theo số mẫu val n_c.",
         "Kết quả: Đỉnh Macro 2021 (0.5842), TP=1,910, 3+ nhãn đạt 0.7238.", INK),
    ]
    for i, (code, name, tag, chg, res, col) in enumerate(ladder_items):
        r, c = divmod(i, 3)
        lx = 0.55 + c * 4.18
        ly = 2.68 + r * 2.22
        add_zone(s2, lx, ly, 3.88, 2.04, fill=CANVAS, accent_top=col, border=BORDER)
        add_rect(s2, lx + 0.14, ly + 0.15, 0.52, 0.28, fill=col)
        add_text_runs(s2, lx + 0.14, ly + 0.15, 0.52, 0.28, [
            ([(code, {"size": 10.0, "bold": True, "color": WHITE})], {"align": PP_ALIGN.CENTER}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s2, lx + 0.74, ly + 0.13, 3.04, 0.32, [
            ([(name, {"size": 11.2, "bold": True, "color": INK})], {}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s2, lx + 0.14, ly + 0.50, 3.60, 0.24, [
            ([(tag.upper(), {"size": 8.0, "bold": True, "color": col})], {}),
        ])
        add_rect(s2, lx + 0.14, ly + 0.76, 3.60, 0.008, fill=BORDER)
        add_text_runs(s2, lx + 0.14, ly + 0.84, 3.60, 1.12, [
            ([("Thay đổi: ", {"size": 9.2, "bold": True, "color": INK}), (chg, {"size": 9.2, "color": TEXT_DARK})], {"space_after": 4, "line_spacing": 1.14}),
            ([("Tác động: ", {"size": 9.2, "bold": True, "color": col}), (res, {"size": 9.2, "color": TEXT_DARK})], {"line_spacing": 1.14}),
        ])
    set_notes(s2, "Mỗi bước từ S0->S5 thay đổi duy nhất một yếu tố để kiểm chứng trực tiếp nguyên nhân-kết quả.")

    # =========================================================================
    # SLIDE 3: KIẾN TRÚC TỔNG THỂ & TIỀN XỬ LÝ (S1 -> S2)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_chrome(
        s3,
        "Phần 4 \u2022 Kiến trúc Tổng thể & Chuẩn hóa Dữ liệu (S1 \u2192 S2)",
        "Mở khóa Tốc độ Head (25\u00d7) & Khử [UNK] WordPiece Trước khi Gộp Đa nhánh",
        3,
    )

    add_zone(s3, 0.55, 1.24, 7.12, 5.74, fill=CANVAS, accent_top=TEAL, border=BORDER)
    add_image_fitted(s3, FIG_DIR / "slide_fig_01_arch.png", 0.65, 1.38, 6.92, 5.10)
    add_text_runs(s3, 0.65, 6.56, 6.92, 0.30, [
        ([("Hình 3.1: So sánh cấu trúc Stock BERT (S0) và quy trình BERT cải tiến của dự án (S1 \u2192 S5).",
           {"size": 8.6, "italic": True, "color": TEXT_MUTED})], {"align": PP_ALIGN.CENTER}),
    ])

    # Right editorial stack (S1, S2 + Bridge to S3 Attention Pooling)
    add_zone(s3, 7.88, 1.24, 4.90, 1.56, fill=SURFACE, accent_left=TEAL)
    add_text_runs(s3, 8.06, 1.33, 4.58, 0.28, [
        ([("S1 \u2022 Custom Linear Head & Tốc độ học Phân tầng", {"size": 10.8, "bold": True, "color": TEAL})], {}),
    ])
    add_bullets(s3, 8.06, 1.65, 4.58, 1.08, [
        ("Gỡ tanh pooler:", "Backbone giữ lr=2e-5; tầng đầu ra mới học với lr_head=5e-4 (gấp 25\u00d7), giúp lớp hiếm hội tụ kịp thời."),
        ("Cố định tái lập:", "Khóa seed trước khi khởi tạo lớp Linear để so sánh công bằng giữa các bước cải tiến."),
    ], font_size=9.2, space_after=4)

    add_zone(s3, 7.88, 2.94, 4.90, 1.60, fill=SURFACE, accent_left=EMERALD)
    add_text_runs(s3, 8.06, 3.03, 4.58, 0.28, [
        ([("S2 \u2022 TweetTextCleaner (Hướng WordPiece)", {"size": 10.8, "bold": True, "color": EMERALD})], {}),
    ])
    add_bullets(s3, 8.06, 3.35, 4.58, 1.10, [
        ("Bảo tồn ý định link:", "{{URL}} \u2192 http link (giữ tín hiệu bài tin/chia sẻ); {{USERNAME}} \u2192 @user; {@Entity@} \u2192 @ Entity."),
        ("Xóa 0 [UNK] token:", "Tách từ #camelCase & ánh xạ 741 ký tự BMP/Emoji sang ngữ nghĩa chủ đề."),
    ], font_size=9.2, space_after=4)

    add_zone(s3, 7.88, 4.68, 4.90, 2.30, fill=SURFACE, accent_left=CORAL)
    add_text_runs(s3, 8.06, 4.77, 4.58, 0.28, [
        ([("Giới hạn của [CLS] Đơn lẻ \u2192 Động lực cho S3", {"size": 10.8, "bold": True, "color": CORAL})], {}),
    ])
    add_bullets(s3, 8.06, 5.10, 4.58, 1.80, [
        ("Tín hiệu đa nhãn bị rải rác:", "51.78% tweet chứa \u22652 chủ đề nằm ở các cụm từ khác nhau, nhưng [CLS] thường bị chủ đề chính lấn át."),
        ("Nghẽn hiệu năng tại S2:", "Sau S2, nhóm tweet 3+ nhãn mới đạt 0.6735 (thấp hơn 1 nhãn tới 8.5 pts) và độ trôi dạt 2020\u21922021 vẫn cao (-4.33 pts)."),
        ("Giải pháp bước S3 (Slide 4):", "Bổ sung Attention Pooling + Residual Hybrid Pooling + MSD để thu hồi toàn bộ tín hiệu phụ."),
    ], font_size=9.0, space_after=4)
    set_notes(s3, "Slide 3 tập trung vào tổng thể pipeline, S1 (Head LR 25x), S2 (TweetTextCleaner) và đặt rõ vấn đề nghẽn [CLS] dẫn sang Slide 4 chuyên sâu về Attention Pooling + MSD.")

    # =========================================================================
    # SLIDE 4: ATTENTION POOLING, RESIDUAL HYBRID POOLING & MSD (S3)
    # =========================================================================
    s4_attn = prs.slides.add_slide(blank)
    add_chrome(
        s4_attn,
        "Phần 4 \u2022 Kiến trúc Attention Pooling & Multi-Sample Dropout (S3)",
        "Attention Pooling & Multi-Sample Dropout: Thu hồi +62 TP & +3.65 pts Tweet 3+ Nhãn",
        4,
        title_size=17.0,
    )

    add_zone(s4_attn, 0.55, 1.22, 12.23, 3.70, fill=CANVAS, accent_top=TEAL, border=BORDER)
    add_image_fitted(s4_attn, FIG_DIR / "slide_fig_01b_attn_pool_msd.png", 0.65, 1.28, 12.03, 3.58)

    # Bottom Zone 1: Additive Attention Pooling
    add_zone(s4_attn, 0.55, 5.06, 3.88, 1.94, fill=SURFACE, accent_left=TEAL)
    add_text_runs(s4_attn, 0.71, 5.12, 3.56, 0.26, [
        ([("1. Cơ chế Additive Attention Pooling", {"size": 10.2, "bold": True, "color": TEAL})], {}),
    ])
    add_rect(s4_attn, 0.71, 5.42, 3.56, 0.56, fill=CANVAS, line=BORDER, lw=0.7)
    add_image_fitted(s4_attn, FIG_DIR / "eq_attn_pool.png", 0.76, 5.45, 3.46, 0.50)
    add_text_runs(s4_attn, 0.71, 6.04, 3.56, 0.90, [
        ([("Học trọng số \u03b1_i cho từng token thực (chặn [PAD]), tự động tập trung vào các từ khóa chủ đề rải rác khắp tweet (vd. #vanlife, Ariana grande, climate change) thay vì phụ thuộc duy nhất vào [CLS].",
           {"size": 8.6, "color": TEXT_DARK})], {"line_spacing": 1.14}),
    ])

    # Bottom Zone 2: Residual Hybrid Pooling + MSD
    add_zone(s4_attn, 4.73, 5.06, 3.88, 1.94, fill=SURFACE, accent_left=INK)
    add_text_runs(s4_attn, 4.89, 5.12, 3.56, 0.26, [
        ([("2. Gộp Phần dư & Multi-Sample Dropout", {"size": 10.2, "bold": True, "color": INK})], {}),
    ])
    add_rect(s4_attn, 4.89, 5.42, 3.56, 0.56, fill=CANVAS, line=BORDER, lw=0.7)
    add_image_fitted(s4_attn, FIG_DIR / "eq_hybrid_pool.png", 4.94, 5.45, 3.46, 0.50)
    add_text_runs(s4_attn, 4.89, 6.04, 3.56, 0.90, [
        ([("Giữ [CLS] làm trục ổn định, học tự động w_m, w_a (~199K tham số, <0.2% BERT). MSD chia sẻ 1 tầng Linear qua 5 mặt nạ (p=0.2) lúc train và chỉ chạy 1 lượt lúc suy luận (0 ms phụ trội).",
           {"size": 8.6, "color": TEXT_DARK})], {"line_spacing": 1.14}),
    ])

    # Bottom Zone 3: Empirical S2 -> S3 Results
    add_zone(s4_attn, 8.91, 5.06, 3.87, 1.94, fill=SURFACE, accent_left=EMERALD)
    add_text_runs(s4_attn, 9.07, 5.12, 3.56, 0.26, [
        ([("3. Hiệu quả Đo lường Thực tế (S2 \u2192 S3)", {"size": 10.2, "bold": True, "color": EMERALD})], {}),
    ])
    add_bullets(s4_attn, 9.07, 5.44, 3.56, 1.50, [
        ("Tweet 3+ nhãn (+3.65 pts):", "Nhảy từ 0.6735 (S2) lên 0.7100 ngay ở S3 (đạt đỉnh 0.7238 ở S5)."),
        ("Thu hồi +62 True Positives:", "TP tăng 1,843 \u2192 1,905, FN giảm 761 \u2192 699, Micro 2021 lên 0.7166."),
        ("Chống trôi dạt sớm:", "Hội tụ đỉnh ở Epoch 3, cắt suy giảm 2020\u21922021 từ -4.33 xuống -2.71 pts."),
    ], font_size=8.7, space_after=4)
    set_notes(s4_attn, "Trang chuyên sâu giải thích rõ kiến trúc Additive Attention Pooling (3 bước chiếu-chấm điểm-tổng hợp có mặt nạ), Residual Hybrid Fusion và Multi-Sample Dropout (S3) bị lược gọn ở bản trước.")

    # =========================================================================
    # SLIDE 5: CƠ CHẾ S4 & S5 + PROBABILITY SEPARATION INSIGHT
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_chrome(
        s4,
        "Phần 4 \u2022 Phân tách Xác suất & Ngưỡng (S4 \u2192 S5)",
        "Damped W-BCE Nâng Xác suất Lớp Hiếm 4\u00d7 (0.14 \u2192 0.55) Mà Không Rò Âm tính như ASL",
        5,
    )

    # Left column: 2 STIX equation blocks + compact insight
    add_zone(s4, 0.55, 1.24, 5.58, 2.74, fill=SURFACE, accent_left=TEAL)
    add_text_runs(s4, 0.72, 1.32, 5.26, 0.28, [
        ([("S4 \u2022 Damped Class-Balanced W-BCE (p = 0.5, max = 6.0)", {"size": 10.8, "bold": True, "color": TEAL})], {}),
    ])
    add_rect(s4, 0.72, 1.66, 5.26, 1.18, fill=CANVAS, line=BORDER, lw=0.7)
    add_image_fitted(s4, FIG_DIR / "eq_damped_wbce.png", 0.80, 1.72, 5.10, 1.06)
    add_bullets(s4, 0.72, 2.92, 5.26, 1.00, [
        ("Thu hẹp dải trọng số:", "Thay vì [2.07, 30.00] gây sốc gradient (Naive W-BCE), lũy thừa 0.5 nén về [1.44, 6.00] giúp học ổn định."),
        ("Biên quyết định sạch:", "Trên 6 lớp Tail, S4 đạt p_pos=0.547 nhưng p_neg chỉ 0.032 (ASL rò âm tính tới 0.132, cao gấp 4.1\u00d7)."),
    ], font_size=9.0, space_after=3)

    add_zone(s4, 0.55, 4.12, 5.58, 2.86, fill=SURFACE, accent_left=EMERALD)
    add_text_runs(s4, 0.72, 4.20, 5.26, 0.28, [
        ([("S5 \u2022 Empirical-Bayes Shrinkage Thresholding (k = 20)", {"size": 10.8, "bold": True, "color": EMERALD})], {}),
    ])
    add_rect(s4, 0.72, 4.54, 5.26, 0.70, fill=CANVAS, line=BORDER, lw=0.7)
    add_image_fitted(s4, FIG_DIR / "eq_shrinkage.png", 0.80, 4.58, 5.10, 0.62)
    add_booktabs_table(
        s4, 0.72, 5.34, 5.26, 1.52,
        ["Chủ đề (val_2020)", "n_c", "alpha_c", "Thô tau_pc", "Shrinkage"],
        [
            ["travel_&_adventure (hiếm)", "12", "0.375", "0.25", "0.5225"],
            ["fashion_&_style (hiếm nhất)", "15", "0.429", "0.30", "0.5343"],
            ["film_tv_&_video (phổ biến)", "100", "0.833", "0.75", "0.7200"],
        ],
        [2.05, 0.58, 0.75, 0.90, 0.98],
        font_size=8.4,
        highlight_rows={0: EMERALD_TINT, 1: EMERALD_TINT},
    )

    # Right column: Probability Separation Insight Chart
    add_zone(s4, 6.32, 1.24, 6.46, 5.74, fill=CANVAS, accent_top=INK, border=BORDER)
    add_image_fitted(s4, FIG_DIR / "slide_fig_02_prob_separation.png", 6.42, 1.36, 6.26, 4.72)
    add_rect(s4, 6.48, 6.18, 6.14, 0.66, fill=EMERALD_TINT, line=None)
    add_text_runs(s4, 6.60, 6.22, 5.90, 0.58, [
        ([("Insight Đo trực tiếp trên test_2021: ", {"size": 9.2, "bold": True, "color": EMERALD}),
          ("S0 bị Gradient âm ép xác suất Tail còn 0.140 (<0.50). Damped W-BCE (S4) nâng Tail lên 0.547 trong khi giữ nền âm cực sạch 0.032 (vs ASL 0.132).",
           {"size": 9.0, "color": INK})], {"line_spacing": 1.15}),
    ], valign=MSO_ANCHOR.MIDDLE)
    set_notes(s4, "Insight cốt lõi giải thích vì sao Damped W-BCE tốt hơn BCE và ASL: nâng được xác suất dương lớp hiếm lên 4 lần (0.140 -> 0.547) nhưng không đẩy xác suất mẫu âm lên cao như ASL (0.132).")

    # =========================================================================
    # SLIDE 6: 10 EPOCHS + EARLY STOPPING DYNAMICS
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_chrome(
        s5,
        "Phần 4 \u2022 Chiến lược Tối ưu & Dừng sớm",
        "Không Có Số Epoch Chung: Stock Head Cần Epoch 8/10, Trong khi Hybrid+MSD Đỉnh ở Epoch 3",
        6,
    )

    add_zone(s5, 0.55, 1.24, 8.20, 5.74, fill=CANVAS, accent_top=INK, border=BORDER)
    add_image_fitted(s5, FIG_DIR / "slide_fig_03_epochs.png", 0.66, 1.42, 7.98, 4.88)
    add_text_runs(s5, 0.66, 6.48, 7.98, 0.36, [
        ([("Hình 6.1: Validation BCE Loss & Validation Macro-F1 (Shrinkage) qua tối đa 10 Epochs (vòng tròn = checkpoint Early Stopping chọn).",
           {"size": 8.5, "italic": True, "color": TEXT_MUTED})], {"align": PP_ALIGN.CENTER}),
    ])

    epoch_insights = [
        ("01", "Tại sao Cắt 4 Epochs Gây Thất bại cho S0?", CORAL,
         "Do lr = 2e-5 quá nhỏ với lớp Linear mới, S0 mới đạt Val Macro 0.285 (ep 3) và 0.417 (ep 4), nhưng tiếp tục leo tới 0.547 tại Best Epoch 8/10 (+13.0 pts)."),
        ("02", "Hybrid + MSD Hội tụ Đỉnh Sớm ở Epoch 3/6", TEAL,
         "Cả S3, S4, Focal và ASL đều đạt cực đại F1 cân bằng trên Val ở ep 3 (S4: 0.6970), rồi giảm dần khi loss huấn luyện tụt 0.195 \u2192 0.085. Patience = 3 dừng đúng ep 6."),
        ("03", "Tín hiệu Nhiễu của Naive W-BCE (w = 30)", AMBER,
         "Phạt 30\u00d7 gây sốc gradient ngay ep 1 (loss huấn luyện = 0.993, Val BCE = 0.309), kéo dài tới ep 9/10 vẫn giữ Val BCE cao hơn S4 (0.168 vs 0.145)."),
    ]
    for i, (num, title, col, desc) in enumerate(epoch_insights):
        iy = 1.24 + i * 1.96
        add_zone(s5, 8.95, iy, 3.83, 1.82, fill=SURFACE, accent_left=col)
        add_rect(s5, 9.12, iy + 0.14, 0.38, 0.28, fill=col)
        add_text_runs(s5, 9.12, iy + 0.14, 0.38, 0.28, [
            ([(num, {"size": 9.5, "bold": True, "color": WHITE})], {"align": PP_ALIGN.CENTER}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s5, 9.58, iy + 0.12, 3.08, 0.36, [
            ([(title, {"size": 10.3, "bold": True, "color": INK})], {"line_spacing": 1.05}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s5, 9.12, iy + 0.54, 3.52, 1.18, [
            ([(desc, {"size": 9.1, "color": TEXT_DARK})], {"line_spacing": 1.18}),
        ])
    set_notes(s5, "Lý giải thực nghiệm vì sao dùng khung 10 epochs + Early Stopping: cùng một mô hình BERT nhưng thay đổi Head LR và Pooling làm điểm dừng tối ưu dịch từ epoch 8 (S0) xuống epoch 3 (S3/S4).")

    # =========================================================================
    # SLIDE 7: NGHỊCH LÝ IN-TIME VS OUT-OF-TIME (S0 -> S5 LADDER)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_chrome(
        s6,
        "Phần 5 \u2022 Khả năng Khái quát hóa Thời gian (S0 \u2192 S5)",
        "Nghịch lý 2020 vs. 2021: S1/S2 Thắng 2020 Nhưng S3\u2013S5 Giảm 60% Trôi dạt để Thắng 2021",
        7,
    )

    add_zone(s6, 0.55, 1.24, 8.10, 5.74, fill=CANVAS, accent_top=TEAL, border=BORDER)
    add_image_fitted(s6, FIG_DIR / "slide_fig_04_ladder.png", 0.66, 1.36, 7.88, 5.10)
    add_text_runs(s6, 0.66, 6.54, 7.88, 0.32, [
        ([("Hình 7.1: Thang cải tiến đơn biến S0 \u2192 S5 trên hai phân chia thời gian đối chiếu COLING 2022 & TF-IDF.",
           {"size": 8.5, "italic": True, "color": TEXT_MUTED})], {"align": PP_ALIGN.CENTER}),
    ])

    paradox_blocks = [
        ("Tại sao S1/S2 Tụt Sâu khi Sang 2021?", CORAL,
         "S1 & S2 đạt đỉnh trên test_2020 (0.750\u20130.753 Micro / 0.662 Macro) nhờ học sâu tới ep 6 bằng biểu diễn [CLS], nhưng bị rớt -4.33 đến -4.40 pts Micro sang test_2021 do bám sát từ khóa sự kiện 2020."),
        ("Tại sao S3\u2013S5 Ngược dòng trên test_2021?", TEAL,
         "ResidualHybridPooling + MSD K=5 (ep 3) + Damped W-BCE hoạt động như cơ chế điều chuẩn cấu trúc: tuy nhường ~1.4 pts trên 2020 nhưng cắt độ suy giảm xuống chỉ còn -1.74 pts (giảm 60% trôi dạt)."),
        ("Mức nhảy Chung cuộc S0@0.5 \u2192 S4 / S5", EMERALD,
         "\u2022 Micro 2021: 0.6705 \u2192 0.7186 (+4.81 pts)\n\u2022 Macro 2021: 0.3151 \u2192 0.5842 (+26.91 pts)\n\u2022 Tổng True Positives: 1,807 \u2192 1,910 (+103 TP)."),
    ]
    for i, (ptitle, pcol, pdesc) in enumerate(paradox_blocks):
        py = 1.24 + i * 1.96
        add_zone(s6, 8.85, py, 3.93, 1.82, fill=SURFACE, accent_left=pcol)
        add_text_runs(s6, 9.03, py + 0.14, 3.60, 0.32, [
            ([(ptitle, {"size": 10.5, "bold": True, "color": pcol})], {}),
        ])
        add_text_runs(s6, 9.03, py + 0.50, 3.60, 1.22, [
            ([(pdesc, {"size": 9.1, "color": TEXT_DARK})], {"line_spacing": 1.17}),
        ])
    set_notes(s6, "Phát hiện sâu: S1/S2 thực chất tối ưu rất tốt cho dữ liệu cùng phân phối 2020 nhưng bị sụt 4.4 điểm sang 2021; các cải tiến S3-S5 có chủ đích giảm overfitting theo thời gian nên thắng thuyết phục trên test_2021.")

    # =========================================================================
    # SLIDE 8: BẢNG TỔNG HỢP BOOKTABS & DEPLOYMENT TRADE-OFF
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_chrome(
        s7,
        "Phần 5 \u2022 Đánh giá Tổng thể & Khuyến nghị Triển khai",
        "BERT Dự án Vượt Mốc COLING 2022 (+6.36 Mi / +13.32 Ma) & Bền gấp 4\u00d7 TF-IDF",
        8,
    )

    tbl_headers = ["Mô hình / Cấu hình", "Ep", "test_2020 (Mi / Ma)", "test_2021 (Mi / Ma)", "\u0394 Micro", "2021 TP / FP / FN", "Chết"]
    tbl_rows = [
        ["Antypas et al. (2022) RoBERTa (0.5)", "\u2014", "0.6610 / 0.3420", "0.6380 / 0.3110", "-2.30", "\u2014", "\u2014"],
        ["Antypas et al. (2022) TimeLMs (Val)", "\u2014", "0.6780 / 0.5340", "0.6550 / 0.4510", "-2.30", "\u2014", "\u2014"],
        ["TF-IDF 100k + LR (Thô / +Cleaner)", "\u2014", "0.6890 / 0.5227", "0.6154 / 0.3997", "-7.36", "\u2014", "\u2014"],
        ["S0 @ 0.50 (Cố định mặc định)", "8/10", "0.6971 / 0.3709", "0.6705 / 0.3151", "-2.66", "\u2014", "6/19"],
        ["S0: Stock Head + BCE (\u03c4=0.30)", "8/10", "0.7185 / 0.5095", "0.6854 / 0.4623", "-3.31", "1,807 / 862 / 797", "1/19"],
        ["S1: + Custom Head & Diff LR", "6/9", "0.7503 / 0.6615", "0.7063 / 0.5786", "-4.40", "1,867 / 816 / 737", "0/19"],
        ["S2: + TweetTextCleaner", "6/9", "0.7527 / 0.6582", "0.7094 / 0.5692", "-4.33", "1,843 / 749 / 761", "0/19"],
        ["S3: + ResidualHybridPool + MSD", "3/6", "0.7437 / 0.6334", "0.7166 / 0.5674", "-2.71", "1,905 / 808 / 699", "0/19"],
        ["S4: + Damped W-BCE (Global 0.60)", "3/6", "0.7360 / 0.6470", "0.7186 / 0.5808", "-1.74", "1,882 / 752 / 722", "0/19"],
        ["S5: S4 + Shrinkage (k = 20)", "3/6", "0.7360 / 0.6489", "0.7140 / 0.5842", "-2.20", "1,910 / 836 / 694", "0/19"],
    ]
    add_booktabs_table(
        s7, 0.55, 1.24, 8.85, 5.74,
        tbl_headers, tbl_rows,
        [2.70, 0.52, 1.46, 1.46, 0.72, 1.44, 0.55],
        font_size=8.6,
        highlight_rows={8: TEAL_TINT, 9: EMERALD_TINT},
    )

    # Right Decision & Highlight Rail
    s7_cards = [
        ("+6.36 Mi / +13.32 Ma", "Vượt Mốc COLING 2022 (test_2021)", TEAL,
         "Dù bert-base-uncased chỉ pre-train trên văn bản phổ thông (không pre-train trên 58M tweet như TimeLMs), quy trình của dự án vẫn vượt mốc 2022 rất sâu."),
        ("Exact Match: 45.32%", "Kỷ lục Khớp Tuyệt đối 19 Nhãn (S4)", INK,
         "Tăng từ 34.07% (TF-IDF) và 40.56% (S0) lên 45.32% ở S4; nghĩa là gần 1/2 số tweet năm 2021 được dự đoán đúng 100% tập chủ đề."),
        ("Khuyến nghị Triển khai", "Chọn S4 hay S5 tùy Bài toán?", EMERALD,
         "\u2022 Cần Precision cao & ít báo giả (cảnh báo thương hiệu): chọn S4 Global (752 FP).\n\u2022 Cần độ phủ tối đa lớp hiếm (Social Listening): chọn S5 Shrinkage (1,910 TP, 0.5842 Macro)."),
    ]
    for i, (big, sub, col, desc) in enumerate(s7_cards):
        ky = 1.24 + i * 1.96
        add_zone(s7, 9.60, ky, 3.18, 1.82, fill=SURFACE, accent_top=col)
        add_text_runs(s7, 9.75, ky + 0.13, 2.90, 1.60, [
            ([(big, {"size": 15.0, "bold": True, "color": col})], {"space_after": 2}),
            ([(sub, {"size": 9.3, "bold": True, "color": INK})], {"space_after": 4}),
            ([(desc, {"size": 8.6, "color": TEXT_DARK})], {"line_spacing": 1.15}),
        ])
    set_notes(s7, "Bảng booktabs tối giản sạch mắt không vạch kẻ dọc; làm rõ hai điểm vận hành tối ưu S4 (ưu tiên Micro/EM) vs S5 (ưu tiên Macro/Recall).")

    # =========================================================================
    # SLIDE 9: ABLATION 5 HÀM LOSS & VAL->TEST OVERFITTING GAP
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_chrome(
        s8,
        "Phần 5 \u2022 Thực nghiệm Đối chứng (Kiểm chứng Quyết định Thiết kế)",
        "Hai Cạm bẫy Đã Kiểm chứng: Phạt w=30 Lệch Ngưỡng 0.80 & Ngưỡng Tự do Sụt -10.4 pts",
        9,
    )

    add_zone(s8, 0.55, 1.22, 12.23, 4.00, fill=CANVAS, accent_top=INK, border=BORDER)
    add_image_fitted(s8, FIG_DIR / "slide_fig_05_ablation.png", 0.66, 1.28, 12.01, 3.88)

    add_zone(s8, 0.55, 5.36, 5.98, 1.62, fill=SURFACE, accent_left=TEAL)
    add_text_runs(s8, 0.74, 5.44, 5.65, 0.28, [
        ([("Bài học 1: Damped W-BCE Cân bằng Vượt trội 4 Đối thủ trên S3", {"size": 10.4, "bold": True, "color": TEAL})], {}),
    ])
    add_bullets(s8, 0.74, 5.74, 5.65, 1.18, [
        ("Đứng đầu Macro-F1 cả 3 chế độ:", "0.5782 (@0.50), 0.5808 (Global) và 0.5842 (Shrinkage) với ngưỡng tự nhiên tau_g = 0.60."),
        ("Tránh bẫy cực đoan:", "Naive W-BCE (w=30) đẩy tau_g lên 0.80, làm FN tăng vọt lên 817 và tụt Shrinkage xuống 0.6995; Focal thiếu bảo vệ lớp hiếm (0.565)."),
    ], font_size=9.1, space_after=3)

    add_zone(s8, 6.80, 5.36, 5.98, 1.62, fill=SURFACE, accent_left=CORAL)
    add_text_runs(s8, 6.99, 5.44, 5.65, 0.28, [
        ([("Bài học 2: Lật tẩy Overfitting Ngưỡng Validation ở Cỡ mẫu N = 573", {"size": 10.4, "bold": True, "color": CORAL})], {}),
    ])
    add_bullets(s8, 6.99, 5.74, 5.65, 1.18, [
        ("Thắng giả trên Val, Thua thật trên Test:", "Per-Class Thô đạt 0.6773 trên val nhưng rơi thẳng -10.4 pts còn 0.5730 trên test_2021 (thua cả ngưỡng cố định 0.50!)."),
        ("Shrinkage k=20 sửa lỗi triệt để:", "Kéo ngưỡng các lớp n < 25 về tau_g=0.60 giúp đảo ngược kết quả và thắng cả Micro (+0.63) lẫn Macro (+1.12)."),
    ], font_size=9.1, space_after=3)
    set_notes(s8, "Biểu đồ đối chứng mới chỉ thẳng khoảng cách Val -> Test 2021 (-10.4 pts) để chứng minh thuyết phục tại sao Shrinkage là bắt buộc khi tập validation nhỏ.")

    # =========================================================================
    # SLIDE 10: ĐỘ ỔN ĐỊNH ĐA HẠT GIỐNG & CO CỤM SHRINKAGE
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_chrome(
        s9,
        "Phần 5 \u2022 Kiểm chứng Độ ổn định & Hiệu chuẩn Ngưỡng",
        "Kết quả Ổn định qua 3 Lần chạy Độc lập (\u03c3 \u2264 0.0066): Hiệu quả Không Do May mắn",
        10,
    )

    add_zone(s9, 0.55, 1.22, 12.23, 3.86, fill=CANVAS, accent_top=INK, border=BORDER)
    add_image_fitted(s9, FIG_DIR / "slide_fig_06_seeds_shrinkage.png", 0.66, 1.28, 12.01, 3.74)

    seed_headers = ["Hạt giống", "Ep", "test_2020 Global (Mi / Ma)", "test_2020 Shrink (Mi / Ma)", "test_2021 Global (Mi / Ma)", "test_2021 Shrink (Mi / Ma)"]
    seed_rows = [
        ["Seed 42", "3/6", "0.7360 / 0.6470", "0.7360 / 0.6489", "0.7186 / 0.5808", "0.7140 / 0.5842"],
        ["Seed 1337", "5/8", "0.7480 / 0.6567", "0.7338 / 0.6423", "0.7119 / 0.5825", "0.7031 / 0.5781"],
        ["Seed 2024", "3/6", "0.7343 / 0.6528", "0.7371 / 0.6557", "0.7046 / 0.5677", "0.7028 / 0.5705"],
        ["Mean \u00b1 Std", "\u2014", "0.7394\u00b10.0061 / 0.6522\u00b10.0040", "0.7356\u00b10.0014 / 0.6490\u00b10.0055", "0.7117\u00b10.0057 / 0.5770\u00b10.0066", "0.7066\u00b10.0052 / 0.5776\u00b10.0056"],
    ]
    add_booktabs_table(
        s9, 0.55, 5.20, 8.92, 1.78,
        seed_headers, seed_rows,
        [1.08, 0.52, 1.83, 1.83, 1.83, 1.83],
        font_size=8.3,
        highlight_rows={3: EMERALD_TINT},
    )

    add_zone(s9, 9.66, 5.20, 3.12, 1.78, fill=SURFACE, accent_left=EMERALD)
    add_text_runs(s9, 9.84, 5.28, 2.82, 1.62, [
        ([("Ý nghĩa Thống kê", {"size": 10.4, "bold": True, "color": EMERALD})], {"space_after": 4}),
        ([("\u2022 Mọi lần chạy đều vượt mốc COLING 2022 từ +5.0 đến +6.4 pts Micro và +12.0 đến +13.3 pts Macro.\n\u2022 Shrinkage siết độ lệch chuẩn test_2020 Micro xuống \u00b10.0014 (giảm 4.3\u00d7 dao động).",
           {"size": 8.7, "color": TEXT_DARK})], {"line_spacing": 1.17}),
    ])
    set_notes(s9, "Kết quả 3 seed độc lập chứng minh tính ổn định và lợi ích giảm phương sai của Shrinkage.")

    # =========================================================================
    # SLIDE 11: PHÂN TÍCH LỖI (1/3) - PARETO LỖI & CARDINALITY
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_chrome(
        s10,
        "Phần 5 \u2022 Phân tích Lỗi Đa chiều (1/4)",
        "Quy luật Pareto của Lỗi: Chỉ 2 Lớp (celebrity, diaries) Gây 38.5% Tổng FP Toàn tập",
        11,
    )

    add_zone(s10, 0.55, 1.22, 12.23, 4.00, fill=CANVAS, accent_top=CORAL, border=BORDER)
    add_image_fitted(s10, FIG_DIR / "slide_fig_07_error_pareto.png", 0.66, 1.28, 12.01, 3.88)

    s10_cols = [
        ("Tập trung Lỗi Cực độ (Pareto FP)", CORAL,
         "Trên toàn tập test_2021 (S5 có 836 FP), chỉ riêng celebrity (183 FP) và diaries (139 FP) đã chiếm 322/836 = 38.5% tổng dương tính giả! Cải thiện độ chính xác của hai lớp này là đòn bẩy lớn nhất cho giai đoạn mở rộng tiếp theo."),
        ("Triệt tiêu Rỗng & Tối ưu TP / FN", TEAL,
         "Tỷ lệ tweet dự đoán rỗng [] giảm từ 2.3% (38/1,679 ở S0) xuống 1.0% (16/1,679 ở S5). Tổng True Positives tăng đều từ 1,807 (S0) lên 1,910 (S5) và FN giảm kỷ lục về 694."),
        ("Bước nhảy Tweet Đa nhãn Phức tạp", EMERALD,
         "Tweet 1 nhãn đạt đỉnh 0.7663 ở S4 (+3.01 pts); tweet 3+ nhãn bùng nổ +5.12 pts (0.6726 \u2192 0.7238 ở S5), xác nhận ResidualHybridPooling + MSD + Shrinkage giải đúng bài toán đa chủ đề."),
    ]
    for i, (ct, ccol, cbody) in enumerate(s10_cols):
        cx = 0.55 + i * 4.18
        add_zone(s10, cx, 5.36, 3.88, 1.62, fill=SURFACE, accent_left=ccol)
        add_text_runs(s10, cx + 0.16, 5.44, 3.60, 0.28, [
            ([(ct, {"size": 10.2, "bold": True, "color": ccol})], {}),
        ])
        add_text_runs(s10, cx + 0.16, 5.74, 3.60, 1.18, [
            ([(cbody, {"size": 8.9, "color": TEXT_DARK})], {"line_spacing": 1.15}),
        ])
    set_notes(s10, "Insight Pareto mới trích xuất trực tiếp từ tệp dự đoán trên test_2021: chỉ 2 lớp celebrity và diaries tạo ra gần 38.5% tổng FP, định hướng rõ ưu tiên cho vòng cải tiến tiếp theo.")

    # =========================================================================
    # SLIDE 12: PHÂN TÍCH LỖI (2/4) - 19 CHỦ ĐỀ & GIẢI PHẪU TRÔI DẠT
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_chrome(
        s11,
        "Phần 5 \u2022 Phân tích Lỗi Đa chiều (2/4)",
        "Bản đồ 19 Chủ đề: Phục hồi +13\u201345 pts Đuôi dài & Giải phẫu Trôi dạt 2020 \u2192 2021",
        12,
    )

    add_zone(s11, 0.55, 1.22, 6.95, 5.76, fill=CANVAS, accent_top=TEAL, border=BORDER)
    add_image_fitted(s11, FIG_DIR / "slide_fig_08_per_class_recovery.png", 0.65, 1.30, 6.75, 5.60)

    # Top Right: Temporal Shift Anatomy Insight Box
    add_zone(s11, 7.70, 1.22, 5.08, 2.58, fill=SURFACE, accent_left=TEAL)
    add_text_runs(s11, 7.88, 1.30, 4.76, 0.30, [
        ([("Giải phẫu Trôi dạt Thời gian Từng Lớp (S5: 2020 \u2192 2021)", {"size": 10.8, "bold": True, "color": TEAL})], {}),
    ])
    add_bullets(s11, 7.88, 1.62, 4.76, 2.10, [
        ("5/19 chủ đề TĂNG F1 sang 2021:", "other_hobbies (+7.7), fitness_&_health (+6.8), relationships (+6.1), business (+5.6), arts (+5.1 pts)."),
        ("4 lớp Đầu bảng vững chắc (\u22650.70):", "sports (0.954), music (0.882), film_tv (0.714), news (0.703)."),
        ("Nguồn gốc sụt giảm Macro (0.649 \u2192 0.584):", "Tập trung ở dịch chuyển nội dung của news (-17.4 pts khi hết trọng tâm bầu cử 2020) & biến thiên mẫu test nhỏ (fashion, youth, travel)."),
    ], font_size=9.1, space_after=4)

    # Bottom Right: Confusion Pairs Booktabs Table
    add_text_runs(s11, 7.70, 3.92, 5.08, 0.30, [
        ([("Dịch chuyển Cặp Nhầm lẫn Phổ biến (S1 \u2192 S5 trên test_2021)", {"size": 10.5, "bold": True, "color": INK})], {}),
    ])
    add_booktabs_table(
        s11, 7.70, 4.24, 5.08, 2.74,
        ["Bỏ sót (True) \u2192 Đoán nhầm (FP)", "S1", "S5", "Bản chất Lỗi"],
        [
            ["celebrity \u2192 diaries", "25", "29", "Đời tư người nổi tiếng"],
            ["music \u2192 news_&_social", "18", "<9", "S2\u2013S5 đã tách sạch"],
            ["sports \u2192 diaries", "12", "<9", "S2\u2013S5 đã tách sạch"],
            ["film_tv \u2192 celebrity", "<11", "17", "Nhắc tên diễn viên"],
            ["news \u2192 celebrity", "<11", "14", "w_news=1.44 & \u03c4=0.49"],
            ["other_hobbies \u2192 diaries", "11", "9", "Ranh giới gom mờ (F1=0.29)"],
        ],
        [1.92, 0.45, 0.45, 2.26],
        font_size=8.4,
        highlight_rows={1: EMERALD_TINT, 2: EMERALD_TINT},
        left_align_cols={0, 3},
    )
    set_notes(s11, "Phát hiện quan trọng: không phải tất cả 19 lớp đều tụt điểm sang 2021 — thực tế có 5 lớp còn tăng điểm, và S2-S5 đã xóa sạch 2 cặp nhầm lẫn lớn music->news và sports->diaries.")

    # =========================================================================
    # SLIDE 13: BẰNG CHỨNG THỰC TẾ (1/2) - PROBABILITY TRAJECTORY S0 -> S5
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_chrome(
        s12,
        "Phần 5 \u2022 Bằng chứng Thực tế test_2021 (3/4)",
        "Bằng chứng Thực tế (1/2): Nhìn Thấy Rõ Bước Nhảy Xác suất Qua Từng Cải tiến (S0 \u2192 S5)",
        13,
        title_size=16.5,
    )

    s13_rows = [
        (
            "S0 \u2192 S1", EMERALD,
            "Idx 48 \u2022 Giải cứu Lớp hiếm (Head LR 25\u00d7)",
            "True: [diaries, travel]",
            [([("\"{{USERNAME}} knows how to celebrate Labor Day... ", {"size": 8.2, "color": TEXT_DARK}),
               ("#offroad #vanlife #overland #adventure", {"size": 8.2, "bold": True, "color": EMERALD}),
               (" {{URL}}\"", {"size": 8.2, "color": TEXT_DARK})], {"line_spacing": 1.15})],
            "S0: [diaries] (Bỏ sót travel: p=0.07)  \u2192  S1\u2013S5: [diaries, travel] (ĐÚNG 100%, p=0.93\u20130.96)",
            "slide_fig_09a_idx48.png",
        ),
        (
            "S1 \u2192 S2", TEAL,
            "Idx 141 \u2022 Khử Báo giả bằng Cleaner",
            "True: [sports]",
            [
                ([("Gốc: ", {"size": 7.9, "bold": True, "color": TEXT_MUTED}),
                  ("\"Same eagles every year. Nick Foles wya?? ", {"size": 7.9, "color": TEXT_DARK}),
                  ("{@Philadelphia Eagles@} {@Nick Foles@}", {"size": 7.9, "bold": True, "color": CORAL}),
                  ("\"", {"size": 7.9, "color": TEXT_DARK})], {"space_after": 2, "line_spacing": 1.08}),
                ([("Sau Cleaner: ", {"size": 7.9, "bold": True, "color": EMERALD}),
                  ("\"Same eagles every year. Nick Foles wya? ", {"size": 7.9, "color": TEXT_DARK}),
                  ("@ Philadelphia Eagles @ Nick Foles", {"size": 7.9, "bold": True, "color": EMERALD}),
                  ("\"", {"size": 7.9, "color": TEXT_DARK})], {"line_spacing": 1.08}),
            ],
            "S1: [celebrity, sports] (FP celebrity 0.54)  \u2192  S2\u2013S5: [sports] (ĐÚNG 100%, cắt về 0.07\u20130.16)",
            "slide_fig_09b_idx141.png",
        ),
        (
            "S2 \u2192 S3 \u2192 S5", INK,
            "Idx 150 \u2022 Phục hồi Đa nhãn Phức tạp",
            "True: [celeb, music, news]",
            [([("\"Ariana grande", {"size": 8.2, "bold": True, "color": EMERALD}),
               (" really said 'vote him tf out'... ", {"size": 8.2, "color": TEXT_DARK}),
               ("#BidenHarris #VOTEBIDEN @ Joe Biden", {"size": 8.2, "bold": True, "color": TEAL}),
               ("\"", {"size": 8.2, "color": TEXT_DARK})], {"line_spacing": 1.15})],
            "S2: [celeb, news] (Mất music 0.04)  \u2192  S3: +music (0.50)  \u2192  S5: ĐÚNG 3/3 (\u03c4_news=0.49)",
            "slide_fig_09c_idx150.png",
        ),
        (
            "S0 \u2192 S3 \u2192 S4", TEAL,
            "Idx 159 \u2022 Bắt Chủ đề Phụ bằng Attention",
            "True: [news, science]",
            [([("\"Half the world is on fire. The other half is flooding. @ GOP still doesn't believe in ", {"size": 8.2, "color": TEXT_DARK}),
               ("climate change.", {"size": 8.2, "bold": True, "color": EMERALD}),
               ("\"", {"size": 8.2, "color": TEXT_DARK})], {"line_spacing": 1.15})],
            "S2: [news] (Mất science 0.25)  \u2192  S3: +science (0.71)  \u2192  S4/S5: ĐÚNG 100% (0.96)",
            "slide_fig_09d_idx159.png",
        ),
    ]
    for ri, (badge, col, title, tlabel, tweet_spec, verdict, img_name) in enumerate(s13_rows):
        ry = 1.22 + ri * 1.47
        add_zone(s12, 0.55, ry, 6.18, 1.35, fill=SURFACE, accent_left=col)
        add_rect(s12, 0.71, ry + 0.07, 1.08, 0.23, fill=col)
        add_text_runs(s12, 0.71, ry + 0.07, 1.08, 0.23, [
            ([(badge, {"size": 7.6, "bold": True, "color": WHITE})], {"align": PP_ALIGN.CENTER}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s12, 1.86, ry + 0.06, 2.95, 0.25, [
            ([(title, {"size": 9.3, "bold": True, "color": INK})], {}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s12, 4.82, ry + 0.06, 1.80, 0.25, [
            ([(tlabel, {"size": 7.8, "bold": True, "color": col})], {"align": PP_ALIGN.RIGHT}),
        ], valign=MSO_ANCHOR.MIDDLE)

        add_rect(s12, 0.71, ry + 0.34, 5.90, 0.64, fill=SURFACE_ALT, line=BORDER, lw=0.65)
        add_text_runs(s12, 0.80, ry + 0.36, 5.72, 0.60, tweet_spec, valign=MSO_ANCHOR.MIDDLE)

        add_text_runs(s12, 0.71, ry + 1.03, 5.90, 0.25, [
            ([(verdict, {"size": 8.0, "bold": True, "color": col})], {}),
        ], valign=MSO_ANCHOR.MIDDLE)

        add_zone(s12, 6.88, ry, 5.90, 1.35, fill=CANVAS, border=BORDER)
        add_image_fitted(s12, FIG_DIR / img_name, 6.92, ry + 0.04, 5.82, 1.27)

    set_notes(s12, "Bằng chứng trực quan phần 1: ghép trực tiếp văn bản tweet gốc/sau cleaner bên trái với biểu đồ cột xác suất qua từng bước S0->S5 kèm ngưỡng quyết định nét đứt bên phải.")

    # =========================================================================
    # SLIDE 14: BẰNG CHỨNG THỰC TẾ (2/2) - RỖNG [], S4 VS S5 & CA LỖI KHÓ
    # =========================================================================
    s13_cases = prs.slides.add_slide(blank)
    add_chrome(
        s13_cases,
        "Phần 5 \u2022 Bằng chứng Thực tế test_2021 (4/4)",
        "Bằng chứng Thực tế (2/2): Giải cứu Rỗng [], Đánh đổi S4 vs S5 & 2 Ca Lỗi Khó Còn Sót",
        14,
        title_size=16.8,
    )

    s14_cards = [
        (
            "S0 \u2192 S5", EMERALD,
            "Idx 172 \u2022 Giải cứu Rỗng [] & Cắt FP",
            "True: [arts, learning]",
            [([("\"The power of ", {"size": 7.9, "color": TEXT_DARK}),
               ("#storytelling", {"size": 7.9, "bold": True, "color": EMERALD}),
               (" (the ", {"size": 7.9, "color": TEXT_DARK}),
               ("#mythological", {"size": 7.9, "bold": True, "color": EMERALD}),
               (" structure) http link via @user ", {"size": 7.9, "color": TEXT_DARK}),
               ("#Joseph Campbell", {"size": 7.9, "bold": True, "color": TEAL}),
               ("\"", {"size": 7.9, "color": TEXT_DARK})], {"line_spacing": 1.12})],
            "slide_fig_10a_idx172.png",
        ),
        (
            "S4 vs S5", TEAL,
            "Idx 44 \u2022 Đánh đổi S4 Precision vs S5 Recall",
            "True: [film_tv]",
            [([("\"...special ", {"size": 7.9, "color": TEXT_DARK}),
               ("#UNBOXING", {"size": 7.9, "bold": True, "color": TEAL}),
               (" on Thursday with ", {"size": 7.9, "color": TEXT_DARK}),
               ("@user", {"size": 7.9, "bold": True, "color": AMBER}),
               (" ! ... ", {"size": 7.9, "color": TEXT_DARK}),
               ("#Small You Tuber Army", {"size": 7.9, "bold": True, "color": EMERALD}),
               ("\"", {"size": 7.9, "color": TEXT_DARK})], {"line_spacing": 1.12})],
            "slide_fig_10b_idx44.png",
        ),
        (
            "Trần Bayes", CORAL,
            "Idx 8 \u2022 Mất Ngữ cảnh vì Ẩn {{URL}}",
            "True: [news, hobbies]",
            [([("\"I just earned the ", {"size": 7.9, "color": TEXT_DARK}),
               ("God Save the Queen (Level 7) badge", {"size": 7.9, "bold": True, "color": CORAL}),
               (" on {{USERNAME}} ! ", {"size": 7.9, "color": TEXT_DARK}),
               ("{{URL}}", {"size": 7.9, "bold": True, "color": INK}),
               ("\"", {"size": 7.9, "color": TEXT_DARK})], {"line_spacing": 1.12})],
            "slide_fig_10c_idx8.png",
        ),
        (
            "Miền Từ vựng", CORAL,
            "Idx 11 \u2022 Viết tắt Chưa gặp (#HTGAWM)",
            "True: [celeb, film_tv]",
            [([("\"Babyyyyyyy y'all better call ", {"size": 7.9, "color": TEXT_DARK}),
               ("{@Viola Davis@}", {"size": 7.9, "bold": True, "color": TEAL}),
               (" the ", {"size": 7.9, "color": TEXT_DARK}),
               ("queen", {"size": 7.9, "bold": True, "color": CORAL}),
               ("... ", {"size": 7.9, "color": TEXT_DARK}),
               ("#HTGAWM #Power Ghost", {"size": 7.9, "bold": True, "color": INK}),
               ("\"", {"size": 7.9, "color": TEXT_DARK})], {"line_spacing": 1.12})],
            "slide_fig_10d_idx11.png",
        ),
    ]
    for ci, (badge, col, ctitle, tlabel, qspec, img_name) in enumerate(s14_cards):
        row_i, col_i = divmod(ci, 2)
        qx = 0.55 + col_i * 6.21
        qy = 1.22 + row_i * 2.46
        add_zone(s13_cases, qx, qy, 6.02, 2.34, fill=SURFACE, accent_left=col)
        add_rect(s13_cases, qx + 0.14, qy + 0.07, 0.90, 0.22, fill=col)
        add_text_runs(s13_cases, qx + 0.14, qy + 0.07, 0.90, 0.22, [
            ([(badge, {"size": 7.5, "bold": True, "color": WHITE})], {"align": PP_ALIGN.CENTER}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s13_cases, qx + 1.10, qy + 0.06, 3.22, 0.24, [
            ([(ctitle, {"size": 9.3, "bold": True, "color": INK})], {}),
        ], valign=MSO_ANCHOR.MIDDLE)
        add_text_runs(s13_cases, qx + 4.30, qy + 0.06, 1.58, 0.24, [
            ([(tlabel, {"size": 7.8, "bold": True, "color": col})], {"align": PP_ALIGN.RIGHT}),
        ], valign=MSO_ANCHOR.MIDDLE)

        add_rect(s13_cases, qx + 0.14, qy + 0.33, 5.74, 0.45, fill=SURFACE_ALT, line=BORDER, lw=0.6)
        add_text_runs(s13_cases, qx + 0.22, qy + 0.35, 5.58, 0.41, qspec, valign=MSO_ANCHOR.MIDDLE)

        add_rect(s13_cases, qx + 0.14, qy + 0.82, 5.74, 1.44, fill=CANVAS, line=BORDER, lw=0.6)
        add_image_fitted(s13_cases, FIG_DIR / img_name, qx + 0.17, qy + 0.84, 5.68, 1.40)

    s14_synth = [
        ("1. Cơ chế Thực nghiệm Đã Xác minh", EMERALD,
         "Head LR 25\u00d7 cứu lớp hiếm (Idx 48, 172); Cleaner bỏ nhiễu thẻ (Idx 141); Attention+MSD gom nhãn phụ (Idx 150, 159)."),
        ("2. Căn cứ Chọn S4 hay S5 Khi Triển khai", TEAL,
         "Idx 44 cho thấy S4 (\u03c4=0.60) sạch FP; Idx 150 cho thấy S5 (\u03c4_news=0.49) tăng Recall \u2192 chọn theo KPI báo giả vs độ phủ."),
        ("3. Hai Giới hạn Cần Nâng cấp Giai đoạn Sau", CORAL,
         "Idx 8 chứng minh trần Bayes khi mất ảnh/{{URL}}; Idx 11 chỉ rõ khoảng cách viết tắt #HTGAWM của bert-base-uncased."),
    ]
    for si, (stitle, scol, sbody) in enumerate(s14_synth):
        sx = 0.55 + si * 4.14
        add_zone(s13_cases, sx, 6.16, 3.94, 0.84, fill=SURFACE, accent_left=scol)
        add_text_runs(s13_cases, sx + 0.14, 6.21, 3.68, 0.74, [
            ([(stitle, {"size": 8.9, "bold": True, "color": scol})], {"space_after": 2}),
            ([(sbody, {"size": 8.0, "color": TEXT_DARK})], {"line_spacing": 1.12}),
        ])
    set_notes(s13_cases, "Bằng chứng trực quan phần 2: cho thấy trực tiếp cách S5 cắt FP film_tv (Idx 172), sự đánh đổi S4 vs S5 (Idx 44), và 2 giới hạn gốc còn sót (Idx 8, Idx 11).")

    # =========================================================================
    # SLIDE 15: HẠN CHẾ -> HƯỚNG PHÁT TRIỂN & KẾT LUẬN DỰ ÁN
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    add_chrome(
        s13,
        "Phần 5 \u2022 Tổng kết Dự án & Hướng Phát triển Tiếp theo",
        "Từ Phân tích Lỗi đến Lộ trình Nâng cấp & 3 Kết luận Cốt lõi của Dự án",
        15,
    )

    # Left: Structured Diagnostic-to-Action Table + Honest Caveats
    add_text_runs(s13, 0.55, 1.24, 6.15, 0.34, [
        ([("Liên kết Trực tiếp: Hạn chế Đã Đo \u2192 Hướng Cải tiến Tiếp theo", {"size": 11.8, "bold": True, "color": INK})], {}),
    ])
    add_booktabs_table(
        s13, 0.55, 1.62, 6.15, 3.65,
        ["Giới hạn Đo lường Hiện tại", "Hướng Nâng cấp Giai đoạn Tiếp theo"],
        [
            ["Khoảng cách miền bert-base-uncased\n(Suy giảm -1.74 \u2192 -2.20 pts sang 2021;\nchưa hiểu viết tắt như #HTGAWM)",
             "Chuyển sang Domain Backbone khóa thời gian\n(twitter-roberta-dec2020, giữ nguyên\nS1\u2013S5, chống rò rỉ dữ liệu 2021)."],
            ["Pareto 38.5% tổng FP rơi vào\ncelebrity (183) + diaries (139);\nnhầm lẫn với film/news.",
             "Bổ sung nhánh Label Co-occurrence Graph\n/ Asym-Margin nhẹ cho cặp hay đi kèm\nvà lớp mơ hồ other_hobbies (F1=0.29)."],
            ["Tập validation_2020 nhỏ (N=573)\ntạo phương sai ngưỡng ở lớp <15 mẫu;\nS5 đánh đổi -0.46 Micro để tăng Macro.",
             "Áp dụng 5-Fold Out-of-Fold Calibration\nđể mở rộng mẫu ước lượng Shrinkage\nlên 4,585 mẫu mà không rò rỉ Test."],
        ],
        [2.95, 3.20],
        font_size=8.8,
        highlight_rows={},
        left_align_cols={0, 1},
    )

    add_zone(s13, 0.55, 5.44, 6.15, 1.54, fill=SURFACE, accent_left=CORAL)
    add_text_runs(s13, 0.74, 5.52, 5.82, 1.38, [
        ([("Giới hạn Cố hữu của Dữ liệu Nguồn (Ngoài Phạm vi Mô hình)", {"size": 10.2, "bold": True, "color": CORAL})], {"space_after": 4}),
        ([("\u2022 Bộ dữ liệu đã ẩn danh {{URL}} và lược bỏ ảnh/video đính kèm nên các tweet quá ngắn dựa vào liên kết (như Idx 8 'Level 7 badge') hoặc ranh giới chủ quan (sports vs news) là trần Bayes tự nhiên của văn bản đơn thuần.",
           {"size": 9.0, "color": TEXT_DARK})], {"line_spacing": 1.18}),
    ])

    # Right: Sky Blue & White Clouds Executive Synthesis Panel
    s13.shapes.add_picture(str(FIG_DIR / "sky_panel_bg.png"), Inches(6.92), Inches(1.24), width=Inches(5.86), height=Inches(5.74))
    add_rect(s13, 6.92, 1.24, 5.86, 5.74, fill=None, line=BORDER, lw=0.85)
    add_rect(s13, 6.92, 1.24, 5.86, 0.06, fill=TEAL_BRIGHT, line=None)

    add_text_runs(s13, 7.20, 1.42, 5.30, 0.40, [
        ([("TỔNG KẾT THÀNH TỰU DỰ ÁN", {"size": 14.5, "bold": True, "color": WHITE})], {}),
    ])

    finals = [
        ("01", "Giải pháp BERT Gọn nhẹ Vượt Mốc COLING 2022",
         "Micro-F1 0.7186 (S4, EM 45.32%) & Macro-F1 0.5842 (S5, TP=1,910) trên test_2021; vượt mốc Antypas et al. (2022) +6.36 Mi / +13.32 Ma."),
        ("02", "Vượt Trội TF-IDF & Bền bỉ Trước Trôi dạt Thời gian",
         "Vượt TF-IDF +10.32 Mi / +18.11 Ma ở S4 và giữ mức suy giảm 2020\u21922021 chỉ -1.74 pts (bền gấp >4\u00d7 mô hình từ vựng)."),
        ("03", "Đáp ứng Bài toán Thực tế & Sẵn sàng Triển khai",
         "0/19 lớp chết, +5.12 pts trên tweet 3+ nhãn, ổn định qua 3 lần chạy (\u03c3 \u2264 0.0066); chọn linh hoạt S4 (Precision) hoặc S5 (Recall)."),
    ]
    for i, (num, ftitle, fdesc) in enumerate(finals):
        fy = 1.94 + i * 1.30
        add_rect(s13, 7.20, fy, 5.30, 1.15, fill=CANVAS, line=BORDER, lw=0.75)
        add_rect(s13, 7.20, fy, 0.055, 1.15, fill=TEAL if i == 0 else (TEAL_BRIGHT if i == 1 else EMERALD))
        add_text_runs(s13, 7.36, fy + 0.12, 0.42, 0.40, [
            ([(num, {"size": 13.0, "bold": True, "color": TEAL if i != 2 else EMERALD})], {}),
        ])
        add_text_runs(s13, 7.82, fy + 0.10, 4.54, 0.98, [
            ([(ftitle, {"size": 10.6, "bold": True, "color": INK})], {"space_after": 3}),
            ([(fdesc, {"size": 8.9, "color": TEXT_DARK})], {"line_spacing": 1.15}),
        ])

    add_rect(s13, 7.20, 6.08, 5.30, 0.66, fill=INK, line=None, radius=0.14)
    add_text_runs(s13, 7.30, 6.08, 5.10, 0.66, [
        ([("Cảm ơn Thầy/Cô & Các bạn đã lắng nghe!  \u2022  Q&A", {"size": 12.0, "bold": True, "color": WHITE})], {"align": PP_ALIGN.CENTER}),
    ], valign=MSO_ANCHOR.MIDDLE)

    set_notes(s13, "Trang kết thúc: liên kết trực tiếp từng hạn chế đo được ở giai đoạn hiện tại sang hướng nâng cấp khả thi, đồng thời chốt 3 kết luận định lượng cốt lõi của dự án.")

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    saved_path = OUT_PPTX
    try:
        prs.save(str(saved_path))
    except PermissionError:
        saved_path = PRES_DIR / "BERT_Twitter_Topic_Modeling_Evaluation_v4.pptx"
        prs.save(str(saved_path))
    print(f"SAVED_DECK={saved_path}")
    print(f"Successfully generated upgraded 15-slide deck: {saved_path}")
    for dst in (OUT_PPTX, PRES_DIR / "BERT_Twitter_Topic_Modeling_Evaluation_v2.pptx", OUT_PPTX_PRIMARY):
        if dst == saved_path:
            continue
        try:
            shutil.copyfile(saved_path, dst)
            print(f"Also synced file: {dst}")
        except PermissionError:
            print(f"Skipped overwriting locked file (open in viewer): {dst}")


if __name__ == "__main__":
    build_deck()
