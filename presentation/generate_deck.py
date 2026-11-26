"""
Script to generate the Executive & Technical Kick-off Slide Deck for:
Vietnamese Social Listening NLP Engine (Sentiment & Topic Classification)
Using python-pptx (16:9 Widescreen)
"""

import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

def create_deck(output_path="presentation/Vietnamese_Social_Listening_Overview.pptx"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Color Palette Definitions
    COLOR_BG_DARK = RGBColor(15, 23, 42)      # Slate 900
    COLOR_BG_LIGHT = RGBColor(248, 250, 252)  # Slate 50
    COLOR_CARD_BG = RGBColor(255, 255, 255)   # White
    COLOR_CARD_MUTED = RGBColor(241, 245, 249)# Slate 100
    COLOR_BORDER = RGBColor(203, 213, 225)    # Slate 300
    
    COLOR_PRIMARY = RGBColor(29, 78, 216)     # Blue 700
    COLOR_PRIMARY_LIGHT = RGBColor(239, 246, 255) # Blue 50
    COLOR_SECONDARY = RGBColor(13, 148, 136)  # Teal 600
    COLOR_ACCENT = RGBColor(99, 102, 241)     # Indigo 500
    
    COLOR_TEXT_DARK = RGBColor(15, 23, 42)    # Slate 900
    COLOR_TEXT_MUTED = RGBColor(71, 85, 105)  # Slate 600
    COLOR_TEXT_LIGHT = RGBColor(248, 250, 252)# Slate 50
    COLOR_TEXT_DIM = RGBColor(148, 163, 184)  # Slate 400

    COLOR_SUCCESS = RGBColor(16, 185, 129)    # Emerald 500
    COLOR_WARNING = RGBColor(245, 158, 11)    # Amber 500
    COLOR_DANGER = RGBColor(239, 68, 68)      # Red 500

    blank_layout = prs.slide_layouts[6]

    def set_slide_background(slide, color):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height)
        bg.fill.solid()
        bg.fill.fore_color.rgb = color
        bg.line.fill.background()
        return bg

    def add_header(slide, tracker_text, title_text, dark_mode=False):
        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.7), Inches(1.1))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0
        
        p0 = tf.paragraphs[0]
        p0.text = tracker_text.upper()
        p0.font.size = Pt(10)
        p0.font.bold = True
        p0.font.name = "Segoe UI"
        p0.font.color.rgb = COLOR_SECONDARY if dark_mode else COLOR_PRIMARY
        p0.space_after = Pt(3)

        p1 = tf.add_paragraph()
        p1.text = title_text
        p1.font.size = Pt(22)
        p1.font.bold = True
        p1.font.name = "Segoe UI"
        p1.font.color.rgb = COLOR_TEXT_LIGHT if dark_mode else COLOR_TEXT_DARK

    def add_card(slide, left, top, width, height, bg_color=COLOR_CARD_BG, border_color=COLOR_BORDER):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = bg_color
        if border_color:
            card.line.color.rgb = border_color
            card.line.width = Pt(1)
        else:
            card.line.fill.background()
        return card

    # =========================================================================
    # SLIDE 1: COVER SLIDE (Dark Theme)
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_background(s1, COLOR_BG_DARK)
    
    # Accent badge
    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.2), Inches(3.8), Inches(0.4))
    badge.fill.solid()
    badge.fill.fore_color.rgb = RGBColor(30, 41, 59)
    badge.line.color.rgb = COLOR_SECONDARY
    badge.line.width = Pt(1)
    tf_b = badge.text_frame
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_b = tf_b.paragraphs[0]
    p_b.text = "VIETNAMESE SOCIAL LISTENING NLP ENGINE"
    p_b.font.size = Pt(9.5)
    p_b.font.bold = True
    p_b.font.color.rgb = COLOR_SECONDARY
    p_b.alignment = PP_ALIGN.CENTER

    # Main Title
    tb1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.7), Inches(3.2))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    
    p = tf1.paragraphs[0]
    p.text = "BÁO CÁO KỸ THUẬT TỔNG QUAN\n& KẾ HOẠCH TRIỂN KHAI"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.name = "Segoe UI"
    p.font.color.rgb = COLOR_TEXT_LIGHT
    p.space_after = Pt(14)

    p2 = tf1.add_paragraph()
    p2.text = "Brand-Conditioned Sentiment Analysis & Single-Label Topic Classification"
    p2.font.size = Pt(20)
    p2.font.name = "Segoe UI"
    p2.font.color.rgb = RGBColor(147, 197, 253) # Light Blue
    p2.space_after = Pt(20)

    # Overview highlights box
    tb_meta = s1.shapes.add_textbox(Inches(0.8), Inches(5.4), Inches(11.7), Inches(1.2))
    tf_m = tb_meta.text_frame
    tf_m.word_wrap = True
    pm = tf_m.paragraphs[0]
    pm.text = "PHẠM VI BÁO CÁO: KHỞI ĐỘNG DỰ ÁN & THIẾT KẾ KIẾN TRÚC HỆ THỐNG"
    pm.font.size = Pt(11)
    pm.font.bold = True
    pm.font.color.rgb = COLOR_SECONDARY
    
    pm2 = tf_m.add_paragraph()
    pm2.text = "• Trọng tâm: Định nghĩa bài toán, Chuẩn hóa tiền xử lý bảo toàn (Conservative), Thiết kế kiến trúc Encoders/MTL và Lộ trình 8 thí nghiệm.\n• Phiên bản: Dự thảo quy chuẩn kỹ thuật (Pre-experiment Kick-off) – Tập trung hoàn toàn vào phương pháp luận và kế hoạch thực thi."
    pm2.font.size = Pt(12)
    pm2.font.color.rgb = COLOR_TEXT_DIM

    # =========================================================================
    # SLIDE 2: MỤC TIÊU & TỔNG QUAN 2 TASK CỐT LÕI (Light Theme)
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    set_slide_background(s2, COLOR_BG_LIGHT)
    add_header(s2, "1. Executive Summary & Problem Scope", "Mục Tiêu Xây Dựng NLP Engine Cho Social Listening")

    # Card Task 1
    add_card(s2, Inches(0.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_c1 = s2.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.1), Inches(4.5))
    t1 = tb_c1.text_frame
    t1.word_wrap = True
    
    p = t1.paragraphs[0]
    p.text = "TASK 1: BRAND-CONDITIONED SENTIMENT"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(12)

    bullets1 = [
        ("Đơn vị dự đoán:", "Cặp (comment_id, brand)"),
        ("Số lượng nhãn:", "3 lớp phân cực độc lập: 0 (Tiêu cực), 1 (Tích cực), 2 (Trung lập)"),
        ("Đặc trưng bài toán:", "Target-dependent sentiment – Một bình luận có thể nhắc tới nhiều thương hiệu với thái độ hoàn toàn trái ngược nhau."),
        ("Đầu vào mô hình:", "Brand + Target (+ Context khi có)"),
        ("Hàm kích hoạt & Loss:", "3 logits + Softmax + Cross Entropy"),
        ("Chỉ số trọng tâm:", "Macro-F1 (tính bình quân trên 3 lớp cảm xúc)")
    ]
    for b_title, b_desc in bullets1:
        pb = t1.add_paragraph()
        pb.text = f"• {b_title} "
        pb.font.bold = True
        pb.font.size = Pt(12.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = b_desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Card Task 2
    add_card(s2, Inches(6.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_c2 = s2.shapes.add_textbox(Inches(7.1), Inches(2.0), Inches(5.1), Inches(4.5))
    t2 = tb_c2.text_frame
    t2.word_wrap = True

    p = t2.paragraphs[0]
    p.text = "TASK 2: SINGLE-LABEL TOPIC CLASSIFICATION"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(12)

    bullets2 = [
        ("Đơn vị dự đoán:", "Định danh comment_id (Cấp bình luận duy nhất)"),
        ("Số lượng nhãn:", "13 chủ đề chuyên biệt ngành xe (T01 – T13)"),
        ("Đặc trưng bài toán:", "Single-label Multi-class – Mỗi bình luận chỉ chọn duy nhất 1 chủ đề nòng cốt chi phối."),
        ("Đầu vào mô hình:", "Target (+ Context khi có) – Không phụ thuộc Brand"),
        ("Hàm kích hoạt & Loss:", "13 logits + Softmax + Cross Entropy"),
        ("Chỉ số trọng tâm:", "Macro-F1 (trung bình F1 của toàn bộ 13 chủ đề)")
    ]
    for b_title, b_desc in bullets2:
        pb = t2.add_paragraph()
        pb.text = f"• {b_title} "
        pb.font.bold = True
        pb.font.size = Pt(12.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = b_desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # =========================================================================
    # SLIDE 3: CẤU TRÚC DỮ LIỆU & CHỐNG RÒ RỈ (Data Design & Leakage Control)
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    set_slide_background(s3, COLOR_BG_LIGHT)
    add_header(s3, "2. Problem Formulation & Data Architecture", "Cấu Trúc Dữ Liệu Hai Cấp & Cơ Chế Group Split Chống Leakage")

    # Card Left: Data Structure
    add_card(s3, Inches(0.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_s3l = s3.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.1), Inches(4.5))
    ts3l = tb_s3l.text_frame
    ts3l.word_wrap = True

    p = ts3l.paragraphs[0]
    p.text = "CẤU TRÚC DỮ LIỆU LOGIC 2 CẤP"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(10)

    s3_left_items = [
        ("Cấp độ Comment (comment_id):", "Chứa metadata hội thoại (thread_id), nội dung phân tách (info -> target, context) và nhãn Chủ đề chính (topic: T01–T13)."),
        ("Cấp độ Comment-Brand:", "Chứa các thương hiệu được đề cập (brand) và sắc thái phân cực tương ứng (sentiment: 0/1/2)."),
        ("Nguyên tắc Deduplicate Topic:", "Bình luận nhắc tới N thương hiệu sẽ sinh ra N dòng Sentiment, nhưng chỉ tương ứng DUY NHẤT 1 nhãn Topic."),
        ("Quy định huấn luyện:", "Tuyệt đối không nhân bản (replicate) bản ghi bình luận khi huấn luyện mô hình Topic để tránh làm sai lệch phân phối tần suất lớp.")
    ]
    for title, desc in s3_left_items:
        pb = ts3l.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Card Right: Anti-Leakage
    add_card(s3, Inches(6.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_s3r = s3.shapes.add_textbox(Inches(7.1), Inches(2.0), Inches(5.1), Inches(4.5))
    ts3r = tb_s3r.text_frame
    ts3r.word_wrap = True

    p = ts3r.paragraphs[0]
    p.text = "CHIẾN LƯỢC CHỐNG RÒ RỈ DỮ LIỆU (LEAKAGE)"
    p.font.size = Pt(15)
    p.font.bold = True
    p.font.color.rgb = COLOR_DANGER
    p.space_after = Pt(10)

    s3_right_items = [
        ("Rủi ro Thread Leakage:", "Trong Social Listening, các bình luận trong cùng một bài post/thread có ngữ cảnh rất gần nhau. Nếu chia ngẫu nhiên (Random Split), mô hình sẽ học thuộc bối cảnh thay vì học khái quát."),
        ("Giải pháp GroupKFold:", "Toàn bộ dữ liệu được phân chia tập Train / Val / Test theo nhóm `thread_id`. Mọi bình luận trong cùng 1 thread sẽ chỉ thuộc về DUY NHẤT 1 tập."),
        ("Độc lập tập Test:", "Đảm bảo tập Test phản ánh đúng năng lực suy luận trên các luồng thảo luận hoàn toàn mới trong thực tế."),
        ("Kiểm soát Context:", "Context chỉ được dùng hỗ trợ diễn giải khi Target quá ngắn; không bao giờ lấy Context thay thế Target.")
    ]
    for title, desc in s3_right_items:
        pb = ts3r.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # =========================================================================
    # SLIDE 4: PHÂN TÁCH TARGET VÀ CONTEXT (Input Decomposition)
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    set_slide_background(s4, COLOR_BG_LIGHT)
    add_header(s4, "3. Input Parsing & Decomposition", "Phương Pháp Bóc Tách Trường Thông Tin (Info Parsing)")

    card_w = Inches(3.7)
    card_h = Inches(4.8)
    gap = Inches(0.3)
    
    # Box 1: Target
    add_card(s4, Inches(0.8), Inches(1.9), card_w, card_h)
    tb = s4.shapes.add_textbox(Inches(1.0), Inches(2.1), card_w - Inches(0.4), card_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "1. TARGET (NÒNG CỐT)"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(8)
    
    t_items = [
        "Nội dung trọng tâm của bình luận trực tiếp mang cảm xúc hoặc chủ đề cần dự đoán.",
        "Bắt buộc luôn luôn phải có trong mọi chuỗi input của cả 2 bài toán.",
        "Quyết định chính đến phân cực thái độ của người dùng đối với thương hiệu được gán."
    ]
    for it in t_items:
        pb = tf.add_paragraph()
        pb.text = f"• {it}"
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Box 2: Context
    add_card(s4, Inches(0.8) + card_w + gap, Inches(1.9), card_w, card_h)
    tb = s4.shapes.add_textbox(Inches(1.0) + card_w + gap, Inches(2.1), card_w - Inches(0.4), card_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "2. CONTEXT (BỔ TRỢ)"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(8)

    c_items = [
        "Bình luận cấp cha hoặc câu hỏi dẫn đề trong cùng luồng thảo luận.",
        "Chỉ đưa vào mô hình khi trường context thực sự tồn tại (không rỗng, không phải chuỗi rác).",
        "Vai trò: Hỗ trợ giải nghĩa đại từ thay thế (ví dụ: 'nó', 'hãng này', 'dịch vụ này') khi Target ngắn.",
        "Không bao giờ thay thế Target."
    ]
    for it in c_items:
        pb = tf.add_paragraph()
        pb.text = f"• {it}"
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Box 3: Thread Info
    add_card(s4, Inches(0.8) + (card_w + gap)*2, Inches(1.9), card_w, card_h)
    tb = s4.shapes.add_textbox(Inches(1.0) + (card_w + gap)*2, Inches(2.1), card_w - Inches(0.4), card_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "3. THREAD_INFO (METADATA)"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_TEXT_MUTED
    p.space_after = Pt(8)

    th_items = [
        "Tiêu đề chính hoặc bài viết gốc mở đầu toàn bộ chủ đề thảo luận trên mạng xã hội.",
        "Quy tắc mặc định: LOẠI BỎ khỏi chuỗi input mô hình.",
        "Lý do kỹ thuật: Tránh hiện tượng rò rỉ chủ đề (Topic Spurious Correlation) – mô hình học vẹt nhãn Topic từ tiêu đề bài viết thay vì đọc bình luận."
    ]
    for it in th_items:
        pb = tf.add_paragraph()
        pb.text = f"• {it}"
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # =========================================================================
    # SLIDE 5: TOPIC TAXONOMY (13 Chủ Đề Nghiệp Vụ)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    set_slide_background(s5, COLOR_BG_LIGHT)
    add_header(s5, "4. Taxonomy & Business Requirements", "Hệ Thống Phân Loại 13 Chủ Đề Nghiệp Vụ (T01 – T13)")

    g_w = Inches(3.7)
    g_h = Inches(5.0)

    # Group 1: Hạ tầng & Pin
    add_card(s5, Inches(0.8), Inches(1.8), g_w, g_h)
    tb = s5.shapes.add_textbox(Inches(1.0), Inches(2.0), g_w - Inches(0.4), g_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "HẠ TẦNG & NĂNG LƯỢNG"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(8)
    
    t_g1 = [
        ("T01 - Pin & Sạc", "Thảo luận về công nghệ pin, dung lượng, thời gian sạc chung."),
        ("T02 - Hạ tầng Trạm Sạc", "Độ phủ, tình trạng hoạt động và trải nghiệm tại trụ/trạm sạc."),
        ("T13 - Chi phí & Chính sách Sạc", "Giá điện sạc, phí thuê pin, chính sách thanh toán sạc.")
    ]
    for tid, tdesc in t_g1:
        pb = tf.add_paragraph()
        pb.text = f"{tid}: "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = tdesc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Group 2: Dịch vụ Xưởng
    add_card(s5, Inches(0.8) + g_w + gap, Inches(1.8), g_w, g_h)
    tb = s5.shapes.add_textbox(Inches(1.0) + g_w + gap, Inches(2.0), g_w - Inches(0.4), g_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "HỆ THỐNG XƯỞNG DỊCH VỤ (XDV)"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(8)

    t_g2 = [
        ("T05 - Mạng lưới XDV", "Địa điểm xưởng, cơ sở vật chất, phân bố địa lý."),
        ("T06 - Chất lượng dịch vụ", "Chất lượng bảo dưỡng, kết quả kỹ thuật sau sửa chữa."),
        ("T07 - Nhân sự & Thái độ", "Kỹ năng chuyên môn và thái độ phục vụ của nhân viên."),
        ("T08 - Chi phí & Phụ tùng", "Giá phụ tùng thay thế, bảng giá công xá bảo dưỡng.")
    ]
    for tid, tdesc in t_g2:
        pb = tf.add_paragraph()
        pb.text = f"{tid}: "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = tdesc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Group 3: Hậu mãi & Khách hàng
    add_card(s5, Inches(0.8) + (g_w + gap)*2, Inches(1.8), g_w, g_h)
    tb = s5.shapes.add_textbox(Inches(1.0) + (g_w + gap)*2, Inches(2.0), g_w - Inches(0.4), g_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "HẬU MÃI & CHĂM SÓC KHÁCH HÀNG"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_ACCENT
    p.space_after = Pt(8)

    t_g3 = [
        ("T03 - Chính sách hậu mãi", "Điều kiện bảo hành, quy định đổi trả/hậu mãi."),
        ("T04 - Đặt hẹn dịch vụ", "Đặt lịch hẹn qua App, điều phối tiếp nhận."),
        ("T09 - Cứu hộ khẩn cấp", "Dịch vụ cứu hộ 24/7, xe lưu động tiếp ứng."),
        ("T10 - Tổng đài CSKH", "Thời gian phản hồi, hỗ trợ qua hotline tổng đài."),
        ("T11 - Sửa chữa tại nhà", "Dịch vụ Mobile Service tới tận nhà khách hàng."),
        ("T12 - Đề cập chung", "Nội dung tổng quan về thương hiệu/xe ngoài các topic trên.")
    ]
    for tid, tdesc in t_g3:
        pb = tf.add_paragraph()
        pb.text = f"{tid}: "
        pb.font.bold = True
        pb.font.size = Pt(11)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = tdesc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(4)

    # =========================================================================
    # SLIDE 6: TRIẾT LÝ TIỀN XỬ LÝ BẢO TOÀN (Conservative Preprocessing)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    set_slide_background(s6, COLOR_BG_LIGHT)
    add_header(s6, "5. Preprocessing Strategy", "Triết Lý Tiền Xử Lý Bảo Toàn (Conservative vs. Destructive)")

    # Left: Destructive Cleaning
    add_card(s6, Inches(0.8), Inches(1.8), Inches(5.7), Inches(5.0), bg_color=COLOR_CARD_BG, border_color=COLOR_DANGER)
    tb_dl = s6.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.1), Inches(4.5))
    tdl = tb_dl.text_frame
    tdl.word_wrap = True

    p = tdl.paragraphs[0]
    p.text = "❌ PHƯƠNG PHÁP CŨ: DESTRUCTIVE CLEANING"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_DANGER
    p.space_after = Pt(10)

    dest_points = [
        ("Xóa toàn bộ Emoji:", "Làm mất 100% tín hiệu cảm xúc trực tiếp (😍, 👍, 🔥 vs 😡, 🤮, 💔). ViGoEmotions (EACL 2026) chứng minh xóa emoji làm sụt giảm Macro-F1 nghiêm trọng."),
        ("Hạ chữ thường toàn bộ (lower):", "Làm mất nhận diện Thực thể thương hiệu (VinFast, BYD) và từ viết tắt chuyên ngành (XDV, PIN, CSKH); mất sắc thái gay gắt viết hoa ('QUÁ TỆ')."),
        ("Xóa toàn bộ dấu câu:", "Xóa sạch các dấu ngữ khí '!', '?', '?!' biểu thị bức xúc, mỉa mai ('Dịch vụ tốt thật đấy?!' thành câu khen giả tạo)."),
        ("Regex rút gọn ký tự lặp:", "Làm hỏng từ vựng tiếng Việt (boong -> bong, buffet -> bufet) và không hiểu nguyên âm tiếng Việt (áaaa, oooo)."),
        ("Bỏ dấu tiếng Việt (unidecode):", "Cấm kỵ vì biến đổi hoàn toàn nghĩa ('xe chạy pin' thành 'xe chay pin').")
    ]
    for title, desc in dest_points:
        pb = tdl.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(5)

    # Right: Conservative Preprocessing
    add_card(s6, Inches(6.8), Inches(1.8), Inches(5.7), Inches(5.0), bg_color=COLOR_CARD_BG, border_color=COLOR_SUCCESS)
    tb_cr = s6.shapes.add_textbox(Inches(7.1), Inches(2.0), Inches(5.1), Inches(4.5))
    tcr = tb_cr.text_frame
    tcr.word_wrap = True

    p = tcr.paragraphs[0]
    p.text = "✅ QUY CHUẨN DỰ ÁN: CONSERVATIVE CLEANING"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_SUCCESS
    p.space_after = Pt(10)

    cons_points = [
        ("Bảo tồn 100% Emoji:", "Giữ nguyên định dạng gốc của emoji. Các mô hình hiện đại như ViSoBERT có sẵn embedding biểu diễn cảm xúc cho emoji."),
        ("Giữ nguyên Case (Cased Models):", "Bảo toàn chữ hoa/thường để giữ tín hiệu Thực thể xe và từ viết tắt kỹ thuật."),
        ("Giữ nguyên dấu câu tự nhiên:", "Chỉ lọc các ký tự điều khiển (control chars) và chuẩn hóa khoảng trắng thừa; giữ nguyên cấu trúc mệnh đề câu."),
        ("Chuẩn hóa Unicode NFC:", "Quy chuẩn thống nhất về UTF-8 NFC, giải quyết triệt để xung đột font giữa Unikey và EVKey."),
        ("Xử lý Subword tự nhiên:", "Để tokenizer subword (BPE/WordPiece) tự xử lý các biến thể kéo dài từ một cách mềm dẻo.")
    ]
    for title, desc in cons_points:
        pb = tcr.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # =========================================================================
    # SLIDE 7: CHIẾN LƯỢC TÁCH TỪ (Word Segmentation Strategy)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    set_slide_background(s7, COLOR_BG_LIGHT)
    add_header(s7, "6. Tokenization & Word Segmentation", "Chiến Lược Phân Đoạn Từ Tương Thích Theo Kiến Trúc Mô Hình")

    m_w = Inches(3.7)
    m_h = Inches(5.0)

    # Cat 1: ViSoBERT & LLMs
    add_card(s7, Inches(0.8), Inches(1.8), m_w, m_h)
    tb = s7.shapes.add_textbox(Inches(1.0), Inches(2.0), m_w - Inches(0.4), m_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ViSoBERT / XLM-R / LLM"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(8)

    v_items = [
        ("Quy tắc:", "TUYỆT ĐỐI KHÔNG dùng Word Segmentation."),
        ("Cơ chế Tokenizer:", "Byte-level BPE / SentencePiece được pretrain trên văn bản tự nhiên raw text."),
        ("Hậu quả nếu tách từ:", "Nếu dùng underthesea hay PyVi nối gạch dưới ('xe_điện'), tokenizer của ViSoBERT sẽ bị vỡ thành ['xe', '_', 'điện'], gây ra hiện tượng OOV (Out-Of-Vocabulary) giả tạo và sụt giảm độ chính xác.")
    ]
    for title, desc in v_items:
        pb = tf.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Cat 2: PhoBERT
    add_card(s7, Inches(0.8) + m_w + gap, Inches(1.8), m_w, m_h)
    tb = s7.shapes.add_textbox(Inches(1.0) + m_w + gap, Inches(2.0), m_w - Inches(0.4), m_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "PhoBERT-base-v2"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(8)

    p_items = [
        ("Quy tắc:", "BẮT BUỘC phân đoạn từ trước khi tokenize."),
        ("Lựa chọn công cụ:", "Tích hợp thư viện PyVi."),
        ("Lý do kỹ thuật:", "PhoBERT được huấn luyện trên kho ngữ liệu VnCoreNLP có dấu gạch dưới nối từ ('trạm_sạc', 'bảo_hành')."),
        ("Ưu điểm của PyVi:", "Tương thích cao nhất với chuẩn từ điển VnCoreNLP, tốc độ xử lý nhanh, vận hành ổn định không cần tải checkpoint nặng.")
    ]
    for title, desc in p_items:
        pb = tf.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # Cat 3: TF-IDF Baseline
    add_card(s7, Inches(0.8) + (m_w + gap)*2, Inches(1.8), m_w, m_h)
    tb = s7.shapes.add_textbox(Inches(1.0) + (m_w + gap)*2, Inches(2.0), m_w - Inches(0.4), m_h - Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "TF-IDF + Linear SVM"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_ACCENT
    p.space_after = Pt(8)

    t_items = [
        ("Kiến trúc:", "FeatureUnion kết hợp 2 luồng trích xuất song song."),
        ("Word n-grams (1, 2):", "Tự động bắt cụm từ ghép tiếng Việt 2 âm tiết liền kề ('trạm sạc', 'cứu hộ', 'bảo hành') mà không cần gạch dưới."),
        ("Char-wb n-grams (3, 5):", "N-gram ký tự bên trong ranh giới từ, bắt gốc từ, lỗi chính tả, từ viết tắt và biến thể teencode mạng xã hội.")
    ]
    for title, desc in t_items:
        pb = tf.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11.5)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(6)

    # =========================================================================
    # SLIDE 8: ĐỊNH DẠNG CHUỖI ĐẦU VÀO (Task Input Formatting)
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    set_slide_background(s8, COLOR_BG_LIGHT)
    add_header(s8, "7. Input Formatting & Prompting", "Quy Chuẩn Định Dạng Chuỗi Đầu Vào (Task Input Formatting)")

    # Card 1: Sentiment Format
    add_card(s8, Inches(0.8), Inches(1.8), Inches(5.7), Inches(2.4))
    tb = s8.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(5.3), Inches(2.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "BRAND-CONDITIONED SENTIMENT FORMAT"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(6)

    p_code = tf.add_paragraph()
    p_code.text = "Brand: {brand} [SEP] Target: {target} [SEP] Context: {context}"
    p_code.font.bold = True
    p_code.font.name = "Consolas"
    p_code.font.size = Pt(11)
    p_code.font.color.rgb = COLOR_TEXT_DARK
    p_code.space_after = Pt(6)

    p_note = tf.add_paragraph()
    p_note.text = "• Nếu Context rỗng: Tự động lược bỏ thành 'Brand: {brand} [SEP] Target: {target}'.\n• Tác dụng: Định hướng mô hình chú ý chính xác đến thương hiệu được truy vấn."
    p_note.font.size = Pt(11)
    p_note.font.color.rgb = COLOR_TEXT_MUTED

    # Card 2: Topic Format
    add_card(s8, Inches(6.8), Inches(1.8), Inches(5.7), Inches(2.4))
    tb = s8.shapes.add_textbox(Inches(7.0), Inches(2.0), Inches(5.3), Inches(2.0))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "TOPIC CLASSIFICATION FORMAT"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(6)

    p_code = tf.add_paragraph()
    p_code.text = "Target: {target} [SEP] Context: {context}"
    p_code.font.bold = True
    p_code.font.name = "Consolas"
    p_code.font.size = Pt(11)
    p_code.font.color.rgb = COLOR_TEXT_DARK
    p_code.space_after = Pt(6)

    p_note = tf.add_paragraph()
    p_note.text = "• Nếu Context rỗng: Chuỗi chỉ còn 'Target: {target}'.\n• Hoàn toàn không đưa thông tin Brand vào chuỗi Topic để tránh mô hình thiên lệch thương hiệu khi gán nhãn chủ đề."
    p_note.font.size = Pt(11)
    p_note.font.color.rgb = COLOR_TEXT_MUTED

    # Card 3: Decoder LLM Chat Template
    add_card(s8, Inches(0.8), Inches(4.5), Inches(11.7), Inches(2.3))
    tb = s8.shapes.add_textbox(Inches(1.0), Inches(4.7), Inches(11.3), Inches(1.9))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "CHAT TEMPLATE CHO DECODER LLM (Qwen3.5-4B LoRA SFT)"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_ACCENT
    p.space_after = Pt(6)

    llm_items = [
        ("System Prompt:", "Quy định rõ ràng vai trò hệ thống, chỉ định rõ danh mục nhãn đầu ra hợp lệ: Sentiment chỉ được sinh '0', '1', hoặc '2'; Topic chỉ được sinh 'T01' đến 'T13'."),
        ("User Message:", "Truyền task prefix tương ứng (e.g. 'Task: Sentiment | Input: ...') để mô hình sinh ra đúng mã định danh."),
        ("Inference Constraint:", "Áp dụng cơ chế Decoding xác định (Greedy search, temperature=0.0) và parser kiểm tra nhãn để triệt tiêu hoàn toàn hiện tượng sinh nhãn ngoài danh mục (Hallucination).")
    ]
    for title, desc in llm_items:
        pb = tf.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(11)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(3)

    # =========================================================================
    # SLIDE 9: KIẾN TRÚC MÔ HÌNH 1: CROSS-ENCODER (BERT-Pair)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    set_slide_background(s9, COLOR_BG_LIGHT)
    add_header(s9, "8. Model Architecture – Baseline Encoders", "Kiến Trúc Mô Hình Độc Lập: BERT-Pair Cross-Encoder")

    # Left: Diagram
    add_card(s9, Inches(0.8), Inches(1.8), Inches(5.0), Inches(5.0))
    tb_diag = s9.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(4.6), Inches(4.6))
    tfd = tb_diag.text_frame
    tfd.word_wrap = True
    p = tfd.paragraphs[0]
    p.text = "SƠ ĐỒ KIẾN TRÚC CROSS-ENCODER"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(10)

    diagram_text = """[Brand] + [SEP] + [Target] (+ [Context])
                      │
            Vietnamese Transformer
           (ViSoBERT / PhoBERT-v2)
                      │
               Pooled Vector
                      │
            Dropout Layer (p=0.2)
                      │
           Linear Classification Head
           (Sentiment: 3 / Topic: 13)
                      │
               Softmax Function
                      │
            Class Probabilities"""
    pd = tfd.add_paragraph()
    pd.text = diagram_text
    pd.font.name = "Consolas"
    pd.font.size = Pt(10)
    pd.font.color.rgb = COLOR_TEXT_DARK

    # Right: Analysis & Advantages
    add_card(s9, Inches(6.1), Inches(1.8), Inches(6.4), Inches(5.0))
    tb_ar = s9.shapes.add_textbox(Inches(6.3), Inches(2.0), Inches(6.0), Inches(4.6))
    tfar = tb_ar.text_frame
    tfar.word_wrap = True
    p = tfar.paragraphs[0]
    p.text = "PHÂN TÍCH ƯU THẾ & ĐẶC TÍNH VẬN HÀNH"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(10)

    be_points = [
        ("Cơ chế Self-Attention đa tầng:", "Thương hiệu (Brand) được đưa trực tiếp vào chuỗi token, cho phép các tầng Self-Attention học sâu mối quan hệ ngữ nghĩa trực tiếp giữa Brand và các tính từ mô tả cảm xúc trong Target."),
        ("Tối ưu cho Target-based Sentiment:", "Loại bỏ hoàn toàn sự nhập nhằng khi trong câu có 2 thương hiệu cạnh tranh (ví dụ: 'Thích thiết kế của VinFast hơn hẳn Toyota')."),
        ("Classification Head chuyên biệt:", "Sentiment sử dụng 3 logits đầu ra. Topic sử dụng 13 logits đầu ra. Cả hai đều huấn luyện tối ưu bằng hàm mất mát Cross Entropy."),
        ("Hạn chế vận hành:", "Nếu 1 bình luận nhắc tới K thương hiệu, mô hình phải chạy inference K lần qua Encoder. Chi phí tính toán tỷ lệ thuận với số lượng thương hiệu.")
    ]
    for title, desc in be_points:
        pb = tfar.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(8)

    # =========================================================================
    # SLIDE 10: KIẾN TRÚC MÔ HÌNH 2: MULTI-TASK LEARNING (Joint Shared Encoder)
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    set_slide_background(s10, COLOR_BG_LIGHT)
    add_header(s10, "9. Advanced Architecture – Multi-Task Learning", "Kiến Trúc Học Đa Nhiệm Phân Cấp (Hierarchical MTL)")

    # Left: Diagram
    add_card(s10, Inches(0.8), Inches(1.8), Inches(5.0), Inches(5.0))
    tb_diag10 = s10.shapes.add_textbox(Inches(1.0), Inches(2.0), Inches(4.6), Inches(4.6))
    tfd10 = tb_diag10.text_frame
    tfd10.word_wrap = True
    p = tfd10.paragraphs[0]
    p.text = "SƠ ĐỒ HỌC ĐA NHIỆM (MTL)"
    p.font.bold = True
    p.font.size = Pt(13)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(8)

    diagram_mtl = """          TARGET + CONTEXT
                 │
           Shared Encoder
                 │
           Comment Vector (h_c)
             ┌───┴──────────┐
             ▼              ▼
       Topic Head     Brand Fusion
       (13 logits)     + Brand (h_b)
             │              │
          Softmax     Sentiment Head
             │          (3 logits)
             ▼              │
        One Topic           ▼
                        Sentiment"""
    pd = tfd10.add_paragraph()
    pd.text = diagram_mtl
    pd.font.name = "Consolas"
    pd.font.size = Pt(10)
    pd.font.color.rgb = COLOR_TEXT_DARK

    # Right: Technical specifications
    add_card(s10, Inches(6.1), Inches(1.8), Inches(6.4), Inches(5.0))
    tb_mtl = s10.shapes.add_textbox(Inches(6.3), Inches(2.0), Inches(6.0), Inches(4.6))
    tfmtl = tb_mtl.text_frame
    tfmtl.word_wrap = True
    p = tfmtl.paragraphs[0]
    p.text = "THIẾT KẾ LOSS & BRAND FUSION PHÂN CẤP"
    p.font.bold = True
    p.font.size = Pt(14)
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(8)

    mtl_points = [
        ("Shared Encoder hiệu năng cao:", "Nội dung bình luận chỉ cần đi qua Encoder 1 LẦN DUY NHẤT để tạo Comment Vector, tiết kiệm tài nguyên GPU."),
        ("Non-linear Brand Fusion:", "Vectơ kết hợp thương hiệu: h_f = [h_c ; h_b ; |h_c - h_b| ; h_c ⊙ h_b] giúp mô hình nắm bắt tương tác đa chiều giữa thương hiệu và bình luận."),
        ("Hàm Loss phối hợp phân cấp:", "L = L_sentiment + λ * L_topic (trong đó λ là hệ số điều tiết học trên tập Validation)."),
        ("Bảo đảm tính toàn vẹn mẫu:", "Topic Loss tính đúng 1 lần cho mỗi comment_id; Sentiment Loss tính cho từng cặp (comment_id, brand) – không nhân bản trọng số Topic.")
    ]
    for title, desc in mtl_points:
        pb = tfmtl.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(7)

    # =========================================================================
    # SLIDE 11: LỘ TRÌNH 8 THÍ NGHIỆM CỐT LÕI (Core Experiment Plan E01 - E08)
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    set_slide_background(s11, COLOR_BG_LIGHT)
    add_header(s11, "10. Core Experiment Roadmap", "Kế Hoạch Thực Nghiệm Chuẩn Hóa: 8 Thí Nghiệm Đối Sánh")

    table_shape = s11.shapes.add_table(9, 5, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    table = table_shape.table
    table.columns[0].width = Inches(1.0)
    table.columns[1].width = Inches(1.8)
    table.columns[2].width = Inches(2.8)
    table.columns[3].width = Inches(2.8)
    table.columns[4].width = Inches(3.3)

    headers = ["MÃ", "BÀI TOÁN", "MÔ HÌNH", "CẤU HÌNH ĐẦU VÀO", "MỤC ĐÍCH THÍ NGHIỆM"]
    for j, h in enumerate(headers):
        cell = table.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_PRIMARY
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(10.5)
        p.font.color.rgb = COLOR_TEXT_LIGHT
        p.alignment = PP_ALIGN.CENTER

    exp_data = [
        ("E01", "Sentiment", "TF-IDF + Linear SVM", "Brand + Target (+ Context)", "Thiết lập mốc Baseline cổ điển"),
        ("E02", "Sentiment", "ViSoBERT", "Brand + Target (+ Context)", "Đánh giá Transformer MXH tiếng Việt"),
        ("E03", "Sentiment", "PhoBERT-base-v2", "Brand + Target (+ Context) (PyVi)", "Đối chứng hiệu quả Encoder chuẩn"),
        ("E04", "Topic", "TF-IDF + Linear SVM", "Target (+ Context), 13 lớp", "Thiết lập mốc Baseline cổ điển Topic"),
        ("E05", "Topic", "ViSoBERT", "Target (+ Context), 13 logits", "Đánh giá Transformer MXH trên Topic"),
        ("E06", "Topic", "PhoBERT-base-v2", "Target (+ Context) (PyVi)", "Đối chứng hiệu quả Encoder chuẩn Topic"),
        ("E07", "Joint (MTL)", "Shared ViSoBERT", "Target + Context & Brand Fusion", "Đo lường lợi ích và rủi ro Negative Transfer"),
        ("E08", "Challenger", "Qwen3.5-4B LoRA SFT", "Task prefix + Instruction Chat", "Khảo sát năng lực SLM Open-weight thế hệ mới")
    ]

    for i, row in enumerate(exp_data, 1):
        bg_c = COLOR_CARD_MUTED if i % 2 == 0 else COLOR_CARD_BG
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10)
            p.font.color.rgb = COLOR_TEXT_DARK
            if j == 0:
                p.alignment = PP_ALIGN.CENTER
                p.font.bold = True

    # =========================================================================
    # SLIDE 12: GIAO THỨC ĐÁNH GIÁ & TIÊU CHÍ LỰA CHỌN (Evaluation Protocol)
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_background(s12, COLOR_BG_LIGHT)
    add_header(s12, "11. Evaluation & Model Selection Framework", "Giao Thức Đánh Giá Đa Chiều & Tiêu Chí Lựa Chọn")

    # Left: Metrics
    add_card(s12, Inches(0.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_m = s12.shapes.add_textbox(Inches(1.1), Inches(2.0), Inches(5.1), Inches(4.5))
    tfm = tb_m.text_frame
    tfm.word_wrap = True

    p = tfm.paragraphs[0]
    p.text = "HỆ THỐNG CHỈ SỐ ĐÁNH GIÁ (METRICS)"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_PRIMARY
    p.space_after = Pt(10)

    m_items = [
        ("Macro-F1 (Chỉ số trọng tâm):", "Do dữ liệu mạng xã hội có tính mất cân bằng tự nhiên giữa các chủ đề và sắc thái, Macro-F1 là thước đo quyết định xếp hạng mô hình."),
        ("Per-Class / Per-Topic F1:", "Theo dõi sát sao từng chủ đề cụ thể (đặc biệt các chủ đề hiếm gặp như T09 - Cứu hộ, T11 - Sửa tại nhà) và cảm xúc Tiêu cực (Negative F1) – vốn là chỉ báo then chốt cho cảnh báo khủng hoảng MXH."),
        ("Confusion Matrix:", "Phân tích ma trận nhầm lẫn để phát hiện các cặp chủ đề chồng lấn ngữ nghĩa (ví dụ: T01 Pin sạc vs. T02 Hạ tầng trạm sạc; T06 Chất lượng xưởng vs. T08 Chi phí phụ tùng).")
    ]
    for title, desc in m_items:
        pb = tfm.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(8)

    # Right: Selection Criteria
    add_card(s12, Inches(6.8), Inches(1.8), Inches(5.7), Inches(5.0))
    tb_crit = s12.shapes.add_textbox(Inches(7.1), Inches(2.0), Inches(5.1), Inches(4.5))
    tfcrit = tb_crit.text_frame
    tfcrit.word_wrap = True

    p = tfcrit.paragraphs[0]
    p.text = "TIÊU CHÍ LỰA CHỌN MÔ HÌNH TRIỂN KHAI"
    p.font.size = Pt(14)
    p.font.bold = True
    p.font.color.rgb = COLOR_SECONDARY
    p.space_after = Pt(10)

    c_items = [
        ("1. Chất lượng học thuật (Accuracy & F1):", "Mô hình đạt điểm Macro-F1 cao nhất trên tập Test độc lập có kiểm soát."),
        ("2. Độ trễ & Thông lượng (Latency & Throughput):", "Thời gian phản hồi P95 < 50ms/mẫu trên GPU để đáp ứng luồng dữ liệu Social Listening thời gian thực."),
        ("3. Mức tiêu hao tài nguyên (RAM / VRAM):", "Khả năng phục vụ đa luồng (multi-worker) ổn định trên phần cứng máy chủ cục bộ hoặc cloud."),
        ("4. Giấy phép thương mại (Commercial License):", "Đảm bảo tuân thủ đầy đủ điều khoản bản quyền checkpoint mã nguồn mở khi tích hợp vào hệ thống.")
    ]
    for title, desc in c_items:
        pb = tfcrit.add_paragraph()
        pb.text = f"• {title} "
        pb.font.bold = True
        pb.font.size = Pt(12)
        pb.font.color.rgb = COLOR_TEXT_DARK
        run = pb.add_run()
        run.text = desc
        run.font.bold = False
        run.font.color.rgb = COLOR_TEXT_MUTED
        pb.space_after = Pt(8)

    # =========================================================================
    # SLIDE 13: PHÂN TÍCH RỦI RO & GIẢI PHÁP KIỂM SOÁT (Risk Management)
    # =========================================================================
    s13 = prs.slides.add_slide(blank_layout)
    set_slide_background(s13, COLOR_BG_LIGHT)
    add_header(s13, "12. Technical Risk Management", "Ma Trận Nhận Diện Rủi Ro Kỹ Thuật & Giải Pháp Kiểm Soát")

    table_r = s13.shapes.add_table(6, 3, Inches(0.8), Inches(1.8), Inches(11.7), Inches(5.0))
    tr = table_r.table
    tr.columns[0].width = Inches(3.2)
    tr.columns[1].width = Inches(3.8)
    tr.columns[2].width = Inches(4.7)

    r_headers = ["RỦI RO KỸ THUẬT", "TÁC ĐỘNG TIÊU CỰC", "CƠ CHẾ KIỂM SOÁT & PHÒNG NGỪA"]
    for j, h in enumerate(r_headers):
        cell = tr.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = COLOR_PRIMARY
        p = cell.text_frame.paragraphs[0]
        p.font.bold = True
        p.font.size = Pt(10.5)
        p.font.color.rgb = COLOR_TEXT_LIGHT
        p.alignment = PP_ALIGN.CENTER

    risk_data = [
        ("Mất cân bằng 13 chủ đề", "Macro-F1 thấp ở các chủ đề ít mẫu; mô hình thiên vị lớp phổ biến", "Áp dụng Weighted Cross Entropy & Focal Loss; theo dõi per-topic F1."),
        ("Rò rỉ luồng thảo luận (Thread Leakage)", "Kết quả kiểm thử bị thổi phồng giả tạo (Over-optimistic)", "Phân chia dữ liệu GroupKFold cố định theo thread_id."),
        ("Rò rỉ ngữ cảnh (Context Leakage)", "Mô hình phụ thuộc quá mức vào bình luận cha, bỏ qua target", "Input Ablation Testing (đối sánh mô hình chỉ nhận Target vs. Target+Context)."),
        ("Ghi nhớ thương hiệu (Brand Memorization)", "Mô hình mặc định gán tiêu cực/tích cực cho 1 hãng xe bất kể nội dung", "Kiểm thử tráo đổi thương hiệu (Brand-Swap Test) để đo lường độ nhạy thực tế."),
        ("Negative Transfer trong MTL", "Học đa nhiệm làm giảm chất lượng so với các mô hình đơn nhiệm riêng lẻ", "So sánh đối đầu trực tiếp E07 với E02 và E05; chỉ chọn MTL nếu cả 2 task đều cải thiện.")
    ]
    for i, row in enumerate(risk_data, 1):
        bg_c = COLOR_CARD_MUTED if i % 2 == 0 else COLOR_CARD_BG
        for j, val in enumerate(row):
            cell = tr.cell(i, j)
            cell.text = val
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg_c
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10)
            p.font.color.rgb = COLOR_TEXT_DARK
            if j == 0:
                p.font.bold = True

    # =========================================================================
    # SLIDE 14: KẾ HOẠCH TRIỂN KHAI & CÁC MỐC CÔNG VIỆC (Next Milestones)
    # =========================================================================
    s14 = prs.slides.add_slide(blank_layout)
    set_slide_background(s14, COLOR_BG_DARK)
    add_header(s14, "13. Project Roadmap & Milestones", "Lộ Trình Triển Khai Kế Tiếp (Upcoming Milestones)", dark_mode=True)

    m_w14 = Inches(2.7)
    m_h14 = Inches(4.8)
    gap14 = Inches(0.25)
    left_start = Inches(0.8)

    phases = [
        ("GIAI ĐOẠN 1", "CHUẨN HÓA DỮ LIỆU & PIPELINE", [
            "Hoàn thiện module Text Normalizer chuẩn NFC và PyVi Word Segmenter.",
            "Xây dựng Data Loader với GroupKFold split theo thread_id.",
            "Bổ sung bộ Unit Test tự động (tests/) kiểm định toàn vẹn pipeline."
        ], COLOR_PRIMARY),
        ("GIAI ĐOẠN 2", "HUẤN LUYỆN SINGLE-TASK BASELINES", [
            "Huấn luyện các mô hình Baseline cổ điển (TF-IDF + Linear SVM) E01, E04.",
            "Fine-tune các Transformer Encoders (ViSoBERT, PhoBERT-v2) E02, E03, E05, E06.",
            "Đo lường thời gian huấn luyện và độ hội tụ Loss."
        ], COLOR_SECONDARY),
        ("GIAI ĐOẠN 3", "MTL & NÂNG CAO (SLM LoRA)", [
            "Xây dựng kiến trúc Multi-Task Shared Encoder E07 với Brand Fusion.",
            "Tối ưu hệ số λ cân bằng Loss.",
            "Triển khai LoRA Fine-Tuning trên Qwen3.5-4B (E08).",
            "So sánh hiện tượng Negative/Positive Transfer."
        ], COLOR_ACCENT),
        ("GIAI ĐOẠN 4", "ĐÓNG GÓI INFERENCE & BÁO CÁO", [
            "Tích hợp Unified Inference Engine (xử lý đa thương hiệu, confidence threshold).",
            "Đo lường P95 latency, throughput và VRAM tiêu thụ thực tế.",
            "Tổng hợp báo cáo nghiệm thu và đóng gói dịch vụ serving."
        ], COLOR_SUCCESS)
    ]

    for idx, (p_tag, p_name, p_steps, p_color) in enumerate(phases):
        box_left = left_start + idx * (m_w14 + gap14)
        add_card(s14, box_left, Inches(1.8), m_w14, m_h14, bg_color=RGBColor(30, 41, 59), border_color=p_color)
        tb = s14.shapes.add_textbox(box_left + Inches(0.15), Inches(2.0), m_w14 - Inches(0.3), m_h14 - Inches(0.4))
        tf = tb.text_frame
        tf.word_wrap = True

        p0 = tf.paragraphs[0]
        p0.text = p_tag
        p0.font.bold = True
        p0.font.size = Pt(11)
        p0.font.color.rgb = p_color
        p0.space_after = Pt(2)

        p1 = tf.add_paragraph()
        p1.text = p_name
        p1.font.bold = True
        p1.font.size = Pt(12)
        p1.font.color.rgb = COLOR_TEXT_LIGHT
        p1.space_after = Pt(10)

        for step in p_steps:
            ps = tf.add_paragraph()
            ps.text = f"✔ {step}"
            ps.font.size = Pt(10)
            ps.font.color.rgb = COLOR_TEXT_DIM
            ps.space_after = Pt(6)

    prs.save(output_path)
    print(f"Presentation saved successfully to {output_path}")

if __name__ == "__main__":
    output_file = os.path.join(os.path.dirname(__file__), "Vietnamese_Social_Listening_Overview.pptx")
    create_deck(output_file)
