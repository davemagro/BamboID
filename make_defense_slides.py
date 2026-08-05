"""Generate BamboID thesis defense presentation."""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Palette ──────────────────────────────────────────────────────────────────
GREEN_DARK  = RGBColor(0x1B, 0x5E, 0x20)   # dark forest green
GREEN_MID   = RGBColor(0x2E, 0x7D, 0x32)   # medium green
GREEN_LIGHT = RGBColor(0x81, 0xC7, 0x84)   # mint accent
CREAM       = RGBColor(0xF9, 0xF6, 0xEE)   # off-white
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
GREY_LIGHT  = RGBColor(0xF0, 0xF4, 0xF0)
GREY_MED    = RGBColor(0x55, 0x55, 0x55)
CHARCOAL    = RGBColor(0x22, 0x22, 0x22)
AMBER       = RGBColor(0xFF, 0xB3, 0x00)   # highlight accent


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_bg(slide, color: RGBColor):
    from pptx.oxml.ns import qn
    from lxml import etree
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, text, left, top, width, height,
                 font_size=18, bold=False, color=CHARCOAL,
                 align=PP_ALIGN.LEFT, wrap=True, italic=False):
    txb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txb


def add_rect(slide, left, top, width, height, fill_color, line_color=None):
    from pptx.util import Pt as UPt
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(1)
    else:
        shape.line.fill.background()
    return shape


def add_bullet_box(slide, title, bullets, left, top, width, height,
                   title_size=20, bullet_size=16,
                   title_color=GREEN_DARK, bullet_color=CHARCOAL,
                   bg_color=None, padding=0.15):
    if bg_color:
        add_rect(slide, left, top, width, height, bg_color)
    if title:
        add_text_box(slide, title, left + padding, top + padding,
                     width - padding*2, 0.45,
                     font_size=title_size, bold=True, color=title_color)
        body_top = top + padding + 0.45
    else:
        body_top = top + padding

    txb = slide.shapes.add_textbox(
        Inches(left + padding), Inches(body_top),
        Inches(width - padding*2), Inches(height - (body_top - top) - padding))
    tf = txb.text_frame
    tf.word_wrap = True
    first = True
    for b in bullets:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(4)
        run = p.add_run()
        run.text = b
        run.font.size = Pt(bullet_size)
        run.font.color.rgb = bullet_color


def add_stat_card(slide, stat, label, left, top, width=1.9, height=1.2,
                  stat_color=GREEN_DARK, bg=GREY_LIGHT):
    add_rect(slide, left, top, width, height, bg)
    add_text_box(slide, stat, left, top + 0.12, width, 0.55,
                 font_size=30, bold=True, color=stat_color, align=PP_ALIGN.CENTER)
    add_text_box(slide, label, left, top + 0.65, width, 0.50,
                 font_size=13, bold=False, color=GREY_MED, align=PP_ALIGN.CENTER)


# ── Slide builders ─────────────────────────────────────────────────────────────

PHOLDER_BG     = RGBColor(0xFF, 0xFD, 0xF0)   # warm off-white
PHOLDER_BORDER = RGBColor(0xF5, 0x9B, 0x00)   # amber
PHOLDER_STRIP  = RGBColor(0xF5, 0x9B, 0x00)
PHOLDER_TEXT   = RGBColor(0x80, 0x50, 0x00)   # dark amber


def add_figure_placeholder(slide, left, top, width, height, caption, fig_ref=""):
    """Draw a clearly-labelled placeholder box for a figure to be inserted later."""
    add_rect(slide, left, top, width, height, PHOLDER_BG, PHOLDER_BORDER)
    strip_h = 0.28
    add_rect(slide, left, top + height - strip_h, width, strip_h, PHOLDER_STRIP)
    label = f"[ INSERT FIGURE{': ' + fig_ref if fig_ref else ''} ]"
    add_text_box(slide, label,
                 left, top + height - strip_h, width, strip_h,
                 font_size=10, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    body_h = height - strip_h - 0.15
    add_text_box(slide, caption,
                 left + 0.12, top + 0.12, width - 0.24, body_h,
                 font_size=11, italic=True, color=PHOLDER_TEXT, align=PP_ALIGN.CENTER)


def slide_title(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
    set_bg(slide, GREEN_DARK)

    # Decorative top strip
    add_rect(slide, 0, 0, 10, 0.08, GREEN_LIGHT)

    # Main title
    add_text_box(slide,
        "Development of Bamboo Species\nRecognition System Using Machine Learning",
        0.5, 0.8, 9.0, 2.2,
        font_size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # Sub-rule
    add_rect(slide, 2.5, 3.1, 5.0, 0.04, GREEN_LIGHT)

    add_text_box(slide, "A Capstone Project", 0.5, 3.3, 9.0, 0.4,
                 font_size=16, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)
    add_text_box(slide,
        "College of Engineering and Architecture\nUniversity of Antique, Sibalom, Antique, Philippines",
        0.5, 3.75, 9.0, 0.7,
        font_size=14, color=CREAM, align=PP_ALIGN.CENTER)

    add_text_box(slide,
        "Magro  ·  Barte  ·  Aguillon  ·  Openio  ·  Tubale",
        0.5, 4.55, 9.0, 0.5,
        font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_text_box(slide, "2026", 0.5, 5.1, 9.0, 0.4,
                 font_size=14, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)

    # Bottom strip
    add_rect(slide, 0, 6.9, 10, 0.1, GREEN_MID)


def slide_section_divider(prs, section_num, title, subtitle=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, GREEN_MID)
    add_rect(slide, 0, 0, 10, 0.08, GREEN_LIGHT)
    add_text_box(slide, section_num, 0.5, 1.6, 9.0, 0.8,
                 font_size=52, bold=True, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)
    add_rect(slide, 2.5, 2.5, 5.0, 0.05, WHITE)
    add_text_box(slide, title, 0.5, 2.7, 9.0, 1.0,
                 font_size=32, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    if subtitle:
        add_text_box(slide, subtitle, 0.5, 3.8, 9.0, 0.6,
                     font_size=18, color=CREAM, align=PP_ALIGN.CENTER)
    add_rect(slide, 0, 6.9, 10, 0.1, GREEN_DARK)


def content_header(slide, title, subtitle=""):
    add_rect(slide, 0, 0, 10, 0.08, GREEN_LIGHT)
    add_text_box(slide, title, 0.3, 0.15, 9.4, 0.65,
                 font_size=26, bold=True, color=GREEN_DARK)
    if subtitle:
        add_text_box(slide, subtitle, 0.3, 0.78, 9.4, 0.40,
                     font_size=14, color=GREY_MED)
    add_rect(slide, 0.3, 1.2, 9.4, 0.03, GREEN_LIGHT)


def slide_intro(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Introduction",
                   "Why bamboo species identification matters in Antique")

    # Left column
    add_bullet_box(slide,
        "Bamboo in the Philippines",
        ["• Rapid growth, ecological resilience, wide applications",
         "• Core material for construction, furniture, handicrafts",
         "• National priority for sustainable development",
         "• Antique: abundant stands + growing bamboo industry"],
        0.3, 1.35, 4.55, 2.6,
        bg_color=GREY_LIGHT)

    add_bullet_box(slide,
        "The Knowledge Gap",
        ["• Locals often cannot distinguish species by name",
         "• Misidentification → wrong material selection",
         "• Traditional ID requires trained taxonomists",
         "• No offline, bamboo-specific identification tool"],
        0.3, 4.1, 4.55, 2.65,
        bg_color=GREY_LIGHT)

    # Right column
    add_bullet_box(slide,
        "University of Antique Context",
        ["• UA pursuing \"Bamboo University\" vision",
         "• Bamboo research integrated into instruction,\n  extension, and innovation",
         "• Province needs accessible field identification\n  tools for farmers, students, researchers"],
        5.15, 1.35, 4.55, 2.6,
        bg_color=GREY_LIGHT)

    add_bullet_box(slide,
        "Why a Specialized System?",
        ["• General apps (PlantNet, iNaturalist) lack bamboo\n  specificity → frequent errors on similar species",
         "• Require internet — unavailable in remote fields",
         "• No embedded species knowledgebase for local\n  context (indigenous uses, local names)"],
        5.15, 4.1, 4.55, 2.65,
        bg_color=GREY_LIGHT)


def slide_problem(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Problem Statement",
                   "Three compounding challenges field users face today")

    # Three problem cards
    problems = [
        ("01", "Visual Similarity",
         "13 bamboo species in Antique share culm structure, leaf shape, and "
         "internode texture. Even trained eyes confuse species like Bangto, "
         "Tinik, and Botong — let alone untrained field users."),
        ("02", "No Offline Tool",
         "Existing plant ID apps require an internet connection and are "
         "trained on thousands of general species. None are calibrated "
         "for Philippine bamboo taxonomy. Remote farms have no connectivity."),
        ("03", "Expert Scarcity",
         "Accurate bamboo ID requires a botanist. There are very few in "
         "Antique. This creates a bottleneck: farmers and conservationists "
         "cannot act without waiting for expert visits."),
    ]

    for i, (num, title, body) in enumerate(problems):
        x = 0.3 + i * 3.2
        add_rect(slide, x, 1.4, 2.95, 4.4, GREY_LIGHT)
        add_rect(slide, x, 1.4, 2.95, 0.55, GREEN_MID)
        add_text_box(slide, num, x, 1.4, 2.95, 0.55,
                     font_size=22, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, title, x + 0.1, 2.05, 2.75, 0.5,
                     font_size=16, bold=True, color=GREEN_DARK)
        add_text_box(slide, body, x + 0.1, 2.55, 2.75, 3.1,
                     font_size=13, color=CHARCOAL)

    add_text_box(slide,
        "→  Result: misidentification, inefficient resource use, stalled bamboo industry growth",
        0.3, 6.1, 9.4, 0.55,
        font_size=15, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER)


def slide_objectives(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Research Objectives")

    items = [
        ("1", "Hardware Platform",
         "Develop a handheld device with camera, touchscreen, and rechargeable battery "
         "for portable offline field operation."),
        ("2", "ML Model",
         "Train a machine learning model on a curated dataset of 13 mature bamboo "
         "species from 36 locations in Antique."),
        ("3", "Few-Shot Learning",
         "Implement a registration mechanism allowing new species to be added "
         "in the field without model retraining."),
        ("4", "Knowledgebase",
         "Embed morphological descriptions, distinguishing features, and practical "
         "uses for every registered species."),
        ("5", "Field Evaluation",
         "Evaluate prototype identification accuracy under real-world field conditions."),
    ]

    for i, (num, title, desc) in enumerate(items):
        y = 1.35 + i * 1.05
        add_rect(slide, 0.3, y, 0.55, 0.82, GREEN_MID)
        add_text_box(slide, num, 0.3, y, 0.55, 0.82,
                     font_size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, title, 1.0, y, 2.2, 0.38,
                     font_size=15, bold=True, color=GREEN_DARK)
        add_text_box(slide, desc, 1.0, y + 0.38, 8.65, 0.44,
                     font_size=13, color=CHARCOAL)


def slide_solution_overview(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "BamboID — System Overview",
                   "A complete, self-contained bamboo identification device")

    # Central title banner
    add_rect(slide, 0.3, 1.35, 9.4, 0.6, GREEN_DARK)
    add_text_box(slide,
        "Handheld Device  ·  Offline ML Pipeline  ·  Embedded Knowledgebase  ·  Few-Shot Registration",
        0.3, 1.35, 9.4, 0.6,
        font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    # Four pillars — 2×2 grid on left half
    pillars = [
        ("📷", "Hardware", "RPi CM5 + Camera Module 3\n5\" touchscreen + battery\n+ acrylic enclosure"),
        ("🧠", "AI Pipeline", "DINOv3 ViT-S+/16 backbone\nLinear probe classifier\nMSP open-set rejection gate"),
        ("🌿", "Registration", "Expert adds new species\nNo retraining required\nClassifier refits in seconds"),
        ("📖", "Knowledgebase", "Per-species morphology, uses,\ndistinguishing features\nDisplayed with every result"),
    ]
    positions = [(0.3, 2.1), (2.95, 2.1), (0.3, 4.4), (2.95, 4.4)]
    for (x, y), (icon, title, body) in zip(positions, pillars):
        add_rect(slide, x, y, 2.5, 2.1, GREY_LIGHT)
        add_text_box(slide, icon, x, y + 0.05, 2.5, 0.55,
                     font_size=26, align=PP_ALIGN.CENTER)
        add_text_box(slide, title, x + 0.1, y + 0.6, 2.3, 0.38,
                     font_size=14, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER)
        add_text_box(slide, body, x + 0.1, y + 0.98, 2.3, 1.05,
                     font_size=11, color=CHARCOAL, align=PP_ALIGN.CENTER)

    # Device photo placeholder — right column
    add_figure_placeholder(slide,
        5.7, 2.1, 4.0, 4.4,
        "Photo of the assembled BamboID device\n(handheld, showing camera, touchscreen,\nand acrylic enclosure)",
        "Device Photo")


def slide_architecture(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "AI Architecture",
                   "DINOv3 backbone + Linear Probe + MSP rejection gate")

    # Registration path
    add_rect(slide, 0.3, 1.35, 9.4, 0.45, GREEN_DARK)
    add_text_box(slide, "REGISTRATION PATH  (Expert adds new species)",
                 0.3, 1.35, 9.4, 0.45,
                 font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    steps_reg = [
        ("Support Images\n(≥ 5 photos)", 0.35),
        ("DINOv3\nViT-S+/16\n[CLS] token", 2.7),
        ("384-dim\nEmbeddings\n→ SQLite", 5.05),
        ("Linear Probe\nRefitted on\nfull gallery", 7.4),
    ]
    for label, x in steps_reg:
        add_rect(slide, x, 1.95, 2.0, 1.0, GREY_LIGHT)
        add_text_box(slide, label, x + 0.05, 1.98, 1.9, 1.0,
                     font_size=12, color=CHARCOAL, align=PP_ALIGN.CENTER)
    for i in range(3):
        add_text_box(slide, "→", 2.4 + i*2.35, 2.3, 0.3, 0.4,
                     font_size=20, bold=True, color=GREEN_MID, align=PP_ALIGN.CENTER)

    # Query path
    add_rect(slide, 0.3, 3.2, 9.4, 0.45, GREEN_MID)
    add_text_box(slide, "QUERY PATH  (Non-expert identifies specimen)",
                 0.3, 3.2, 9.4, 0.45,
                 font_size=13, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    steps_q = [
        ("5 Query\nImages", 0.35),
        ("DINOv3\n(same frozen\nbackbone)", 2.7),
        ("Averaged\nEmbedding\n(aggregation)", 5.05),
        ("LP + MSP Gate\n→ Species ID\nor 'Cannot ID'", 7.4),
    ]
    for label, x in steps_q:
        add_rect(slide, x, 3.8, 2.0, 1.0, GREY_LIGHT)
        add_text_box(slide, label, x + 0.05, 3.83, 1.9, 1.0,
                     font_size=12, color=CHARCOAL, align=PP_ALIGN.CENTER)
    for i in range(3):
        add_text_box(slide, "→", 2.4 + i*2.35, 4.15, 0.3, 0.4,
                     font_size=20, bold=True, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)

    # Key insight
    add_rect(slide, 0.3, 5.05, 9.4, 0.72, GREEN_DARK)
    add_text_box(slide,
        "Key Design Choice: Backbone is frozen — embeddings are computed once at registration and stored.\n"
        "Query latency stays constant regardless of how many species are registered.",
        0.5, 5.1, 9.0, 0.67,
        font_size=13, color=WHITE, align=PP_ALIGN.CENTER)

    add_figure_placeholder(slide,
        0.3, 5.9, 9.4, 1.45,
        "Fig X: AI pipeline diagram — registration path (left) and query path (right), "
        "showing DINOv3 backbone, embedding store, LP head, and MSP gate with data flow arrows",
        "Fig X (AI pipeline)")


def slide_dataset(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Dataset", "2,111 images · 13 species · 36 locations · Province of Antique")

    # Stats row
    stats = [
        ("2,111", "Total Images"),
        ("13", "Bamboo Species"),
        ("36", "Collection Sites"),
        ("5", "Capture Devices"),
        ("4", "Morphological Parts"),
    ]
    for i, (val, lbl) in enumerate(stats):
        add_stat_card(slide, val, lbl, 0.3 + i*1.9, 1.35, 1.75, 1.1)

    # Species list
    add_bullet_box(slide, "Species Included",
        ["Buddha Belly, Yellow Tiring, Green Tiring, Kawayan Tinik (B. blumeana),",
         "Chinese Bamboo, Bangto, Bolo (G. levis), Botong (D. asper), Bagacay,",
         "Bayug, Golden Bamboo, Unlabeled Sp. 1, Unlabeled Sp. 2"],
        0.3, 2.7, 5.9, 1.65, bg_color=GREY_LIGHT, bullet_size=13)

    # Part distribution — replaced by figure placeholder
    add_figure_placeholder(slide,
        6.45, 2.7, 3.25, 1.65,
        "Fig 3.1.3-2: Part-type distribution\n(internode 768 · node 726 · leaf 409 · whole 208)",
        "Fig 3.1.3-2")

    add_bullet_box(slide, "Capture Devices",
        ["iPhone 12 (943) · Redmi Note 13 (464) · RPi Cam 3 (374)",
         "Redmi Note 12 (265) · Samsung Galaxy A05s (65)",
         "→ Natural cross-device photometric variation already in data"],
        0.3, 4.55, 9.4, 0.95, bg_color=GREY_LIGHT, bullet_size=13)

    # Species count chart placeholder
    add_figure_placeholder(slide,
        0.3, 5.65, 9.4, 1.45,
        "Fig 3.1.3-1: Image count per species (bar chart, 13 species) "
        "and Fig 3.1.3-3: Capture device distribution",
        "Fig 3.1.3-1 / 3")


def slide_results_model(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment A — Model Selection",
                   "12 backbone × classifier combinations evaluated on RPi 5")

    # Winner banner
    add_rect(slide, 0.3, 1.35, 9.4, 0.65, GREEN_DARK)
    add_text_box(slide, "Winner: DINOv3 ViT-S+/16 + Linear Probe — 95.58% accuracy · 200ms on RPi",
                 0.3, 1.35, 9.4, 0.65,
                 font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    headers = ["Backbone", "Classifier", "Accuracy", "Latency"]
    rows = [
        ["DINOv3 ViT-S+/16", "Linear Probe", "95.58%", "200 ms"],
        ["EfficientNet-B0",  "Linear Probe", "93.49%", "101 ms"],
        ["ResNet-50",        "Linear Probe", "92.56%", "249 ms"],
        ["MobileNet-V3-L",   "Linear Probe", "91.44%",  "57 ms"],
        ["DINOv3 ViT-S+/16", "SimpleShot",   "88.31%", "200 ms"],
    ]
    widths   = [2.1, 1.5, 1.1, 1.0]
    x_starts = [0.3, 2.4, 3.9, 5.0]
    row_h = 0.5

    for j, (h, x, w) in enumerate(zip(headers, x_starts, widths)):
        add_rect(slide, x, 2.2, w, row_h, GREEN_MID)
        add_text_box(slide, h, x, 2.2, w, row_h,
                     font_size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    for i, row in enumerate(rows):
        bg = RGBColor(0xE8, 0xF5, 0xE9) if i == 0 else GREY_LIGHT
        y = 2.7 + i * row_h
        for j, (cell, x, w) in enumerate(zip(row, x_starts, widths)):
            add_rect(slide, x, y, w, row_h, bg)
            add_text_box(slide, cell, x, y, w, row_h,
                         font_size=12, bold=(i == 0), color=CHARCOAL, align=PP_ALIGN.CENTER)

    # Accuracy-vs-latency scatter plot placeholder — right of table
    add_figure_placeholder(slide,
        6.2, 2.2, 3.5, 3.1,
        "Fig 4: LP accuracy vs. RPi latency\nscatter plot (4 backbones)\n"
        "DINOv3 in dominant region (high accuracy, within budget)",
        "Fig 4")

    add_bullet_box(slide, "Why DINOv3 Wins",
        ["• Self-supervised pretraining → richer, more transferable features than supervised ImageNet",
         "• LP learns discriminative boundaries vs. SimpleShot's single class centroid",
         "• 2.09 pp edge over EfficientNet-B0 with only 99 ms extra latency",
         "• All four backbones well under 2-second real-time budget"],
        0.3, 5.5, 9.4, 1.4, bg_color=GREY_LIGHT, bullet_size=13)


def slide_results_baseline(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment B — Baseline Performance",
                   "k-shot, n-way, and query aggregation sweeps")

    # Three cards
    data = [
        ("k-shot Sweep",
         ["k=1  →  48.46%",
          "k=3  →  77.58%",
          "k=5  →  87.62%",
          "k=10 →  95.58%  ✓ canonical",
          "k=20 →  97.73%"],
         "Diminishing returns beyond k=10;\nsweet spot is 10 images/species"),
        ("n-way Sweep",
         ["3-way  →  98.83%",
          "5-way  →  97.70%",
          "10-way →  96.10%",
          "13-way →  95.58%  ✓ canonical"],
         "Accuracy range only 3.25 pp across full 3→13 species"),
        ("Query Aggregation",
         ["q=5, no agg  → 72.60%",
          "q=5, with agg → 95.58%  ✓",
          "q=10, with agg → 97.96%"],
         "Aggregation: +22.98 pp at q=5.\nEach view adds orthogonal signal"),
    ]

    for i, (title, bullets, note) in enumerate(data):
        x = 0.3 + i * 3.2
        add_bullet_box(slide, title, bullets, x, 1.35, 2.95, 3.6,
                       bg_color=GREY_LIGHT, bullet_size=13)
        add_rect(slide, x, 5.05, 2.95, 0.85, GREEN_DARK)
        add_text_box(slide, note, x + 0.1, 5.1, 2.75, 0.8,
                     font_size=11, color=WHITE)

    add_rect(slide, 0.3, 6.1, 9.4, 0.6, GREEN_MID)
    add_text_box(slide,
        "Canonical operating point: 13-way · k=10 · q=5 aggregated",
        0.3, 6.1, 9.4, 0.6,
        font_size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)


def slide_results_lolo(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment C — Leave-One-Location-Out (LOLO)",
                   "Simulates unseen deployment site — most realistic field scenario")

    add_stat_card(slide, "72.59%", "Mean LOLO Accuracy\n(36 folds)", 0.3, 1.35, 2.5, 1.2,
                  stat_color=AMBER)
    add_stat_card(slide, "95.58%", "Site-Local Accuracy\n(Experiment A)", 3.1, 1.35, 2.5, 1.2)
    add_stat_card(slide, "29.60 pp", "Fold Std Dev\n(high variability)", 5.9, 1.35, 2.5, 1.2,
                  stat_color=AMBER)
    add_stat_card(slide, "98.25%", "Best Species\n(Budha belly)", 8.0, 1.35, 1.75, 1.2)

    # Left: failure mode analysis
    add_bullet_box(slide, "Three Identified Failure Modes",
        ["Tinik (55.21%) — intra-class polymorphism:\n"
         "  thorn-bearing specimens only at one site; no thorn-prototype\n"
         "  when held out. Fix: register both morphological variants.",
         "Bangto (53.11%) — geographic data concentration:\n"
         "  70% of images from one location; other three folds score\n"
         "  11–38%. Fix: collect from more sites.",
         "Green-Tiring (57.31%) — single-site visual mismatch:\n"
         "  leaf-covered internodes at bontol-taramnan absent elsewhere;\n"
         "  0.0% when held out. Fix: register that condition."],
        0.3, 2.8, 5.1, 3.0,
        bg_color=GREY_LIGHT, bullet_size=12)

    # Right: per-species bar chart placeholder
    add_figure_placeholder(slide,
        5.55, 2.8, 4.15, 3.0,
        "Fig X: Per-species LOLO mean accuracy with error bars\n"
        "(seed std across 20 random gallery seeds)\n"
        "Ordered by mean accuracy, k=20",
        "Fig X (LOLO per-species)")

    add_text_box(slide,
        "Key insight: LOLO is a lower bound. Failure modes are identifiable, species-specific, and fixable with targeted registrations.",
        0.3, 6.0, 9.4, 0.68,
        font_size=13, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER)


def slide_results_gallery(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment D — Gallery Gap Healing",
                   "How does adding more/better images improve LOLO accuracy?")

    # Three gap types
    gaps = [
        ("Quantity Gap",
         ["k=1  →  27.3%",
          "k=3  →  59.9%",
          "k=10 →  67.6%",
          "k=20 →  72.5%",
          "k=30 →  79.6%  (peak)",
          "k=50 →  78.2%  (slight decline)"],
         "More images = better, up to k≈30"),
        ("View Diversity Gap",
         ["whole_only  → 32.0%  (worst)",
          "leaf_only   → 46.6%",
          "node_only   → 63.0%",
          "random_k    → 70.5%",
          "part_balanced → 72.6%  (best)"],
         "Avoid single-part galleries;\nrandom multi-part nearly as good"),
        ("Location Diversity Gap",
         ["max_locs=1  → 61.7%",
          "max_locs=2  → 62.4%",
          "max_locs=all → 68.0%"],
         "More locations help, but less than\nincreasing quantity"),
    ]

    for i, (title, bullets, note) in enumerate(gaps):
        x = 0.3 + i * 3.2
        add_bullet_box(slide, title, bullets, x, 1.35, 2.95, 2.95,
                       bg_color=GREY_LIGHT, bullet_size=13)
        add_rect(slide, x, 4.4, 2.95, 0.65, GREEN_DARK)
        add_text_box(slide, note, x + 0.1, 4.45, 2.75, 0.6,
                     font_size=11, color=WHITE)

    # Quantity curve figure placeholder — full width at bottom
    add_figure_placeholder(slide,
        0.3, 5.2, 9.4, 1.75,
        "Fig X: LOLO mean accuracy vs. gallery size k (k=1 to k=50) — "
        "quantity gap curve showing steep initial gain and plateau at k≈30 (79.6%)",
        "Fig X (quantity gap curve)")


def slide_results_robustness(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment E — Camera Robustness",
                   "9 photometric profiles applied to query images only (gallery always clean)")

    profiles = [
        ("Warm White Balance", "+0.64 pp", GREEN_MID),
        ("Overexposed", "+0.81 pp", GREEN_MID),
        ("Low Dynamic Range", "+0.20 pp", GREEN_MID),
        ("Cool White Balance", "−1.18 pp", GREEN_MID),
        ("Soft Lens", "−3.24 pp", AMBER),
        ("Desaturated", "−3.81 pp", AMBER),
        ("Low Quality (combo)", "−8.70 pp", RGBColor(0xC6, 0x28, 0x28)),
        ("Noisy Sensor", "−9.96 pp", RGBColor(0xC6, 0x28, 0x28)),
        ("Low Light", "−11.23 pp", RGBColor(0xC6, 0x28, 0x28)),
    ]

    add_text_box(slide, "Baseline: 65.76%", 0.3, 1.35, 2.5, 0.45,
                 font_size=13, bold=True, color=GREEN_DARK)

    # 9 profiles in 3-col × 3-row grid, left 5.8"
    for i, (name, delta, color) in enumerate(profiles):
        row = i // 3
        col = i % 3
        x = 0.3 + col * 1.85
        y = 1.9 + row * 0.88
        add_rect(slide, x, y, 1.75, 0.75, GREY_LIGHT)
        add_rect(slide, x, y, 0.1, 0.75, color)
        add_text_box(slide, name, x + 0.15, y + 0.05, 1.5, 0.35,
                     font_size=11, color=CHARCOAL)
        add_text_box(slide, delta, x + 0.15, y + 0.42, 1.5, 0.28,
                     font_size=11, bold=True, color=color)

    # Bar chart placeholder — right column
    add_figure_placeholder(slide,
        5.95, 1.9, 3.75, 2.66,
        "Fig X: Accuracy delta per photometric profile\n"
        "(bar chart vs. baseline 65.76%,\ngreen = safe zone, red = degraded)",
        "Fig X (robustness bars)")

    add_bullet_box(slide, "Key Finding",
        ["• White balance + exposure (= real inter-device range): within ±1.2 pp — safe zone",
         "• Noise, blur, low-light: −9 to −11 pp — corrupt patch textures before attention",
         "• Cross-device mixing already in LOLO baseline; natural variation is in the safe zone",
         "• Recommendation: image quality feedback at capture for low-light conditions"],
        0.3, 5.72, 9.4, 1.2, bg_color=GREY_LIGHT, bullet_size=13)


def slide_results_ood(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment F — Unregistered Species Rejection",
                   "Does the system correctly say 'I don't know this one'?")

    add_stat_card(slide, "87.72%", "OOD Recall\n(reject unregistered species)", 0.3, 1.35, 3.0, 1.3)
    add_stat_card(slide, "5% target\n7.41% actual", "False Rejection Rate\n(reject valid species)",
                  3.6, 1.35, 3.0, 1.3, stat_color=AMBER)
    add_stat_card(slide, "13", "Registered Species\nat evaluation", 6.9, 1.35, 2.8, 1.3)

    add_bullet_box(slide, "How the Rejection Gate Works",
        ["• Maximum Softmax Probability (MSP): OOD score = 1 − max(softmax(logits))",
         "• High score = model is uncertain = likely unregistered species",
         "• Threshold τ calibrated to target ≤5% false rejection on registered species",
         "• Threshold is recalibrated every time a new species is registered"],
        0.3, 2.9, 9.4, 1.95, bg_color=GREY_LIGHT, bullet_size=13)

    # Scalability study — left text, right figure
    add_bullet_box(slide, "Scalability Study (n_known sweep)",
        ["• 74–84% OOD recall across 3–9 registered species — stable",
         "• Instability at 11–12 is a measurement artifact: too few\n"
         "  OOD test cases remain, not a gate failure",
         "• Threshold recalibration on new registrations is in the\n"
         "  deployed workflow already"],
        0.3, 5.0, 5.55, 1.85, bg_color=GREY_LIGHT, bullet_size=13)

    add_figure_placeholder(slide,
        6.05, 5.0, 3.65, 1.85,
        "Fig X: OOD recall vs. n_known (3→12 species)\nshowing plateau at 74–84%",
        "Fig X (n_known recall)")


def slide_results_scalability(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment G — Inference Scalability",
                   "Can the system scale to 100 species × 300 images on RPi CM5?")

    add_stat_card(slide, "9.86 s", "Registration latency\n100 sp × 300 imgs on RPi", 0.3, 1.35, 3.1, 1.3)
    add_stat_card(slide, "0.60 ms", "Query session latency\n50 images × 100 species", 3.7, 1.35, 3.1, 1.3)
    add_stat_card(slide, "~200 ms", "Backbone inference\nper image (fixed cost)", 7.1, 1.35, 2.6, 1.3)

    add_rect(slide, 0.3, 2.9, 9.4, 0.65, GREEN_DARK)
    add_text_box(slide, "Both scenarios pass their budgets (10 min registration, 30 s query) with large margins.",
                 0.3, 2.9, 9.4, 0.65,
                 font_size=15, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    add_bullet_box(slide, "Why Per-Query Latency Doesn't Grow with Species Count",
        ["• The costly operation is backbone forward pass (~200 ms/image)",
         "• Embeddings are computed once at registration time and stored in SQLite",
         "• At query time, only LP forward pass + MSP gate runs — 384-dim vectors, trivial cost",
         "• Adding 100 more species adds 100 × 300 = 30,000 stored vectors but zero extra\n"
         "  backbone calls at query time",
         "• This embedding-first design is the key architectural justification for incremental\n"
         "  registration as the primary improvement mechanism"],
        0.3, 3.75, 9.4, 3.0, bg_color=GREY_LIGHT, bullet_size=13)


def slide_results_field(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Experiment H — Field Deployment Validation",
                   "14 sessions across 10 on-campus locations using the deployed device")

    add_stat_card(slide, "78.57%", "Session Accuracy\n(11/14 correct)", 0.3, 1.35, 2.3, 1.2)
    add_stat_card(slide, "84.62%", "Recall\n(TP / TP+FN)", 2.9, 1.35, 2.3, 1.2)
    add_stat_card(slide, "91.67%", "Precision\n(TP / TP+FP)", 5.5, 1.35, 2.3, 1.2)
    add_stat_card(slide, "6.2", "Avg images\nper session", 8.1, 1.35, 1.6, 1.2)

    # Session breakdown — left column
    add_bullet_box(slide, "Session Breakdown",
        ["• 11 True Positives — correct identification returned",
         "• 1 False Positive — Yellow Tiring at Bamboo Center\n"
         "  (different individual, misidentified)",
         "• 2 False Negatives — Unlabeled Sp. 2 and Buddha Belly\n"
         "  rejected by OOD gate (conservative, no forced wrong answer)",
         "• CEA, Library, Bamboo Center, CMG, CIT, Paghiusa,\n"
         "  Center Gate, Main Gate, Canteen, CMS · 2:31–4:40 PM"],
        0.3, 2.8, 5.2, 2.75, bg_color=GREY_LIGHT, bullet_size=13)

    # Device-in-use photo placeholder — right column
    add_figure_placeholder(slide,
        5.65, 2.8, 4.05, 2.75,
        "Photo: BamboID device in use during field session\n"
        "(researcher photographing bamboo specimen on campus)",
        "Field Photo")

    add_text_box(slide,
        "78.57% field accuracy is consistent with LOLO lower bound (72.59%) — "
        "campus sessions sit between site-local ceiling (95.58%) and fully unseen-location floor (72.59%).",
        0.3, 5.78, 9.4, 0.72,
        font_size=12, color=GREY_MED, align=PP_ALIGN.CENTER)


def slide_results_summary(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Results at a Glance",
                   "All 8 experiments — key numbers")

    rows = [
        ("A", "Model Selection",       "DINOv3 ViT-S+/16 LP",     "95.58%",      "200 ms"),
        ("B", "Baseline Performance",  "k=10, q=5 aggregated",    "95.58%",      "canonical"),
        ("C", "LOLO (unseen sites)",   "k=20, 36 folds",          "72.59%",      "lower bound"),
        ("D", "Gallery Gap Healing",   "k=30 quantity peak",       "79.6%",       "LOLO frame"),
        ("E", "Camera Robustness",     "9 photometric profiles",  "±1.2 pp safe", "−11 pp low-light"),
        ("F", "OOD Rejection",         "MSP @ 5% FRR target",     "87.72% recall","7.41% FRR"),
        ("G", "Inference Scalability", "100 sp × 300 imgs",       "9.86 s reg",   "0.60 ms query"),
        ("H", "Field Deployment",      "14 sessions, 10 sites",   "78.57%",       "84.62% recall"),
    ]

    cols = ["Exp", "Experiment", "Setup", "Primary Result", "Note"]
    widths = [0.45, 2.2, 2.3, 2.25, 2.2]
    xs = [0.3, 0.75, 2.95, 5.25, 7.5]
    row_h = 0.55

    for j, (h, x, w) in enumerate(zip(cols, xs, widths)):
        add_rect(slide, x, 1.35, w, 0.45, GREEN_DARK)
        add_text_box(slide, h, x, 1.35, w, 0.45,
                     font_size=12, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    highlight_rows = {0, 2, 7}
    for i, row in enumerate(rows):
        bg = RGBColor(0xE8, 0xF5, 0xE9) if i in highlight_rows else GREY_LIGHT
        y = 1.8 + i * row_h
        for j, (cell, x, w) in enumerate(zip(row, xs, widths)):
            add_rect(slide, x, y, w, row_h, bg)
            add_text_box(slide, cell, x + 0.04, y, w - 0.08, row_h,
                         font_size=11, color=CHARCOAL, align=PP_ALIGN.CENTER)


def slide_conclusions(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Conclusions")

    points = [
        ("System Meets All Objectives",
         "A fully offline, handheld device for bamboo identification has been built and validated. "
         "It integrates hardware, ML pipeline, few-shot registration, and an embedded knowledgebase."),
        ("Accuracy Target Achieved Under Site-Local Conditions",
         "95.58% accuracy at the canonical operating point (k=10, q=5 aggregated). "
         "The DINOv3 ViT-S+/16 + Linear Probe is the best-performing and most efficient architecture."),
        ("Known Performance Boundary for Unseen Locations",
         "72.59% LOLO — a meaningful lower bound, not a ceiling. "
         "Failure modes are identifiable and species-specific; each can be fixed with targeted image collection."),
        ("Incremental Registration Is the Core Improvement Mechanism",
         "Adding images improves accuracy predictably (k=1→27% to k=30→79.6%). "
         "The system is designed to get better over time — not a static classifier."),
        ("Open-Set Gate Prevents Forced Misidentification",
         "87.72% OOD recall at 5% FRR. The system says 'cannot identify' rather than guessing wrong. "
         "Threshold recalibrates automatically on each new registration."),
    ]

    for i, (title, body) in enumerate(points):
        y = 1.35 + i * 1.05
        add_rect(slide, 0.3, y, 0.08, 0.82, GREEN_MID)
        add_text_box(slide, title, 0.55, y, 9.1, 0.38,
                     font_size=14, bold=True, color=GREEN_DARK)
        add_text_box(slide, body, 0.55, y + 0.38, 9.1, 0.44,
                     font_size=12, color=CHARCOAL)


def slide_recommendations(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Recommendations")

    recs = [
        ("Targeted Data Collection",
         "Prioritize underrepresented species across multiple locations — especially Bangto (3 more sites), "
         "Tinik (both morphotypes), and Green-Tiring (leaf-covered internode variant)."),
        ("Structured Registration Guidance",
         "Build a guided capture interface that prompts experts to photograph all four part types "
         "(node, internode, leaf, whole) before allowing registration to complete."),
        ("Image Quality Feedback at Capture",
         "Integrate blur and exposure detection during image submission. Flag images below quality "
         "threshold before they enter the gallery. Consider auxiliary lighting for low-light conditions."),
        ("Multi-Device Gallery Expansion",
         "Implement optional WiFi-based gallery synchronization between devices using compressed "
         "embeddings (not raw images). Enables collaborative knowledgebase growth across "
         "field teams and institutions — already partially implemented in current hardware codebase."),
        ("System Expansion",
         "Integrate automated species documentation, linkage with biodiversity databases (e.g., GBIF), "
         "and decision-support tools for bamboo utilization to extend beyond identification."),
    ]

    for i, (title, body) in enumerate(recs):
        y = 1.35 + i * 1.05
        add_rect(slide, 0.3, y, 0.55, 0.82, GREEN_MID)
        add_text_box(slide, str(i+1), 0.3, y, 0.55, 0.82,
                     font_size=20, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, title, 1.0, y, 8.7, 0.38,
                     font_size=14, bold=True, color=GREEN_DARK)
        add_text_box(slide, body, 1.0, y + 0.38, 8.7, 0.44,
                     font_size=12, color=CHARCOAL)


def slide_gallery_quality(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Recommendation: Gallery Quality Monitoring",
                   "Making the state of the gallery transparent and actionable for both roles")

    # Expert column
    add_rect(slide, 0.3, 1.35, 4.55, 0.5, GREEN_DARK)
    add_text_box(slide, "👩‍🔬  For Experts — Diagnostic View",
                 0.3, 1.35, 4.55, 0.5,
                 font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_bullet_box(slide, None,
        ["• Per-species image count — flag sparse galleries",
         "• Per-part-type coverage — detect single-part registrations\n"
         "  (e.g. 'all internodes, no leaves')",
         "• Distinct collection sites per species — highlight\n"
         "  geographically concentrated galleries",
         "• Actionable: experts know exactly where new\n"
         "  registrations will have the most impact"],
        0.3, 1.95, 4.55, 3.1,
        bg_color=GREY_LIGHT, bullet_size=13)

    add_rect(slide, 0.3, 5.15, 4.55, 1.0, RGBColor(0xE8, 0xF5, 0xE9))
    add_text_box(slide, "Example indicator:",
                 0.45, 5.2, 4.3, 0.3, font_size=11, bold=True, color=GREEN_DARK)
    add_text_box(slide,
        "Bangto  ●●○○○  Weak  — 4 imgs · 1 site · node only\n"
        "Botong  ●●●●●  Ready — 28 imgs · 5 sites · all parts",
        0.45, 5.5, 4.3, 0.6, font_size=11, color=CHARCOAL)

    # Non-expert column
    add_rect(slide, 5.15, 1.35, 4.55, 0.5, GREEN_MID)
    add_text_box(slide, "👤  For General Users — Expectation Setting",
                 5.15, 1.35, 4.55, 0.5,
                 font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_bullet_box(slide, None,
        ["• Species coverage summary — which species are\n"
         "  registered vs. pending",
         "• Per-species support count — visible before submitting\n"
         "  a query",
         "• Reduces confusion when the rejection gate fires or\n"
         "  confidence is low: user can see the gallery is sparse",
         "• Appropriate expectation before attempting ID in\n"
         "  under-registered areas"],
        5.15, 1.95, 4.55, 3.1,
        bg_color=GREY_LIGHT, bullet_size=13)

    add_rect(slide, 5.15, 5.15, 4.55, 1.0, RGBColor(0xE8, 0xF5, 0xE9))
    add_text_box(slide, "Example summary:",
                 5.3, 5.2, 4.3, 0.3, font_size=11, bold=True, color=GREEN_DARK)
    add_text_box(slide,
        "Gallery: 9 of 13 species ready · 3 fair · 1 weak\n"
        "Tap a species to see how many reference images it has.",
        5.3, 5.5, 4.3, 0.6, font_size=11, color=CHARCOAL)

    add_text_box(slide,
        "Together these features make the gallery's state transparent and actionable — "
        "supporting the system's incremental improvement design.",
        0.3, 6.3, 9.4, 0.6,
        font_size=12, bold=True, color=GREEN_DARK, align=PP_ALIGN.CENTER)


def slide_multi_device(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, WHITE)
    content_header(slide, "Recommendation: Multi-Device Collaborative Gallery Expansion",
                   "Accelerate gallery growth across institutions and field teams without a central server")

    # Motivation strip
    add_rect(slide, 0.3, 1.35, 9.4, 0.6, GREEN_DARK)
    add_text_box(slide,
        "Root cause of LOLO accuracy gap (72.59%) → gallery size and geographic diversity.\n"
        "The fastest fix is to pool embeddings across multiple devices and teams.",
        0.4, 1.37, 9.2, 0.58,
        font_size=12, color=WHITE, align=PP_ALIGN.CENTER)

    # Flow diagram: 3 boxes with arrows
    flow = [
        ("📤  Export", "Expert taps Export.\nSystem serializes all\nspecies embeddings →\ngallery.json pushed\nto GitHub repo."),
        ("☁️  GitHub Repo", "gallery.json stores\n384-dim embeddings\n(no raw images).\nPublic or private.\nHuman-readable\nREADME auto-generated."),
        ("📥  Import & Merge", "Any device imports\nfrom repo URL.\nNew species created;\nexisting species embeddings\nmerged + deduplicated.\nClassifier refits instantly."),
    ]
    for i, (title, body) in enumerate(flow):
        x = 0.3 + i * 3.25
        add_rect(slide, x, 2.1, 3.0, 2.9, GREY_LIGHT)
        add_rect(slide, x, 2.1, 3.0, 0.5, GREEN_MID)
        add_text_box(slide, title, x, 2.1, 3.0, 0.5,
                     font_size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        add_text_box(slide, body, x + 0.12, 2.68, 2.76, 2.28,
                     font_size=12, color=CHARCOAL)
    for i in range(2):
        add_text_box(slide, "→", 3.28 + i * 3.25, 3.32, 0.27, 0.45,
                     font_size=22, bold=True, color=GREEN_MID, align=PP_ALIGN.CENTER)

    # Key design choice + status
    add_bullet_box(slide, "Why Embeddings, Not Images",
        ["• gallery.json is compact — 384 floats per image vs. ~300 KB JPEG; syncing 300 images ≈ 450 KB",
         "• No privacy concern — raw plant photos never leave the capturing device",
         "• Deduplication: re-importing the same repo twice is idempotent (np.unique on rounded rows)",
         "• Metadata policy: new species gets imported metadata; existing species keeps its own"],
        0.3, 5.15, 5.55, 1.7, bg_color=GREY_LIGHT, bullet_size=13)

    add_rect(slide, 6.1, 5.15, 3.6, 1.7, RGBColor(0xE8, 0xF5, 0xE9))
    add_text_box(slide, "Implementation Status",
                 6.2, 5.2, 3.4, 0.35, font_size=13, bold=True, color=GREEN_DARK)
    add_text_box(slide,
        "✅  Export + README push\n"
        "✅  Import + merge + dedup\n"
        "✅  Sync Gallery screen (drawer nav)\n"
        "✅  Token + repo URL persisted in DB",
        6.2, 5.55, 3.4, 1.2, font_size=12, color=CHARCOAL)


def slide_thank_you(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    set_bg(slide, GREEN_DARK)
    add_rect(slide, 0, 0, 10, 0.08, GREEN_LIGHT)

    add_text_box(slide, "Thank You", 0.5, 1.5, 9.0, 1.2,
                 font_size=52, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    add_rect(slide, 2.5, 2.85, 5.0, 0.05, GREEN_LIGHT)
    add_text_box(slide, "Questions & Discussion", 0.5, 3.05, 9.0, 0.7,
                 font_size=24, color=GREEN_LIGHT, align=PP_ALIGN.CENTER)

    add_bullet_box(slide, None,
        ["Development of Bamboo Species Recognition System Using Machine Learning",
         "Magro · Barte · Aguillon · Openio · Tubale",
         "University of Antique · College of Engineering and Architecture · 2026"],
        1.5, 4.2, 7.0, 1.5,
        title_color=WHITE, bullet_color=CREAM, bullet_size=14)

    add_rect(slide, 0, 6.9, 10, 0.1, GREEN_MID)


# ── Build ──────────────────────────────────────────────────────────────────────

def main():
    prs = Presentation()
    prs.slide_width  = Inches(10)
    prs.slide_height = Inches(7.5)

    slide_title(prs)

    # Introduction
    slide_section_divider(prs, "01", "Introduction", "Context and motivation")
    slide_intro(prs)
    slide_problem(prs)
    slide_objectives(prs)

    # Solution
    slide_section_divider(prs, "02", "Solution", "BamboID — system design")
    slide_solution_overview(prs)
    slide_architecture(prs)
    slide_dataset(prs)

    # Results
    slide_section_divider(prs, "03", "Results", "8 experiments · Bamboo FSL evaluation")
    slide_results_summary(prs)
    slide_results_model(prs)
    slide_results_baseline(prs)
    slide_results_lolo(prs)
    slide_results_gallery(prs)
    slide_results_robustness(prs)
    slide_results_ood(prs)
    slide_results_scalability(prs)
    slide_results_field(prs)

    # Conclusions + Recommendations
    slide_section_divider(prs, "04", "Conclusions & Recommendations")
    slide_conclusions(prs)
    slide_multi_device(prs)
    slide_gallery_quality(prs)
    slide_recommendations(prs)

    slide_thank_you(prs)

    out = "BamboID_Defense_Presentation_v4.pptx"
    prs.save(out)
    print(f"Saved: {out}  ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
