#!/usr/bin/env python3
"""Generate BamboID pitch deck PPTX for NextGen Innovation Cup 2026."""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE as MSO
import os, sys

OUT = os.path.join(os.path.dirname(__file__), "..", "BamboID_PitchDeck_NextGen2026.pptx")

# ── Slide dimensions (16:9) ──────────────────────────
PW = Inches(13.333)
PH = Inches(7.5)

# ── Layout constants ─────────────────────────────────
M        = Inches(0.65)
CW       = PW - 2 * M
TITLE_TOP = Inches(0.85)
DIV_TOP   = Inches(1.80)
BODY_TOP  = Inches(2.05)
BODY_H    = PH - BODY_TOP - Inches(0.35)

# ── Palette ───────────────────────────────────────────
BG      = RGBColor( 10,  22,  14)
BG_PROB = RGBColor( 26,  10,  10)
BG_TECH = RGBColor( 10,  10,  28)
BG_IMP  = RGBColor( 20,  10,  26)
G900    = RGBColor( 27,  67,  50)
G700    = RGBColor( 64, 145, 108)
G600    = RGBColor( 82, 183, 136)
G400    = RGBColor(149, 213, 178)
WHITE   = RGBColor(255, 255, 255)
MUTED   = RGBColor(150, 175, 160)
DIM     = RGBColor(110, 130, 118)
AMBER   = RGBColor(245, 166,  35)
RED_ACC = RGBColor(255, 138, 148)
CARD_BG = RGBColor( 25,  45,  32)
CARD_BD = RGBColor( 55,  85,  65)
ALT_BG  = RGBColor( 18,  32,  22)
FONT    = "Calibri"

# ═══════════════════════════════════════════
#  PRIMITIVES
# ═══════════════════════════════════════════

def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])

def bg(sl, color):
    f = sl.background.fill
    f.solid(); f.fore_color.rgb = color

def rect(sl, l, t, w, h, fill=None, border=None, bw=Pt(0.5), round_=False):
    st = MSO.ROUNDED_RECTANGLE if round_ else MSO.RECTANGLE
    sh = sl.shapes.add_shape(st, int(l), int(t), int(w), int(h))
    if round_:
        try: sh.adjustments[0] = 0.05
        except Exception: pass
    sh.fill.solid() if fill else sh.fill.background()
    if fill: sh.fill.fore_color.rgb = fill
    if border:
        sh.line.color.rgb = border; sh.line.width = bw
    else:
        sh.line.fill.background()
    return sh

def tx(sl, text, l, t, w, h, sz=14, bold=False,
       col=WHITE, align=PP_ALIGN.LEFT, italic=False):
    b  = sl.shapes.add_textbox(int(l), int(t), int(w), int(h))
    tf = b.text_frame; tf.word_wrap = True
    p  = tf.paragraphs[0]; p.alignment = align
    r  = p.add_run()
    r.text = text; r.font.name = FONT
    r.font.size = Pt(sz); r.font.bold = bold
    r.font.italic = italic; r.font.color.rgb = col
    return b

def tx2(sl, lines, l, t, w, h, default_align=PP_ALIGN.LEFT):
    b  = sl.shapes.add_textbox(int(l), int(t), int(w), int(h))
    tf = b.text_frame; tf.word_wrap = True
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = ln.get("align", default_align)
        if "sp_before" in ln: p.space_before = Pt(ln["sp_before"])
        if "sp_after"  in ln: p.space_after  = Pt(ln["sp_after"])
        r = p.add_run()
        r.text = ln.get("text", ""); r.font.name = FONT
        r.font.size  = Pt(ln.get("sz", 14))
        r.font.bold  = ln.get("bold", False)
        r.font.italic = ln.get("italic", False)
        r.font.color.rgb = ln.get("col", WHITE)
    return b

def tag(sl, label, l=None, t=None):
    l = M if l is None else l
    t = Inches(0.38) if t is None else t
    b = rect(sl, l, t, Inches(2.4), Inches(0.28),
             fill=RGBColor(18, 48, 32), border=G600, bw=Pt(0.75), round_=True)
    tf = b.text_frame; tf.word_wrap = False
    p  = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r  = p.add_run()
    r.text = label.upper(); r.font.name = FONT
    r.font.size = Pt(9); r.font.bold = True; r.font.color.rgb = G600

def div(sl, l=None, t=None, w=Inches(0.55)):
    l = M if l is None else l
    t = DIV_TOP if t is None else t
    s = sl.shapes.add_shape(MSO.RECTANGLE, int(l), int(t), int(w), int(Pt(3)))
    s.fill.solid(); s.fill.fore_color.rgb = G600
    s.line.fill.background()

def stat_card(sl, l, t, w, h, num, lbl, ncol=G400):
    rect(sl, l, t, w, h, fill=CARD_BG, border=CARD_BD, bw=Pt(0.5), round_=True)
    tx(sl, num, l, t + Inches(0.2), w, Inches(0.65),
       sz=32, bold=True, col=ncol, align=PP_ALIGN.CENTER)
    tx(sl, lbl, l, t + Inches(0.9), w, Inches(0.4),
       sz=10, col=DIM, align=PP_ALIGN.CENTER)

def info_card(sl, l, t, w, h, title, body, tcol=G400):
    rect(sl, l, t, w, h, fill=CARD_BG, border=CARD_BD, round_=True)
    tx(sl, title, l + Inches(0.2), t + Inches(0.18),
       w - Inches(0.4), Inches(0.35), sz=13, bold=True, col=tcol)
    tx(sl, body,  l + Inches(0.2), t + Inches(0.57),
       w - Inches(0.4), h - Inches(0.65), sz=12, col=MUTED)

def pbar(sl, l, t, label, val_str, pct, w=Inches(5.5)):
    lh = Inches(0.22)
    tx(sl, label,   l,              t, w * 0.72, lh, sz=11, col=MUTED)
    tx(sl, val_str, l + w * 0.74,   t, w * 0.26, lh, sz=11, col=G400, align=PP_ALIGN.RIGHT)
    bh = Pt(6)
    bt = t + lh + Inches(0.04)
    s1 = sl.shapes.add_shape(MSO.RECTANGLE, int(l), int(bt), int(w), int(bh))
    s1.fill.solid(); s1.fill.fore_color.rgb = RGBColor(35,55,43); s1.line.fill.background()
    fw = max(int(w * min(pct / 100.0, 1.0)), 1)
    s2 = sl.shapes.add_shape(MSO.RECTANGLE, int(l), int(bt), fw, int(bh))
    s2.fill.solid(); s2.fill.fore_color.rgb = G600; s2.line.fill.background()

def check_row(sl, l, t, w, icon, title, body):
    tx(sl, icon, l, t, Inches(0.38), Inches(0.5), sz=16)
    tx2(sl, [
        {"text": title, "sz": 13, "bold": True, "col": WHITE, "sp_after": 1},
        {"text": body,  "sz": 11, "col": MUTED},
    ], l + Inches(0.42), t, w - Inches(0.42), Inches(0.55))


# ═══════════════════════════════════════════
#  PRESENTATION
# ═══════════════════════════════════════════
prs = Presentation()
prs.slide_width  = PW
prs.slide_height = PH


# ─────────────────────────────────────────────────────
# SLIDE 1 — TITLE
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

# Right accent panel
rect(s, Inches(8.8), 0, Inches(4.6), PH, fill=RGBColor(14, 30, 20))

tag(s, "NextGen Innovation Cup 2026")

# Title
tx(s, "BamboID", M, Inches(0.75), Inches(7.5), Inches(1.3),
   sz=78, bold=True, col=WHITE)
tx(s, "Portable · Offline · AI-Powered Bamboo Species Recognition",
   M, Inches(2.1), CW * 0.65, Inches(0.5), sz=16, col=MUTED)
div(s, M, Inches(2.72), Inches(0.65))

# Stats row
sw = Inches(2.1); sh = Inches(1.3); sy = Inches(2.95); gap = Inches(0.3)
for i, (num, lbl, nc) in enumerate([
    ("95.6%", "Identification Accuracy", G400),
    ("13",    "Bamboo Species",          G400),
    ("0ms",   "Internet Required",       AMBER),
    ("200ms", "On-Device Latency",       G400),
]):
    stat_card(s, M + i * (sw + gap), sy, sw, sh, num, lbl, nc)

tx(s, "University of Antique  ·  BS Electronics Engineering  ·  2026",
   M, Inches(4.45), CW * 0.65, Inches(0.3), sz=11, col=DIM)
tx(s, "Magro  ·  Barte  ·  Aguillon  ·  Openio  ·  Tubale",
   M, Inches(4.78), CW * 0.65, Inches(0.3), sz=12, col=MUTED)

# Right device panel
rect(s, Inches(9.0), Inches(0.7), Inches(4.0), Inches(5.8),
     fill=RGBColor(16, 35, 22), border=G700, bw=Pt(1), round_=True)
tx(s, "🎋", Inches(9.0), Inches(1.1), Inches(4.0), Inches(1.8), sz=80, align=PP_ALIGN.CENTER)
tx(s, "BamboID", Inches(9.0), Inches(3.1), Inches(4.0), Inches(0.55),
   sz=26, bold=True, col=G400, align=PP_ALIGN.CENTER)
tx(s, "Raspberry Pi CM5 · 12MP Camera\n5\" Touchscreen · Battery-Powered",
   Inches(9.0), Inches(3.7), Inches(4.0), Inches(0.65),
   sz=11, col=DIM, align=PP_ALIGN.CENTER)
rect(s, Inches(9.4), Inches(4.45), Inches(3.2), Pt(1), fill=CARD_BD)
tx(s, "Fully Offline · No Internet · No Expert",
   Inches(9.0), Inches(4.6), Inches(4.0), Inches(0.4),
   sz=11, col=G600, align=PP_ALIGN.CENTER)


# ─────────────────────────────────────────────────────
# SLIDE 2 — THE PROBLEM
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG_PROB)

tag(s, "The Problem")
tx(s, "Bamboo is vital — but nobody knows which species is which.",
   M, TITLE_TOP, CW, Inches(0.85), sz=32, bold=True)
div(s)

cw = (CW - Inches(0.4)) / 3
cy = BODY_TOP; ch = Inches(2.4)
for i, (title, body) in enumerate([
    ("Misidentification Costs",
     "Farmers choose the wrong species for construction, food, or furniture — "
     "causing economic losses and product failures."),
    ("Expert Dependency",
     "Traditional identification needs trained taxonomists. "
     "Very few exist in Antique and none are available on-demand in remote areas."),
    ("Connectivity Gaps",
     "Remote bamboo groves have no internet. General plant apps require online "
     "servers and lack the specialization needed for bamboo."),
]):
    cx = M + i * (cw + Inches(0.2))
    rect(s, cx, cy, cw, ch, fill=RGBColor(40, 15, 15),
         border=RGBColor(160, 60, 70), bw=Pt(0.75), round_=True)
    tx(s, title, cx + Inches(0.2), cy + Inches(0.2),
       cw - Inches(0.4), Inches(0.38), sz=14, bold=True, col=RED_ACC)
    tx(s, body,  cx + Inches(0.2), cy + Inches(0.62),
       cw - Inches(0.4), ch - Inches(0.72), sz=12, col=MUTED)

# Quote strip
qy = cy + ch + Inches(0.25)
qh = Inches(1.2)
rect(s, M, qy, CW, qh, fill=RGBColor(20, 35, 25), border=G700, round_=True)
rect(s, M, qy, Inches(0.08), qh, fill=G600)
tx(s, '"Although bamboo is abundant in Antique, many residents are unfamiliar with the distinguishing '
      'characteristics of different species — leading to misidentification, inefficient resource '
      'utilization, and inappropriate material selection."',
   M + Inches(0.25), qy + Inches(0.2), CW - Inches(0.4), qh - Inches(0.35),
   sz=13, italic=True, col=MUTED)


# ─────────────────────────────────────────────────────
# SLIDE 3 — THE SOLUTION
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

tag(s, "Our Solution")
tx(s, "A handheld AI device that identifies bamboo — no internet, no expert.",
   M, TITLE_TOP, CW * 0.72, Inches(0.85), sz=32, bold=True)
div(s)

lw = CW * 0.54; rw = CW - lw - Inches(0.4); rx = M + lw + Inches(0.4)

items = [
    ("📷", "Point. Shoot. Identify.",
     "Capture culm or leaf photos. Results in under a second."),
    ("🧠", "AI-Powered Recognition",
     "DINOv3 Vision Transformer — same family as Meta's DINO research."),
    ("📴", "100% Offline",
     "No server, no SIM, no Wi-Fi. Everything runs on the device."),
    ("➕", "Register New Species Instantly",
     "Add a new species with 3–10 photos. No retraining, no coding required."),
    ("📖", "Built-in Knowledgebase",
     "Ecological profiles, uses, and morphological details stored on-device."),
    ("🔋", "Battery-Powered & Portable",
     "Designed for bamboo groves, not laboratories."),
]
iy = BODY_TOP + Inches(0.05)
for icon, title, body in items:
    check_row(s, M, iy, lw, icon, title, body)
    iy += Inches(0.62)

# Device card
rect(s, rx, BODY_TOP - Inches(0.1), rw, Inches(4.75),
     fill=RGBColor(15, 32, 20), border=G700, bw=Pt(0.75), round_=True)
tx(s, "🎋", rx, BODY_TOP + Inches(0.0), rw, Inches(1.5), sz=66, align=PP_ALIGN.CENTER)
tx(s, "BamboID", rx, BODY_TOP + Inches(1.6), rw, Inches(0.55),
   sz=24, bold=True, col=G400, align=PP_ALIGN.CENTER)
tx(s, "Raspberry Pi CM5 · 12MP Camera\n5\" Touch · Battery",
   rx, BODY_TOP + Inches(2.2), rw, Inches(0.55), sz=10, col=DIM, align=PP_ALIGN.CENTER)
rect(s, rx + Inches(0.3), BODY_TOP + Inches(2.85), rw - Inches(0.6), Pt(1), fill=CARD_BD)
tx(s, "200ms", rx, BODY_TOP + Inches(3.05), rw, Inches(0.6),
   sz=38, bold=True, col=WHITE, align=PP_ALIGN.CENTER)
tx(s, "inference latency on Raspberry Pi",
   rx, BODY_TOP + Inches(3.68), rw, Inches(0.35), sz=10, col=DIM, align=PP_ALIGN.CENTER)


# ─────────────────────────────────────────────────────
# SLIDE 4 — HOW IT WORKS
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG_TECH)

tag(s, "Technology")
tx(s, "Few-Shot Learning — the key innovation",
   M, TITLE_TOP, CW, Inches(0.75), sz=34, bold=True)
tx(s, "Conventional AI needs thousands of labeled images per species.  "
      "BamboID registers a new species with as few as 3–10 photos.",
   M, Inches(1.67), CW * 0.82, Inches(0.42), sz=14, col=MUTED)
div(s, M, Inches(2.15))

# Pipeline flow
steps = [
    ("📸", "Capture",        "12MP camera\nleaf / internode / node"),
    ("🧬", "DINOv3 Embed",   "ViT-S+/16\n384-dim CLS vector"),
    ("📚", "Gallery Match",  "Compare to\nregistered species"),
    ("🚦", "OOD Gate",       "Known or\nunknown species?"),
    ("✅", "Result",          "Name · Confidence\n· Uses"),
]
n   = len(steps)
aw  = Inches(0.22)
sw2 = (CW - aw * (n - 1)) / n
fh  = Inches(2.1)
fy  = Inches(2.35)
sx  = M

for i, (icon, title, body) in enumerate(steps):
    if i > 0:
        arrow = sl_shapes = s.shapes.add_shape(
            MSO.RECTANGLE, int(sx), int(fy + fh/2 - Pt(2)), int(aw), int(Pt(4)))
        arrow.fill.solid(); arrow.fill.fore_color.rgb = G700; arrow.line.fill.background()
        sx += aw
    rect(s, sx, fy, sw2, fh, fill=RGBColor(20, 20, 45),
         border=RGBColor(60, 70, 120), bw=Pt(0.5), round_=True)
    tx(s, icon,  sx, fy + Inches(0.15), sw2, Inches(0.5), sz=24, align=PP_ALIGN.CENTER)
    tx(s, title, sx, fy + Inches(0.73), sw2, Inches(0.38),
       sz=12, bold=True, col=G400, align=PP_ALIGN.CENTER)
    tx(s, body,  sx, fy + Inches(1.15), sw2, fh - Inches(1.2),
       sz=10, col=DIM, align=PP_ALIGN.CENTER)
    sx += sw2

# Two info cards
cy2 = fy + fh + Inches(0.3)
hw  = (CW - Inches(0.3)) / 2

info_card(s, M, cy2, hw, Inches(1.65),
          "DINOv3 Vision Transformer",
          "Self-supervised backbone — never retrained on bamboo. Naturally focuses on texture and "
          "structure, not background clutter. General features transfer perfectly to bamboo.",
          tcol=RGBColor(130, 170, 255))

info_card(s, M + hw + Inches(0.3), cy2, hw, Inches(1.65),
          "Open-Set Rejection (MSP Gate)",
          "When a user photographs an unregistered species, BamboID says \"I don't know\" instead "
          "of guessing wrong — critical for field trust. Achieves 84.5% recall on unknown species.",
          tcol=G400)


# ─────────────────────────────────────────────────────
# SLIDE 5 — RESULTS
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

tag(s, "Experimental Results")
tx(s, "Tested across 8 structured experiments on 2,111 real bamboo images.",
   M, TITLE_TOP, CW, Inches(0.7), sz=34, bold=True)
div(s)

lw2 = CW * 0.47; rw2 = CW - lw2 - Inches(0.45); rx2 = M + lw2 + Inches(0.45)

rows = [
    ["Canonical Pipeline (k=10, q=5)",  "95.58%"],
    ["Best Config (k=20, q=10 aggreg.)","97.96%"],
    ["Unseen Locations — LOLO",         "72.59%"],
    ["Gallery k=30 (more coverage)",    "79.6%"],
    ["OOD Unknown Species Recall",      "84.54%"],
    ["On-device Query Latency",         "200 ms"],
    ["Registration (30k embeddings)",   "9.86 s"],
]
hdr = ["Experiment", "Result"]
row_h = Inches(0.39)
cw_a  = lw2 * 0.65
cw_b  = lw2 * 0.35
# header
for c_idx, cell in enumerate([hdr[0], hdr[1]]):
    coff = cw_a if c_idx == 1 else 0
    rect(s, M + coff, BODY_TOP, cw_a if c_idx == 0 else cw_b, row_h, fill=G900)
    tx(s, cell, M + coff + Inches(0.1), BODY_TOP + Inches(0.07),
       (cw_a if c_idx == 0 else cw_b) - Inches(0.15), row_h,
       sz=11, bold=True, col=G400)

for r, (exp, res) in enumerate(rows):
    ry = BODY_TOP + (r + 1) * row_h
    rbg = CARD_BG if r % 2 == 0 else ALT_BG
    rect(s, M,          ry, cw_a, row_h, fill=rbg)
    rect(s, M + cw_a,   ry, cw_b, row_h, fill=RGBColor(16, 38, 26) if r % 2 == 0 else RGBColor(12, 28, 20))
    tx(s, exp, M + Inches(0.1), ry + Inches(0.07), cw_a - Inches(0.15), row_h, sz=12, col=WHITE)
    tx(s, res, M + cw_a + Inches(0.08), ry + Inches(0.07), cw_b - Inches(0.1), row_h,
       sz=12, bold=True, col=G600)

# Right: progress bars
tx(s, "Accuracy vs. Gallery Size (k-shot)",
   rx2, BODY_TOP, rw2, Inches(0.35), sz=12, bold=True, col=G400)

py = BODY_TOP + Inches(0.45)
for lbl, val, pct in [
    ("k = 1 image / species",   "48.5%", 48.5),
    ("k = 3 images / species",  "77.6%", 77.6),
    ("k = 5 images / species",  "87.6%", 87.6),
    ("k = 10  (canonical)",     "95.6%", 95.6),
    ("k = 20 images / species", "97.7%", 97.7),
]:
    pbar(s, rx2, py, lbl, val, pct, w=rw2)
    py += Inches(0.52)

# Insight box
ib_y = py + Inches(0.12)
ib_h = Inches(1.1)
rect(s, rx2, ib_y, rw2, ib_h, fill=RGBColor(38, 28, 8), border=AMBER, bw=Pt(0.5), round_=True)
tx(s, "Key Insight", rx2 + Inches(0.2), ib_y + Inches(0.12),
   rw2 - Inches(0.4), Inches(0.28), sz=10, bold=True, col=AMBER)
tx(s, "More gallery photos = higher accuracy.\nUsers continuously improve the system by registering more examples.",
   rx2 + Inches(0.2), ib_y + Inches(0.42), rw2 - Inches(0.4), Inches(0.6),
   sz=11, col=MUTED)


# ─────────────────────────────────────────────────────
# SLIDE 6 — FIELD VALIDATION
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, RGBColor(10, 20, 8))

tag(s, "Real-World Validation")
tx(s, "Deployed and tested on actual campus bamboo — no lab conditions.",
   M, TITLE_TOP, CW, Inches(0.7), sz=34, bold=True)
div(s)

# Stat row
n_cards = 5
sw3 = (CW - Inches(0.4)) / n_cards
sh3 = Inches(1.3)
sy3 = BODY_TOP
for i, (num, lbl, nc) in enumerate([
    ("14",    "Field Sessions",     G400),
    ("78.6%", "Session Accuracy",   G400),
    ("84.6%", "Recall",             G400),
    ("92%",   "Precision",          G400),
    ("6.2",   "Avg Photos/Session", MUTED),
]):
    stat_card(s, M + i * (sw3 + Inches(0.1)), sy3, sw3, sh3, num, lbl, nc)

cy3 = sy3 + sh3 + Inches(0.28)
hw3 = (CW - Inches(0.3)) / 2
ch3 = Inches(2.45)

# Left: outcome breakdown
rect(s, M, cy3, hw3, ch3, fill=CARD_BG, border=CARD_BD, round_=True)
tx(s, "Session Outcome Breakdown",
   M + Inches(0.2), cy3 + Inches(0.18), hw3 - Inches(0.4), Inches(0.35),
   sz=13, bold=True, col=G400)
ow = (hw3 - Inches(0.6)) / 3
for i, (num, lbl, nc) in enumerate([
    ("11", "True Positives",  G400),
    ("1",  "False Positives", RED_ACC),
    ("2",  "False Negatives", AMBER),
]):
    ox = M + Inches(0.2) + i * (ow + Inches(0.1))
    tx(s, num, ox, cy3 + Inches(0.6), ow, Inches(0.7),
       sz=40, bold=True, col=nc, align=PP_ALIGN.CENTER)
    tx(s, lbl, ox, cy3 + Inches(1.4), ow, Inches(0.4),
       sz=10, col=DIM, align=PP_ALIGN.CENTER)

# Right: scalability
rect(s, M + hw3 + Inches(0.3), cy3, hw3, ch3, fill=CARD_BG, border=CARD_BD, round_=True)
tx(s, "Scalability — All Budgets Passed",
   M + hw3 + Inches(0.5), cy3 + Inches(0.18), hw3 - Inches(0.4), Inches(0.35),
   sz=13, bold=True, col=G400)
sy4 = cy3 + Inches(0.65)
for icon, title, sub in [
    ("⚡", "Query Response: 0.60 ms ± 0.52 ms",   "Budget: 30 seconds — 50,000× margin"),
    ("📦", "Registration (30k embeddings): 9.86 s", "Budget: 10 minutes — 60× margin"),
]:
    check_row(s, M + hw3 + Inches(0.5), sy4, hw3 - Inches(0.5), icon, title, sub)
    sy4 += Inches(0.82)


# ─────────────────────────────────────────────────────
# SLIDE 7 — IMPACT
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG_IMP)

tag(s, "Impact")
tx(s, "Bamboo is the fastest-growing natural resource — and it's mismanaged.",
   M, TITLE_TOP, CW * 0.88, Inches(0.85), sz=32, bold=True)
div(s)

cw4 = (CW - Inches(0.4)) / 3
cy4 = BODY_TOP
ch4 = Inches(2.0)
for i, (icon, title, body) in enumerate([
    ("👩‍🌾", "Farmers & Harvesters",
     "Identify the right species for construction, food, or furniture — "
     "without waiting for an expert."),
    ("🏛️", "Government & Conservation",
     "Forest rangers and DENR officers can document and monitor bamboo "
     "biodiversity across remote field sites."),
    ("🎓", "Students & Researchers",
     "Collect annotated field data at scale — every identification "
     "contributes to the species database."),
]):
    cx4 = M + i * (cw4 + Inches(0.2))
    rect(s, cx4, cy4, cw4, ch4, fill=CARD_BG, border=CARD_BD, round_=True)
    tx(s, icon, cx4, cy4 + Inches(0.12), cw4, Inches(0.6), sz=30, align=PP_ALIGN.CENTER)
    tx(s, title, cx4 + Inches(0.2), cy4 + Inches(0.78), cw4 - Inches(0.4), Inches(0.38),
       sz=13, bold=True, col=WHITE)
    tx(s, body, cx4 + Inches(0.2), cy4 + Inches(1.2), cw4 - Inches(0.4), ch4 - Inches(1.25),
       sz=11, col=MUTED)

# Roadmap card
ry4 = cy4 + ch4 + Inches(0.25)
rh4 = Inches(2.0)
rect(s, M, ry4, CW, rh4, fill=RGBColor(15, 28, 20), border=G700, round_=True)

lhw = CW * 0.58
tx(s, "Scalability Path", M + Inches(0.25), ry4 + Inches(0.18),
   lhw, Inches(0.35), sz=13, bold=True, col=G400)

pi_y = ry4 + Inches(0.6)
for icon, text in [
    ("📍", "Phase 1: Province of Antique — 13 species, fully deployed today"),
    ("🗺️", "Phase 2: Expand to all Visayas bamboo species via incremental registration"),
    ("🌏", "Phase 3: Philippines-wide deployment with DENR partnerships"),
]:
    tx(s, f"{icon}  {text}", M + Inches(0.25), pi_y, lhw - Inches(0.1), Inches(0.38), sz=12, col=MUTED)
    pi_y += Inches(0.4)

# Big number
tx(s, "100+", M + lhw + Inches(0.5), ry4 + Inches(0.05), CW - lhw - Inches(0.5), Inches(1.1),
   sz=72, bold=True, col=G600, align=PP_ALIGN.CENTER)
tx(s, "Philippine bamboo species\n— all registerable, no retraining needed",
   M + lhw + Inches(0.3), ry4 + Inches(1.2), CW - lhw - Inches(0.3), Inches(0.7),
   sz=11, col=DIM, align=PP_ALIGN.CENTER)


# ─────────────────────────────────────────────────────
# SLIDE 8 — COMPETITIVE EDGE
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

tag(s, "Why BamboID Wins")
tx(s, "Not just an app — a purpose-built field instrument.",
   M, TITLE_TOP, CW, Inches(0.7), sz=34, bold=True)
div(s)

# Comparison table
hdrs  = ["Feature", "Plant Apps\n(PlantNet, iNat.)", "Manual Expert", "BamboID"]
trows = [
    ["Offline operation",              "✗  No",         "✓  Yes",          "✓  Yes"],
    ["Bamboo-specific accuracy",       "✗  Low",        "✓  High",         "✓  95.6%"],
    ["Register new species w/o code",  "✗  No",         "✓  Learns",       "✓  10 photos"],
    ["Rejects unknown species",        "✗  No",         "✓  Yes",          "✓  84.5% recall"],
    ["Embedded knowledgebase",         "Partial",       "✓  Expert",       "✓  Full local DB"],
    ["Cost & accessibility",           "Free / online", "✗  Scarce/costly","✓  One-time HW"],
    ["Improves with use",              "✗  No",         "✗  Not scalable", "✓  Gallery grows"],
]
all_r = [hdrs] + trows
rh5   = Inches(0.4)
cws   = [CW * 0.30, CW * 0.22, CW * 0.22, CW - CW * 0.74]

for ri, row in enumerate(all_r):
    for ci, cell in enumerate(row):
        coff = sum(cws[:ci])
        ry5  = BODY_TOP + ri * rh5
        if ri == 0:
            cbg = G900
        elif ci == 3:
            cbg = RGBColor(15, 38, 25) if ri % 2 == 1 else RGBColor(12, 30, 20)
        elif ri % 2 == 1:
            cbg = CARD_BG
        else:
            cbg = ALT_BG
        rect(s, M + coff, ry5, cws[ci], rh5, fill=cbg)
        if ri == 0:
            tc = G600 if ci == 3 else G400; tsz = 11; tb = True
        elif ci == 3:
            tc = G400 if cell.startswith("✓") else AMBER; tsz = 12; tb = True
        elif cell.startswith("✗"):
            tc = RED_ACC; tsz = 12; tb = False
        elif cell.startswith("✓"):
            tc = MUTED; tsz = 12; tb = False
        else:
            tc = WHITE if ci == 0 else MUTED; tsz = 12; tb = (ci == 0)
        tx(s, cell, M + coff + Inches(0.1), ry5 + Inches(0.06),
           cws[ci] - Inches(0.15), rh5 - Inches(0.06), sz=tsz, bold=tb, col=tc)


# ─────────────────────────────────────────────────────
# SLIDE 9 — THE TEAM
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

tag(s, "Our Team", l=PW/2 - Inches(1.2))
tx(s, "Bachelor of Science in Electronics Engineering",
   M, TITLE_TOP, CW, Inches(0.65), sz=36, bold=True, align=PP_ALIGN.CENTER)
tx(s, "University of Antique, Sibalom, Antique, Philippines",
   M, TITLE_TOP + Inches(0.68), CW, Inches(0.4), sz=16, col=MUTED, align=PP_ALIGN.CENTER)
div(s, PW / 2 - Inches(0.275), DIV_TOP)

members = [
    ("JD", "Jhetro Dave Magro",   "Lead Researcher\nML Systems"),
    ("KJ", "Kent James Barte",    "Hardware\nIntegration"),
    ("JH", "Jennyvie Aguillon",   "Dataset &\nField Collection"),
    ("JM", "Jellah Marie Openio", "System Design\n& UI"),
    ("LR", "Lovely Rose Tubale",  "Documentation\n& Validation"),
]
n_m   = len(members)
cw6   = Inches(2.1)
gap6  = Inches(0.25)
total = n_m * cw6 + (n_m - 1) * gap6
sx6   = (PW - total) / 2
cy6   = BODY_TOP + Inches(0.25)
ch6   = Inches(2.8)

for i, (init, name, role) in enumerate(members):
    cx6 = sx6 + i * (cw6 + gap6)
    rect(s, cx6, cy6, cw6, ch6, fill=CARD_BG, border=CARD_BD, round_=True)
    # avatar background box
    av_l = cx6 + (cw6 - Inches(0.82)) / 2
    av_t = cy6 + Inches(0.2)
    rect(s, av_l, av_t, Inches(0.82), Inches(0.82),
         fill=G900, border=G700, bw=Pt(1), round_=True)
    tx(s, init, av_l, av_t + Inches(0.1), Inches(0.82), Inches(0.62),
       sz=18, bold=True, col=G400, align=PP_ALIGN.CENTER)
    tx(s, name, cx6 + Inches(0.1), cy6 + Inches(1.15),
       cw6 - Inches(0.2), Inches(0.45), sz=11, bold=True, col=WHITE, align=PP_ALIGN.CENTER)
    tx(s, role, cx6 + Inches(0.1), cy6 + Inches(1.65),
       cw6 - Inches(0.2), Inches(0.65), sz=10, col=DIM, align=PP_ALIGN.CENTER)

# Institution footer
fy6 = cy6 + ch6 + Inches(0.35)
rect(s, M, fy6, CW, Inches(0.55), fill=CARD_BG, border=CARD_BD, round_=True)
tx(s, "Capstone Project  ·  College of Engineering and Architecture  ·  University of Antique  ·  2026",
   M, fy6 + Inches(0.1), CW, Inches(0.35), sz=11, col=DIM, align=PP_ALIGN.CENTER)


# ─────────────────────────────────────────────────────
# SLIDE 10 — CALL TO ACTION
# ─────────────────────────────────────────────────────
s = blank(prs); bg(s, BG)

# Top accent bar
rect(s, 0, 0, PW, Inches(0.08), fill=G600)

tag(s, "The Ask", l=PW/2 - Inches(1.2), t=Inches(0.28))
tx(s, "From Antique —", M, Inches(0.75), CW, Inches(0.75), sz=48, bold=True, align=PP_ALIGN.CENTER)
tx(s, "to the whole Philippines.",
   M, Inches(1.45), CW, Inches(0.75), sz=48, bold=True, col=G600, align=PP_ALIGN.CENTER)
div(s, PW/2 - Inches(0.275), Inches(2.3))

# 13 → 100+ graphic
tx(s, "13",   M,              Inches(2.5), Inches(4.0), Inches(0.85),
   sz=60, bold=True, col=G400, align=PP_ALIGN.RIGHT)
tx(s, "→",    M + Inches(4.0),Inches(2.55),Inches(1.0), Inches(0.75),
   sz=40, bold=True, col=G700, align=PP_ALIGN.CENTER)
tx(s, "100+", M + Inches(5.0),Inches(2.5), Inches(4.0), Inches(0.85),
   sz=60, bold=True, col=AMBER, align=PP_ALIGN.LEFT)
tx(s, "species deployed today",  M,              Inches(3.35), Inches(4.0), Inches(0.35),
   sz=12, col=DIM, align=PP_ALIGN.RIGHT)
tx(s, "species — Philippines-wide goal", M + Inches(5.0), Inches(3.35), Inches(4.5), Inches(0.35),
   sz=12, col=DIM, align=PP_ALIGN.LEFT)

# Three ask cards
cw7 = (CW - Inches(0.4)) / 3
cy7 = Inches(4.0)
ch7 = Inches(1.9)
for i, (icon, title, body) in enumerate([
    ("🤝", "Partnership",
     "DENR, LGU, or agricultural agencies for province-wide deployment of BamboID devices."),
    ("💡", "Recognition",
     "Visibility to connect with bamboo industry stakeholders and conservation funders."),
    ("📡", "Scale",
     "Support for field data collection to register all Philippine bamboo species in the system."),
]):
    cx7 = M + i * (cw7 + Inches(0.2))
    rect(s, cx7, cy7, cw7, ch7, fill=CARD_BG, border=CARD_BD, round_=True)
    tx(s, icon, cx7, cy7 + Inches(0.1), cw7, Inches(0.55), sz=28, align=PP_ALIGN.CENTER)
    tx(s, title, cx7 + Inches(0.2), cy7 + Inches(0.72), cw7 - Inches(0.4), Inches(0.38),
       sz=13, bold=True, col=WHITE)
    tx(s, body, cx7 + Inches(0.2), cy7 + Inches(1.14), cw7 - Inches(0.4), ch7 - Inches(1.2),
       sz=11, col=MUTED)

# Bottom contact
tx(s, "BamboID  ·  University of Antique  ·  2026  ·  magrojhetrodave@gmail.com",
   M, PH - Inches(0.45), CW, Inches(0.35), sz=11, col=DIM, align=PP_ALIGN.CENTER)
rect(s, 0, PH - Inches(0.06), PW, Inches(0.06), fill=G600)


# ─────────────────────────────────────────────────────
prs.save(OUT)
print(f"Saved: {os.path.abspath(OUT)}")
