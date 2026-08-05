"""
Standalone UI screenshot — no torch/camera needed.
Renders all 4 BamboID screens side-by-side and saves PNG.
Run: python screenshot_ui.py
"""
import sys
import traceback
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFrame, QScrollArea, QLineEdit, QTextEdit,
    QSpinBox,
)

HERE = Path(__file__).resolve().parent

# ── Palette ────────────────────────────────────────────────────────────────────
BG      = "#0e0e0e"
TOPBAR  = "#141414"
CARD    = "#1a1a1a"
ITEM    = "#161616"
INBG    = "#1c1c1c"
GREEN   = "#2e7d32"
BLUE    = "#1565C0"
TEXT    = "#e8e8e8"
MUTED   = "#888888"
ACCENT  = "#81c784"
BORDER  = "#252525"


# ── Helpers ────────────────────────────────────────────────────────────────────

def _lbl(text, color=TEXT, size=14, italic=False, bold=False, bg="transparent"):
    w = QLabel(text)
    style = f"color:{color}; font-size:{size}px; background:{bg};"
    if italic: style += " font-style:italic;"
    if bold:   style += " font-weight:700;"
    w.setStyleSheet(style)
    return w


def _sep():
    f = QFrame()
    f.setFrameShape(QFrame.HLine)
    f.setStyleSheet(f"color:{BORDER};")
    return f


def _top_bar(title, left=None, right=None):
    w = QWidget()
    w.setFixedHeight(52)
    w.setStyleSheet(f"background:{TOPBAR};")
    h = QHBoxLayout(w)
    h.setContentsMargins(8, 6, 8, 6)
    if left:
        h.addWidget(left)
    else:
        h.addSpacing(40)
    t = QLabel(title)
    t.setAlignment(Qt.AlignCenter)
    t.setStyleSheet(f"color:{TEXT}; font-size:15px; font-weight:600;")
    h.addWidget(t, stretch=1)
    if right:
        h.addWidget(right)
    else:
        h.addSpacing(40)
    return w


def _burger():
    b = QPushButton("☰")
    b.setFixedWidth(40)
    b.setStyleSheet(
        "QPushButton { background:transparent; color:#ccc; border:none;"
        " font-size:22px; font-weight:600; }"
    )
    return b


def _close():
    b = QPushButton("✕")
    b.setFixedWidth(40)
    b.setStyleSheet(
        "QPushButton { background:transparent; color:#888; border:none; font-size:18px; }"
    )
    return b


def _back():
    b = QPushButton("← Back")
    b.setFixedWidth(80)
    b.setStyleSheet(
        f"QPushButton {{ background:transparent; color:{ACCENT}; border:none; font-size:14px; }}"
    )
    return b


# ── Screen 1: Home (session-active state) ─────────────────────────────────────

def make_home():
    w = QWidget()
    w.setStyleSheet(f"background:{BG};")
    root = QVBoxLayout(w)
    root.setSpacing(0)
    root.setContentsMargins(0, 0, 0, 0)

    root.addWidget(_top_bar("BamboID", _burger(), _close()))

    # Viewfinder — show CAPTURE.jpg scaled to fill
    vf = QLabel()
    vf.setAlignment(Qt.AlignCenter)
    vf.setStyleSheet("background:#050505;")
    px = QPixmap(str(HERE / "CAPTURE.jpg"))
    if not px.isNull():
        vf._px = px          # keep reference
        vf.setScaledContents(False)
    else:
        vf.setText("[ Camera Preview ]")
        vf.setStyleSheet("background:#050505; color:#333; font-size:13px;")
    root.addWidget(vf, stretch=1)

    # ── Live-result panel (session active, ≥3 images → show prediction) ──
    result_panel = QWidget()
    result_panel.setFixedHeight(68)
    result_panel.setStyleSheet(f"background:#161616; border-top:1px solid #252525;")
    rp_h = QHBoxLayout(result_panel)
    rp_h.setContentsMargins(16, 8, 12, 8)
    rp_h.setSpacing(10)

    name_lbl = QLabel("Bambusa blumeana")
    name_lbl.setStyleSheet("color:#e0e0e0; font-size:15px; font-style:italic;")
    badge = QLabel("3 images")
    badge.setAlignment(Qt.AlignCenter)
    badge.setStyleSheet(
        "background:#1e3a1e; color:#81c784; border-radius:10px;"
        " padding:4px 10px; font-size:11px; font-weight:700;"
    )
    rp_h.addWidget(name_lbl, stretch=1)
    rp_h.addWidget(badge)
    root.addWidget(result_panel)

    # ── Thumbnail strip with tinik1/2/3 ──────────────────────────────────
    thumb_outer = QWidget()
    thumb_outer.setFixedHeight(96)
    thumb_outer.setStyleSheet(f"background:#0a0a0a; border-top:1px solid #1e1e1e;")
    thumb_v = QVBoxLayout(thumb_outer)
    thumb_v.setContentsMargins(8, 8, 8, 8)

    strip = QWidget()
    strip.setStyleSheet("background:transparent;")
    strip_h = QHBoxLayout(strip)
    strip_h.setContentsMargins(0, 0, 0, 0)
    strip_h.setSpacing(6)

    for name in ("tinik1.jpg", "tinik2.jpg", "tinik3.jpg"):
        t = QLabel()
        t.setFixedSize(60, 80)
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet("border:1px solid #2a2a2a; border-radius:4px; background:#111;")
        tpx = QPixmap(str(HERE / name))
        if not tpx.isNull():
            t.setPixmap(tpx.scaled(60, 80, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        strip_h.addWidget(t)
    strip_h.addStretch()

    strip_sa = QScrollArea()
    strip_sa.setFixedHeight(80)
    strip_sa.setWidget(strip)
    strip_sa.setWidgetResizable(False)
    strip_sa.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    strip_sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    strip_sa.setFrameShape(QFrame.NoFrame)
    strip_sa.setStyleSheet("background:transparent; border:none;")
    thumb_v.addWidget(strip_sa)
    root.addWidget(thumb_outer)

    # ── Session buttons ───────────────────────────────────────────────────
    sess = QWidget()
    sess.setFixedHeight(64)
    sess.setStyleSheet(f"background:{BG};")
    sess_h = QHBoxLayout(sess)
    sess_h.setContentsMargins(8, 6, 8, 6)
    sess_h.setSpacing(8)

    cancel = QPushButton("✕ Cancel")
    cancel.setFixedHeight(52)
    cancel.setStyleSheet(
        "QPushButton { background:#1e1010; color:#ef9a9a;"
        " border:1px solid #3a1c1c; border-radius:4px;"
        " font-size:13px; font-weight:600; }"
    )
    add = QPushButton("+ Add Photo")
    add.setFixedHeight(52)
    add.setStyleSheet(
        f"QPushButton {{ background:{BLUE}; color:white;"
        " border:none; border-radius:4px; font-size:14px; font-weight:600; }}"
    )
    view = QPushButton("✓ View Results")
    view.setFixedHeight(52)
    view.setStyleSheet(
        f"QPushButton {{ background:{GREEN}; color:white;"
        " border:none; border-radius:4px; font-size:14px; font-weight:700; }}"
    )
    sess_h.addWidget(cancel, stretch=2)
    sess_h.addWidget(add,    stretch=3)
    sess_h.addWidget(view,   stretch=3)
    root.addWidget(sess)

    status = QLabel("ISO: 400   Shutter: 1/60s   Lux: 312")
    status.setFixedHeight(24)
    status.setAlignment(Qt.AlignCenter)
    status.setStyleSheet(f"background:{BG}; color:#666; font-size:11px;")
    root.addWidget(status)

    # Scale viewfinder image after widget has a size (use resizeEvent workaround)
    def _resize_vf(event, lbl=vf, orig_px=px):
        if not orig_px.isNull():
            lbl.setPixmap(
                orig_px.scaled(lbl.width(), lbl.height(),
                               Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            )
        QWidget.resizeEvent(w, event)

    w.resizeEvent = _resize_vf
    return w


# ── Screen 2: Result ───────────────────────────────────────────────────────────

def make_result():
    w = QWidget()
    w.setStyleSheet(f"background:{BG};")
    root = QVBoxLayout(w)
    root.setSpacing(0)
    root.setContentsMargins(0, 0, 0, 0)

    root.addWidget(_top_bar("Identification Result", _back()))

    # Thumbnail strip
    info = QWidget()
    info.setFixedHeight(110)
    info.setStyleSheet("background:#111;")
    info_v = QVBoxLayout(info)
    info_v.setContentsMargins(12, 10, 12, 8)

    strip = QWidget()
    strip.setStyleSheet("background:transparent;")
    strip_h = QHBoxLayout(strip)
    strip_h.setContentsMargins(0, 0, 0, 0)
    strip_h.setSpacing(6)
    for name in ("tinik1.jpg", "tinik2.jpg", "tinik3.jpg"):
        t = QLabel()
        t.setFixedSize(62, 82)
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet("border:1px solid #444; border-radius:3px; background:#000;")
        tpx = QPixmap(str(HERE / name))
        if not tpx.isNull():
            t.setPixmap(tpx.scaled(62, 82, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        strip_h.addWidget(t)
    strip_h.addStretch()
    strip.setMinimumWidth(3 * 62 + 2 * 6)

    sa = QScrollArea()
    sa.setFixedHeight(88)
    sa.setWidget(strip)
    sa.setWidgetResizable(False)
    sa.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    sa.setFrameShape(QFrame.NoFrame)
    sa.setStyleSheet("background:transparent; border:none;")
    info_v.addWidget(sa)
    root.addWidget(info)
    root.addWidget(_sep())

    # Species card (scrollable)
    card_sa = QScrollArea()
    card_sa.setWidgetResizable(True)
    card_sa.setFrameShape(QFrame.NoFrame)
    card_sa.setStyleSheet("background:transparent;")

    card = QWidget()
    card.setStyleSheet(f"background:{CARD}; border-radius:8px;")
    card_v = QVBoxLayout(card)
    card_v.setContentsMargins(16, 16, 16, 24)
    card_v.setSpacing(0)

    FIELDS = [
        ("SCIENTIFIC NAME",       "Bambusa vulgaris"),
        ("COMMON NAME",           "Kawayan tinik"),
        ("ORIGIN & DISTRIBUTION", "Southeast Asia, Philippines"),
        ("DESCRIPTION",
         "A clumping bamboo with thick-walled culms and thorny branches."
         " Culms can reach 20 m in height and 10–15 cm in diameter."),
        ("KNOWN / COMMON USES",
         "Construction, furniture, handicrafts, pulp and paper, food (shoots)."),
        ("PROPAGATION METHODS",
         "Culm cuttings, rhizome division, or branch cuttings planted directly."),
    ]
    for i, (heading, value) in enumerate(FIELDS):
        h = QLabel(heading)
        h.setStyleSheet(
            f"color:{ACCENT}; font-size:11px; font-weight:700; letter-spacing:1px;"
            f" background:{CARD};"
        )
        card_v.addWidget(h)
        card_v.addSpacing(4)
        v = QLabel(value)
        v.setStyleSheet(f"color:{TEXT}; font-size:14px; background:{CARD};")
        v.setWordWrap(True)
        v.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        card_v.addWidget(v)
        if i < len(FIELDS) - 1:
            card_v.addSpacing(12)
            card_v.addWidget(_sep())
            card_v.addSpacing(12)

    card_sa.setWidget(card)
    root.addWidget(card_sa, stretch=1)

    reg = QPushButton("Register as New Species")
    reg.setFixedHeight(56)
    reg.setStyleSheet(
        f"QPushButton {{ background:{BLUE}; color:white;"
        " font-size:15px; font-weight:600; border:none; }}"
    )
    root.addWidget(reg)
    return w


# ── Screen 3: Species List ─────────────────────────────────────────────────────

def make_species_list():
    w = QWidget()
    w.setStyleSheet(f"background:{BG};")
    root = QVBoxLayout(w)
    root.setSpacing(0)
    root.setContentsMargins(0, 0, 0, 0)

    root.addWidget(_top_bar("Species Registry", _burger()))

    search = QLineEdit()
    search.setPlaceholderText("Search species…")
    search.setFixedHeight(40)
    search.setStyleSheet(
        f"QLineEdit {{ background:#1c1c1c; color:#ddd; border:none;"
        f" border-bottom:1px solid #333; padding:0 12px; font-size:13px; }}"
    )
    root.addWidget(search)

    list_sa = QScrollArea()
    list_sa.setWidgetResizable(True)
    list_sa.setFrameShape(QFrame.NoFrame)
    list_sa.setStyleSheet("background:#111;")

    list_w = QWidget()
    list_w.setStyleSheet("background:#111;")
    list_v = QVBoxLayout(list_w)
    list_v.setSpacing(0)
    list_v.setContentsMargins(0, 0, 0, 0)

    SPECIES = [
        ("Bambusa vulgaris",          "Kawayan tinik"),
        ("Bambusa blumeana",          "Kawayang tinik (thorny)"),
        ("Dendrocalamus asper",       "Kawayan bayog"),
        ("Gigantochloa levis",        "Bolo bamboo"),
        ("Schizostachyum lumampao",   "Bolo"),
        ("Guadua angustifolia",       "Giant bamboo"),
        ("Phyllostachys aurea",       "Golden bamboo"),
        ("Bambusa textilis",          "Weaver's bamboo"),
    ]
    for sci, com in SPECIES:
        row = QWidget()
        row.setFixedHeight(64)
        row.setStyleSheet(
            f"QWidget {{ background:{ITEM}; border-bottom:1px solid {BORDER}; }}"
        )
        rh = QHBoxLayout(row)
        rh.setContentsMargins(16, 8, 16, 8)

        col = QWidget()
        col.setStyleSheet("background:transparent;")
        cv = QVBoxLayout(col)
        cv.setSpacing(2)
        cv.setContentsMargins(0, 0, 0, 0)
        s = QLabel(sci)
        s.setStyleSheet("color:#e0e0e0; font-size:14px; font-style:italic; background:transparent;")
        c = QLabel(com)
        c.setStyleSheet(f"color:{MUTED}; font-size:12px; background:transparent;")
        cv.addWidget(s)
        cv.addWidget(c)

        arr = QLabel("›")
        arr.setStyleSheet("color:#555; font-size:20px; background:transparent;")
        rh.addWidget(col, stretch=1)
        rh.addWidget(arr)
        list_v.addWidget(row)

    list_v.addStretch()
    list_sa.setWidget(list_w)
    root.addWidget(list_sa, stretch=1)

    reg = QPushButton("+ Register New Species")
    reg.setFixedHeight(56)
    reg.setStyleSheet(
        f"QPushButton {{ background:{BLUE}; color:white;"
        " font-size:15px; font-weight:600; border:none; }}"
    )
    root.addWidget(reg)
    return w


# ── Screen 4: Register ─────────────────────────────────────────────────────────

def make_register():
    w = QWidget()
    w.setStyleSheet(f"background:{BG};")
    root = QVBoxLayout(w)
    root.setSpacing(0)
    root.setContentsMargins(0, 0, 0, 0)

    root.addWidget(_top_bar("Register New Species", _burger(), _back()))

    form_sa = QScrollArea()
    form_sa.setWidgetResizable(True)
    form_sa.setFrameShape(QFrame.NoFrame)
    form_sa.setStyleSheet("background:#111;")

    form_w = QWidget()
    form_w.setStyleSheet("background:#111;")
    form = QVBoxLayout(form_w)
    form.setContentsMargins(16, 16, 16, 16)
    form.setSpacing(14)

    def _field(label_text, widget):
        box = QVBoxLayout()
        box.setSpacing(4)
        lbl = QLabel(label_text)
        lbl.setStyleSheet(
            f"color:{MUTED}; font-size:11px; font-weight:700; letter-spacing:1px;"
        )
        box.addWidget(lbl)
        box.addWidget(widget)
        form.addLayout(box)

    def _le(ph):
        e = QLineEdit()
        e.setPlaceholderText(ph)
        e.setStyleSheet(
            f"QLineEdit {{ background:{INBG}; color:#ddd; border:1px solid #333;"
            " border-radius:4px; padding:8px; font-size:13px; }}"
        )
        return e

    def _te(ph, h=72):
        e = QTextEdit()
        e.setFixedHeight(h)
        e.setPlaceholderText(ph)
        e.setStyleSheet(
            f"QTextEdit {{ background:{INBG}; color:#ddd; border:1px solid #333;"
            " border-radius:4px; padding:8px; font-size:13px; }}"
        )
        return e

    _field("SCIENTIFIC NAME *",     _le("e.g. Bambusa vulgaris"))
    _field("COMMON NAME",           _le("e.g. Kawayan tinik"))
    _field("ORIGIN & DISTRIBUTION", _le("e.g. Southeast Asia, Philippines"))
    _field("DESCRIPTION",           _te("Brief description…"))
    _field("KNOWN / COMMON USES",   _te("Known / common uses…"))
    _field("PROPAGATION METHODS",   _te("Propagation methods…"))

    form.addWidget(_sep())

    min_row = QHBoxLayout()
    min_lbl = QLabel("MINIMUM SUPPORT IMAGES")
    min_lbl.setStyleSheet(f"color:{MUTED}; font-size:11px; font-weight:700;")
    spin = QSpinBox()
    spin.setRange(1, 20)
    spin.setValue(5)
    spin.setFixedWidth(72)
    spin.setStyleSheet(
        f"QSpinBox {{ background:{INBG}; color:#ddd; border:1px solid #333;"
        " border-radius:4px; padding:4px 8px; font-size:13px; }}"
    )
    min_row.addWidget(min_lbl)
    min_row.addStretch()
    min_row.addWidget(spin)
    form.addLayout(min_row)

    cnt = QLabel("0 / 5 images captured")
    cnt.setStyleSheet("color:#aaa; font-size:13px;")
    form.addWidget(cnt)

    cap = QPushButton("+ Capture Support Image")
    cap.setFixedHeight(48)
    cap.setStyleSheet(
        f"QPushButton {{ background:{BLUE}; color:white;"
        " font-size:14px; font-weight:600; border:none; border-radius:4px; }}"
    )
    form.addWidget(cap)
    form.addStretch()

    form_sa.setWidget(form_w)
    root.addWidget(form_sa, stretch=1)

    save = QPushButton("Save Species")
    save.setFixedHeight(64)
    save.setEnabled(False)
    save.setStyleSheet(
        "QPushButton:disabled { background:#1a2a1a; color:#555;"
        " font-size:17px; font-weight:700; border:none; }"
    )
    root.addWidget(save)
    return w


# ── Compose ────────────────────────────────────────────────────────────────────

SCREEN_W = 390
SCREEN_H = 844
GAP      = 20
LABEL_H  = 28
OUTPUT   = "bamboid_ui_screenshot.png"

SCREENS = [
    ("Home",         make_home),
    ("Result",       make_result),
    ("Species List", make_species_list),
    ("Register",     make_register),
]


def main():
    try:
        app = QApplication(sys.argv)
        app.setStyle("Fusion")

        n        = len(SCREENS)
        total_w  = n * SCREEN_W + (n + 1) * GAP
        total_h  = SCREEN_H + 2 * GAP + LABEL_H

        outer = QWidget()
        outer.setFixedSize(total_w, total_h)
        outer.setStyleSheet("background:#060606;")

        # Screen widgets
        for i, (title, factory) in enumerate(SCREENS):
            screen = factory()
            screen.setParent(outer)
            screen.setFixedSize(SCREEN_W, SCREEN_H)
            screen.move(GAP + i * (SCREEN_W + GAP), GAP + LABEL_H)

            lbl = QLabel(title, outer)
            lbl.setFixedSize(SCREEN_W, LABEL_H)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color:#aaa; font-size:12px; font-weight:600; background:#060606;")
            lbl.move(GAP + i * (SCREEN_W + GAP), GAP)

        outer.show()

        def capture():
            try:
                px = outer.grab()
                ok = px.save(OUTPUT, "PNG")
                if ok:
                    print(f"Saved -> {OUTPUT}  ({px.width()}x{px.height()} px)")
                else:
                    print(f"ERROR: QPixmap.save() returned False for {OUTPUT}")
            except Exception:
                traceback.print_exc()
            finally:
                app.quit()

        QTimer.singleShot(300, capture)
        app.exec_()

    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
