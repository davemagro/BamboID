import sys
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import (
    QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot,
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QScroller, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from camera_app import ROTATION_CYCLE, ROTATION_LABELS, RotatedPreview, RotateWorker
from bamboo.model import UNIDENTIFIED_ID
from bamboo.session_logger import log_session
from bamboo.widgets.drawer import (
    MODE_BAMBOID, MODE_COLLECT, install_drawer, reflow_drawer,
)

AF_MODES = ["Continuous", "Auto", "Manual"]
DEFAULT_AF = "Continuous"

# Portrait-native resolutions (width < height) to match the live preview
BAMBOO_RESOLUTIONS = {
    "11.9 MP  (2592×4608)": (2592, 4608),
    "4 MP     (1440×2560)": (1440, 2560),
    "2 MP     (1080×1920)": (1080, 1920),
    "0.9 MP   (720×1280)":  (720,  1280),
}
DEFAULT_RES = "2 MP     (1080×1920)"

CAPTURE_DIR = Path.home() / "Pictures" / "bamboid"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

NO_GL = "--no-gl" in sys.argv


class _ThumbLabel(QLabel):
    """Tappable thumbnail that emits its index in the session image list."""

    tapped = pyqtSignal(int)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self._idx = index
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.tapped.emit(self._idx)
        super().mousePressEvent(event)


class _ImagePreviewOverlay(QWidget):
    """Full-screen image preview overlay with previous / next navigation.

    Created once as a child of HomeScreen; shown with show_images() and
    hidden by the close button or by tapping the image area.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background: #000;")
        self.hide()

        self._paths: list = []
        self._idx:   int  = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ────────────────────────────────────────────────────
        top = QWidget()
        top.setFixedHeight(52)
        top.setStyleSheet("background: rgba(0,0,0,160);")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(12, 8, 12, 8)

        self._counter = QLabel("1 / 1")
        self._counter.setStyleSheet(
            "color: #ccc; font-size: 14px; font-weight: 600;"
        )

        hint = QLabel("Tap image to close")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color: #4a4a4a; font-size: 11px;")

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(40, 40)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888;"
            " border: none; font-size: 20px; }"
            "QPushButton:pressed { color: #fff; }"
        )
        close_btn.clicked.connect(self.hide)

        top_h.addWidget(self._counter)
        top_h.addWidget(hint, stretch=1)
        top_h.addWidget(close_btn)
        root.addWidget(top)

        # ── Image area ─────────────────────────────────────────────────
        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignCenter)
        self._img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self._img_lbl, stretch=1)

        # ── Nav bar ────────────────────────────────────────────────────
        nav = QWidget()
        nav.setFixedHeight(60)
        nav.setStyleSheet("background: rgba(0,0,0,160);")
        nav_h = QHBoxLayout(nav)
        nav_h.setContentsMargins(12, 8, 12, 8)
        nav_h.setSpacing(12)

        _btn_ss = (
            "QPushButton { background: #1e1e1e; color: #ccc;"
            " border: 1px solid #333; border-radius: 6px;"
            " font-size: 15px; font-weight: 700; }"
            "QPushButton:pressed  { background: #2e2e2e; }"
            "QPushButton:disabled { color: #3a3a3a; border-color: #222; }"
        )
        self._prev_btn = QPushButton("‹  Prev")
        self._prev_btn.setFixedHeight(44)
        self._prev_btn.setStyleSheet(_btn_ss)
        self._prev_btn.clicked.connect(self._go_prev)

        self._next_btn = QPushButton("Next  ›")
        self._next_btn.setFixedHeight(44)
        self._next_btn.setStyleSheet(_btn_ss)
        self._next_btn.clicked.connect(self._go_next)

        nav_h.addWidget(self._prev_btn, stretch=1)
        nav_h.addWidget(self._next_btn, stretch=1)
        root.addWidget(nav)

    # ── Public ─────────────────────────────────────────────────────────

    def show_images(self, paths: list, index: int = 0):
        """Open the overlay showing `paths[index]` first."""
        self._paths = list(paths)
        self._idx   = max(0, min(index, len(paths) - 1))
        self._reload()
        self.show()
        self.raise_()

    # ── Private ────────────────────────────────────────────────────────

    def _reload(self):
        n = len(self._paths)
        if not n:
            return
        self._counter.setText(f"{self._idx + 1}  /  {n}")
        self._prev_btn.setEnabled(self._idx > 0)
        self._next_btn.setEnabled(self._idx < n - 1)

        px = QPixmap(self._paths[self._idx])
        if not px.isNull():
            avail_w = max(self.width(), 100)
            avail_h = max(self.height() - 112, 100)   # 52 top + 60 nav
            self._img_lbl.setPixmap(
                px.scaled(avail_w, avail_h,
                          Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        else:
            self._img_lbl.clear()
            self._img_lbl.setText("Image unavailable")

    def _go_prev(self):
        if self._idx > 0:
            self._idx -= 1
            self._reload()

    def _go_next(self):
        if self._idx < len(self._paths) - 1:
            self._idx += 1
            self._reload()

    # Tap anywhere outside the buttons → close
    def mousePressEvent(self, event):
        self.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible() and self._paths:
            self._reload()


class _MultiIdentifyWorker(QObject):
    """Encode the new capture, then aggregate with cached embeddings + classify.

    Off-thread work per "Add Photo" tap:
      1. DINO forward on the NEW image only      (~158 ms at 1.5 GHz)
      2. mean(cached + new) → L2 renorm          (negligible)
      3. LP head forward + softmax                (~1 ms, head is cached)

    Earlier captures' embeddings are passed in by HomeScreen and never
    re-encoded — the session is linear in #captures, not quadratic.
    """

    # (image_paths, new_embedding, [(species_id, confidence)])
    finished = pyqtSignal(list, object, list)
    error    = pyqtSignal(str)

    def __init__(
        self,
        new_path:    str,
        cached_embs: list,    # list[np.ndarray] — prior captures, may be empty
        all_paths:   list,    # paths AFTER appending new_path
        model,
        prototypes:  dict,
    ):
        super().__init__()
        self._new_path    = new_path
        self._cached_embs = list(cached_embs)
        self._all_paths   = list(all_paths)
        self._model       = model
        self._prototypes  = prototypes

    @pyqtSlot()
    def run(self):
        try:
            new_emb  = self._model.encode(self._new_path)        # (384,) unit-norm
            all_embs = self._cached_embs + [new_emb]
            results  = self._model.identify_from_embeddings(
                all_embs, self._prototypes,
            )
            self.finished.emit(self._all_paths, new_emb, results)
        except Exception as exc:
            self.error.emit(str(exc))


class HomeScreen(QWidget):
    """Main screen: live camera preview + Identify button."""

    identify_done = pyqtSignal(list, list)  # (image_paths, results) → MainWindow
    close_app     = pyqtSignal()
    nav_requested = pyqtSignal(str)        # "species" | "register"
    mode_changed  = pyqtSignal(str)        # "bamboid" | "collect"

    def __init__(self, controller, model, db, parent=None):
        super().__init__(parent)
        self._controller = controller
        self._model      = model
        self._db         = db
        self._busy       = False

        # ── Session state (multi-image query accumulation) ─────────────────
        self._session_active  : bool      = False
        self._session_id      : str       = ""   # shared ID for all captures in session
        self._query_paths     : list[str] = []   # all images captured this session
        self._query_embeddings: list      = []   # parallel to _query_paths; one (384,) np.ndarray per capture
        self._current_results : list      = []   # latest aggregated identify result

        self._cap_worker = None
        self._cap_thread = None
        self._id_worker  = None
        self._id_thread  = None

        self._build_ui()
        self._meta_timer = QTimer()
        self._meta_timer.setInterval(500)
        self._meta_timer.timeout.connect(self._update_status)

        # Drawer + backdrop overlay (children of this screen)
        self._drawer, self._backdrop = install_drawer(self, MODE_BAMBOID)
        self._drawer.item_clicked.connect(self._on_drawer_item)
        self._drawer.mode_changed.connect(self._on_drawer_mode)

        # Nav items for the BamboID flow
        for key, label in (
            ("identify", "📷  Identify"),
            ("species",  "🌿  Species"),
            ("register", "➕  Register"),
            ("sync",     "☁️  Sync Gallery"),
        ):
            self._drawer.add_nav_item(key, label)

        # Screen-specific extra: toggle the camera controls row
        self._drawer.add_separator()
        self._controls_toggle = QCheckBox("Show camera controls")
        self._controls_toggle.setChecked(False)
        self._controls_toggle.setStyleSheet(
            "QCheckBox { color: #d0d0d0; font-size: 14px; padding: 12px 22px; }"
            "QCheckBox::indicator { width: 18px; height: 18px; }"
            "QCheckBox::indicator:unchecked {"
            "  background: #1a1a1a; border: 1px solid #444; border-radius: 3px; }"
            "QCheckBox::indicator:checked {"
            "  background: #2e7d32; border: 1px solid #2e7d32; border-radius: 3px; }"
        )
        self._controls_toggle.toggled.connect(self._controls_row.setVisible)
        self._drawer.content_layout.addWidget(self._controls_toggle)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Top bar ──────────────────────────────────────────────────
        top = QWidget()
        top.setFixedHeight(52)
        top.setStyleSheet("background: #141414;")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(8, 6, 8, 6)

        burger_btn = QPushButton("☰")
        burger_btn.setFixedWidth(40)
        burger_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #ccc;"
            " border: none; font-size: 22px; font-weight: 600; }"
            "QPushButton:pressed { color: #81c784; }"
        )
        burger_btn.clicked.connect(self._open_burger_menu)
        self._burger_btn = burger_btn

        title = QLabel("BamboID")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        close_btn = QPushButton("✕")
        close_btn.setFixedWidth(40)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888;"
            " border: none; font-size: 18px; }"
            "QPushButton:pressed { color: #e57373; }"
        )
        close_btn.clicked.connect(self.close_app)

        top_h.addWidget(burger_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(close_btn)
        root.addWidget(top)

        # ── Viewfinder ────────────────────────────────────────────────
        self._vf_container = QWidget()
        self._vf_container.setStyleSheet("background: black;")
        self._vf_layout = QVBoxLayout(self._vf_container)
        self._vf_layout.setContentsMargins(0, 0, 0, 0)
        self._vf_placeholder = QLabel("Initialising camera…")
        self._vf_placeholder.setAlignment(Qt.AlignCenter)
        self._vf_placeholder.setStyleSheet("color: #555; font-size: 16px;")
        self._vf_layout.addWidget(self._vf_placeholder)
        root.addWidget(self._vf_container, stretch=1)

        # ── Camera controls row (toggleable via the drawer) ───────────
        self._controls_row = self._build_controls_row()
        self._controls_row.hide()  # hidden by default for max preview area
        root.addWidget(self._controls_row)

        # ── Live-result panel (hidden until first image identified) ──────
        self._result_panel = self._build_result_panel()
        root.addWidget(self._result_panel)

        # ── Captured-image thumbnail strip (hidden until session starts) ─
        self._thumb_strip_widget = self._build_thumb_strip()
        root.addWidget(self._thumb_strip_widget)

        # ── Identify button (idle mode) ────────────────────────────────
        self._identify_btn = QPushButton("Identify Species")
        self._identify_btn.setFixedHeight(72)
        self._identify_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._identify_btn.setStyleSheet(
            "QPushButton {"
            "  background: #2e7d32; color: white;"
            "  font-size: 20px; font-weight: 700;"
            "  border: none; border-radius: 0;"
            "}"
            "QPushButton:pressed  { background: #1b5e20; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
        )
        self._identify_btn.clicked.connect(self._on_identify)
        root.addWidget(self._identify_btn)

        # ── Session buttons (shown during multi-image session) ────────
        self._session_btns = self._build_session_btns()
        root.addWidget(self._session_btns)

        # ── Status line ───────────────────────────────────────────────
        self._status = QLabel("Initialising…")
        self._status.setFixedHeight(24)
        self._status.setAlignment(Qt.AlignCenter)
        self._status.setStyleSheet(
            "background: #0e0e0e; color: #666; font-size: 11px;"
        )
        root.addWidget(self._status)

        # ── Preview overlay (created last so it sits on top) ──────────
        self._preview_overlay = _ImagePreviewOverlay(self)
        self._preview_overlay.setGeometry(self.rect())

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def activate(self):
        self._meta_timer.start()

    def deactivate(self):
        self._meta_timer.stop()

    def _open_burger_menu(self):
        self._backdrop.setGeometry(0, 0, self.width(), self.height())
        self._backdrop.show()
        self._backdrop.raise_()
        self._drawer.slide_in()

    def _close_drawer(self):
        self._backdrop.hide()
        self._drawer.slide_out()

    def _on_drawer_item(self, key: str):
        self._close_drawer()
        # "identify" is this screen — just dismiss; anything else navigates.
        if key != "identify":
            self.nav_requested.emit(key)

    def _on_drawer_mode(self, mode: str):
        self._close_drawer()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        """Called by MainWindow when mode is changed elsewhere."""
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)
        if hasattr(self, "_preview_overlay"):
            self._preview_overlay.setGeometry(self.rect())

    def _build_controls_row(self) -> QWidget:
        _COMBO = (
            "QComboBox { background:#252525; color:#ddd; border:1px solid #383838;"
            " border-radius:4px; padding:2px 6px; font-size:12px; }"
            "QComboBox::drop-down { border:none; }"
            "QComboBox QAbstractItemView { background:#252525; color:#ddd;"
            " selection-background-color:#1976D2; }"
        )
        _LBL = "color:#888; font-size:11px;"

        bar = QWidget()
        bar.setStyleSheet("background: #161616;")
        root_v = QVBoxLayout(bar)
        root_v.setContentsMargins(10, 4, 10, 4)
        root_v.setSpacing(4)

        # ── Row 1: AF | Res | Rotate ──────────────────────────────────
        row1 = QHBoxLayout()
        row1.setSpacing(6)

        af_lbl = QLabel("AF")
        af_lbl.setStyleSheet(_LBL)

        self._af_combo = QComboBox()
        self._af_combo.setStyleSheet(_COMBO)
        self._af_combo.addItems(AF_MODES)
        self._af_combo.setCurrentText(DEFAULT_AF)
        self._af_combo.setEnabled(False)
        self._af_combo.currentTextChanged.connect(self._controller.apply_af_mode)

        res_lbl = QLabel("Res")
        res_lbl.setStyleSheet(_LBL)

        self._res_combo = QComboBox()
        self._res_combo.setStyleSheet(_COMBO)
        for label in BAMBOO_RESOLUTIONS:
            self._res_combo.addItem(label)
        self._res_combo.setCurrentText(DEFAULT_RES)
        self._res_combo.setEnabled(False)
        self._res_combo.currentTextChanged.connect(self._on_res_changed)
        self._controller._current_resolution = BAMBOO_RESOLUTIONS[DEFAULT_RES]

        self._rotate_btn = QPushButton(f"⟳  {ROTATION_LABELS[0]}")
        self._rotate_btn.setFixedHeight(32)
        self._rotate_btn.setFixedWidth(70)
        self._rotate_btn.setEnabled(False)
        self._rotate_btn.setStyleSheet(
            "QPushButton { background:#1e2d1e; color:#81c784;"
            " border:1px solid #2e4d2e; border-radius:5px;"
            " font-size:12px; font-weight:600; }"
            "QPushButton:disabled { background:#1a1a1a; color:#555; border-color:#333; }"
            "QPushButton:pressed  { background:#0d1f0d; }"
        )
        self._rotate_btn.clicked.connect(self._on_rotate_clicked)
        self._rot_thread = None
        self._rot_worker = None

        row1.addWidget(af_lbl)
        row1.addWidget(self._af_combo, stretch=1)
        row1.addSpacing(4)
        row1.addWidget(res_lbl)
        row1.addWidget(self._res_combo, stretch=2)
        row1.addSpacing(4)
        row1.addWidget(self._rotate_btn)

        # ── Row 2: EV slider ──────────────────────────────────────────
        row2 = QHBoxLayout()
        row2.setSpacing(6)

        ev_lbl = QLabel("EV")
        ev_lbl.setStyleSheet(_LBL)

        self._ev_slider = QSlider(Qt.Horizontal)
        self._ev_slider.setRange(-16, 16)
        self._ev_slider.setValue(0)
        self._ev_slider.setEnabled(False)
        self._ev_slider.setStyleSheet(
            "QSlider::groove:horizontal { height:4px; background:#333; border-radius:2px; }"
            "QSlider::handle:horizontal { background:#1976D2; width:18px; height:18px;"
            " margin:-7px 0; border-radius:9px; }"
            "QSlider::sub-page:horizontal { background:#1976D2; border-radius:2px; }"
        )
        self._ev_lbl = QLabel(" 0.0")
        self._ev_lbl.setFixedWidth(34)
        self._ev_lbl.setStyleSheet("color:#aaa; font-size:12px;")
        self._ev_slider.valueChanged.connect(self._on_ev_changed)

        row2.addWidget(ev_lbl)
        row2.addWidget(self._ev_slider, stretch=1)
        row2.addWidget(self._ev_lbl)

        root_v.addLayout(row1)
        root_v.addLayout(row2)
        return bar

    def _build_result_panel(self) -> QWidget:
        """Compact panel that shows the live aggregated result during a session."""
        panel = QWidget()
        panel.setFixedHeight(68)
        panel.setStyleSheet("background: #161616; border-top: 1px solid #252525;")
        panel.hide()

        h = QHBoxLayout(panel)
        h.setContentsMargins(16, 8, 12, 8)
        h.setSpacing(10)

        text_v = QVBoxLayout()
        text_v.setSpacing(2)

        self._live_name = QLabel("Analyzing…")
        self._live_name.setStyleSheet(
            "color: #e0e0e0; font-size: 15px; font-style: italic;"
        )
        text_v.addStretch()
        text_v.addWidget(self._live_name)
        text_v.addStretch()
        h.addLayout(text_v, stretch=1)

        self._photo_count_badge = QLabel("1 image")
        self._photo_count_badge.setAlignment(Qt.AlignCenter)
        self._photo_count_badge.setStyleSheet(
            "background: #1e3a1e; color: #81c784; border-radius: 10px;"
            " padding: 4px 10px; font-size: 11px; font-weight: 700;"
        )
        h.addWidget(self._photo_count_badge)

        return panel

    def _build_session_btns(self) -> QWidget:
        """Row of three buttons shown while a session is in progress."""
        w = QWidget()
        w.setFixedHeight(64)
        w.setStyleSheet("background: #0e0e0e;")
        w.hide()

        h = QHBoxLayout(w)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(8)

        self._cancel_btn = QPushButton("✕ Cancel")
        self._cancel_btn.setFixedHeight(52)
        self._cancel_btn.setStyleSheet(
            "QPushButton { background: #1e1010; color: #ef9a9a;"
            " border: 1px solid #3a1c1c; border-radius: 4px;"
            " font-size: 13px; font-weight: 600; }"
            "QPushButton:pressed { background: #2e1515; }"
        )
        self._cancel_btn.clicked.connect(self._on_cancel_session)

        self._add_photo_btn = QPushButton("+ Add Photo")
        self._add_photo_btn.setFixedHeight(52)
        self._add_photo_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " border: none; border-radius: 4px;"
            " font-size: 14px; font-weight: 600; }"
            "QPushButton:pressed  { background: #0D47A1; }"
            "QPushButton:disabled { background: #1a2030; color: #555; }"
        )
        self._add_photo_btn.clicked.connect(self._on_add_photo)

        self._view_results_btn = QPushButton("✓ View Results")
        self._view_results_btn.setFixedHeight(52)
        self._view_results_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            " border: none; border-radius: 4px;"
            " font-size: 14px; font-weight: 700; }"
            "QPushButton:pressed  { background: #1b5e20; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
        )
        self._view_results_btn.clicked.connect(self._on_view_results)

        h.addWidget(self._cancel_btn,      stretch=2)
        h.addWidget(self._add_photo_btn,   stretch=3)
        h.addWidget(self._view_results_btn, stretch=3)

        return w

    def _build_thumb_strip(self) -> QWidget:
        """Scrollable horizontal strip of captured thumbnails (hidden in idle mode)."""
        outer = QWidget()
        outer.setFixedHeight(96)
        outer.setStyleSheet(
            "background: #0a0a0a; border-top: 1px solid #1e1e1e;"
        )
        outer.hide()

        v = QVBoxLayout(outer)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(0)

        scroll = QScrollArea()
        scroll.setFixedHeight(80)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background: transparent; border: none;")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self._thumb_strip_layout = QHBoxLayout(container)
        self._thumb_strip_layout.setContentsMargins(0, 0, 0, 0)
        self._thumb_strip_layout.setSpacing(6)
        self._thumb_strip_layout.setSizeConstraint(QHBoxLayout.SetFixedSize)

        scroll.setWidget(container)
        scroll.setWidgetResizable(False)
        QScroller.grabGesture(scroll.viewport(), QScroller.TouchGesture)
        self._thumb_scroll = scroll

        v.addWidget(scroll)
        return outer

    def _add_session_thumbnail(self, path: str, index: int):
        """Append a thumbnail card for one captured image to the strip."""
        THUMB_W, THUMB_H = 60, 80

        lbl = _ThumbLabel(index)
        lbl.setFixedSize(THUMB_W, THUMB_H)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(
            "border: 1px solid #2a2a2a; border-radius: 4px; background: #111;"
        )
        lbl.tapped.connect(self._on_thumb_tapped)

        px = QPixmap(path)
        if not px.isNull():
            lbl.setPixmap(
                px.scaled(THUMB_W, THUMB_H,
                          Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        else:
            lbl.setText("?")

        self._thumb_strip_layout.addWidget(lbl)

        # Scroll to show the newly added (rightmost) thumbnail
        QTimer.singleShot(
            50,
            lambda: self._thumb_scroll.horizontalScrollBar().setValue(
                self._thumb_scroll.horizontalScrollBar().maximum()
            ),
        )

    def _clear_thumb_strip(self):
        """Remove all thumbnails from the strip (called on session end / reset)."""
        while self._thumb_strip_layout.count():
            item = self._thumb_strip_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _on_thumb_tapped(self, index: int):
        """Open the full-screen preview at the tapped thumbnail's index."""
        self._preview_overlay.setGeometry(self.rect())
        self._preview_overlay.show_images(self._query_paths, index)

    def on_camera_ready(self):
        """Called by MainWindow after camera starts — enables controls and sets default AF."""
        self._af_combo.setEnabled(True)
        self._res_combo.setEnabled(True)
        self._ev_slider.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._controller.apply_af_mode(DEFAULT_AF)

    def insert_viewfinder(self, picam2):
        """Insert the live preview widget once the camera is ready."""
        if self._vf_placeholder is not None:
            self._vf_placeholder.deleteLater()
            self._vf_placeholder = None

        self._preview = RotatedPreview(picam2, self._controller.get_rotation)
        self._vf_layout.addWidget(self._preview)

    def shutdown(self):
        """Stop all per-screen timers and wait for workers. Called on app close."""
        self._meta_timer.stop()
        if getattr(self, "_preview", None) is not None:
            self._preview.stop()
        for attr in ("_cap_thread", "_id_thread", "_rot_thread"):
            t = getattr(self, attr, None)
            if t and t.isRunning():
                t.quit()
                t.wait(2000)

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    def _on_res_changed(self, label: str):
        self._controller._current_resolution = BAMBOO_RESOLUTIONS[label]

    def _on_ev_changed(self, value: int):
        self._ev_lbl.setText(f"{value / 2.0:+.1f}")
        self._controller.apply_ev(value)

    def _on_rotate_clicked(self):
        if self._busy or self._controller.is_busy:
            return
        new_deg = self._controller.next_rotation()
        self._rotate_btn.setText(f"⟳  {ROTATION_LABELS[new_deg]}")
        self._identify_btn.setEnabled(False)
        self._rotate_btn.setEnabled(False)
        self._status.setText(f"Rotating to {new_deg}°…")

        self._rot_worker = RotateWorker(self._controller.get_picamera2(), new_deg)
        self._rot_thread = QThread()
        self._rot_worker.moveToThread(self._rot_thread)
        self._rot_thread.started.connect(self._rot_worker.run)
        self._rot_worker.finished.connect(lambda: self._on_rotate_done(new_deg))
        self._rot_worker.finished.connect(self._rot_thread.quit)
        self._rot_worker.error.connect(self._on_rotate_error)
        self._rot_worker.error.connect(self._rot_thread.quit)
        self._rot_thread.finished.connect(self._rot_thread.deleteLater)
        self._rot_thread.start()

    def _on_rotate_done(self, degrees: int):
        self._identify_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._controller.apply_af_mode(self._af_combo.currentText())
        self._status.setText(f"Rotated to {degrees}° — Ready")

    def _on_rotate_error(self, msg: str):
        self._identify_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._status.setText(f"Rotation error: {msg}")

    # ------------------------------------------------------------------
    # Identify / session flow
    # ------------------------------------------------------------------

    def _on_identify(self):
        """Start a brand-new identification session (idle → session)."""
        if self._busy or self._controller.is_busy:
            return
        # Reset any leftover state before starting fresh.
        self._query_paths      = []
        self._query_embeddings = []
        self._current_results  = []
        self._capture()

    def _on_add_photo(self):
        """Add another image to the current session."""
        if self._busy or self._controller.is_busy:
            return
        self._add_photo_btn.setEnabled(False)
        self._view_results_btn.setEnabled(False)
        self._capture()

    def _capture(self):
        """Shared capture logic — works in both idle and session modes."""
        self._busy = True
        self._identify_btn.setEnabled(False)
        self._status.setText("Capturing image…")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath  = CAPTURE_DIR / f"identify_{timestamp}.jpg"

        from camera_app import PhotoCaptureWorker
        self._cap_worker = PhotoCaptureWorker(
            self._controller.get_picamera2(),
            filepath,
            self._controller.get_resolution(),
            self._controller.get_rotation(),
        )
        self._cap_thread = QThread()
        self._cap_worker.moveToThread(self._cap_thread)
        self._cap_thread.started.connect(self._cap_worker.run)
        self._cap_worker.finished.connect(self._on_captured)
        self._cap_worker.finished.connect(self._cap_thread.quit)
        self._cap_worker.error.connect(self._on_capture_error)
        self._cap_worker.error.connect(self._cap_thread.quit)
        self._cap_thread.finished.connect(self._cap_thread.deleteLater)
        self._cap_thread.start()

    def _on_captured(self, filepath: str):
        self._controller.is_busy = False
        self._status.setText("Analyzing…")

        all_paths  = self._query_paths + [filepath]
        prototypes = self._db.get_all_prototypes()

        # Encode ONLY the new capture; reuse cached embeddings for prior shots.
        # This keeps the DINO backbone running exactly once per "Add Photo"
        # tap regardless of how many photos the session already has.
        self._id_worker = _MultiIdentifyWorker(
            new_path    = filepath,
            cached_embs = self._query_embeddings,
            all_paths   = all_paths,
            model       = self._model,
            prototypes  = prototypes,
        )
        self._id_thread = QThread()
        self._id_worker.moveToThread(self._id_thread)
        self._id_thread.started.connect(self._id_worker.run)
        self._id_worker.finished.connect(self._on_identified)
        self._id_worker.finished.connect(self._id_thread.quit)
        self._id_worker.error.connect(self._on_id_error)
        self._id_worker.error.connect(self._id_thread.quit)
        self._id_thread.finished.connect(self._id_thread.deleteLater)
        self._id_thread.start()

    def _on_identified(self, all_paths: list, new_emb, results: list):
        self._busy            = False
        self._query_paths     = all_paths
        self._query_embeddings.append(new_emb)
        self._current_results = results

        self._identify_btn.setEnabled(True)
        self._status.setText("Ready")

        # Generate a session ID on the very first capture of a new session.
        if not self._session_active:
            self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Log after every capture so confidence evolution is recorded.
        log_session(
            image_paths=self._query_paths,
            results=self._current_results,
            db=self._db,
            session_id=self._session_id,
            capture_index=len(self._query_paths),
        )

        if not self._session_active:
            self._start_session()
        else:
            self._refresh_session()

    def _on_capture_error(self, msg: str):
        self._busy = False
        self._controller.is_busy = False
        self._identify_btn.setEnabled(True)
        if self._session_active:
            self._add_photo_btn.setEnabled(True)
            self._view_results_btn.setEnabled(True)
        self._status.setText(f"Capture error: {msg}")

    def _on_id_error(self, msg: str):
        self._busy = False
        self._identify_btn.setEnabled(True)
        if self._session_active:
            self._add_photo_btn.setEnabled(True)
            self._view_results_btn.setEnabled(True)
        self._status.setText(f"ID error: {msg}")

    # ------------------------------------------------------------------
    # Session helpers
    # ------------------------------------------------------------------

    def _start_session(self):
        """Switch from idle mode to session mode after the first identification."""
        self._session_active = True
        self._clear_thumb_strip()
        self._add_session_thumbnail(self._query_paths[0], 0)
        self._identify_btn.hide()
        self._result_panel.show()
        self._thumb_strip_widget.show()
        self._session_btns.show()
        self._update_live_result()
        self._add_photo_btn.setEnabled(True)
        self._view_results_btn.setEnabled(True)

    def _refresh_session(self):
        """Update live result and add a thumbnail after each additional image."""
        n = len(self._query_paths)
        self._add_session_thumbnail(self._query_paths[-1], n - 1)
        self._update_live_result()
        self._add_photo_btn.setEnabled(True)
        self._view_results_btn.setEnabled(True)

    def _end_session(self):
        """Return to idle mode (called on Cancel or after emitting identify_done)."""
        self._session_active   = False
        self._session_id       = ""
        self._query_paths      = []
        self._query_embeddings = []
        self._current_results  = []
        self._preview_overlay.hide()
        self._clear_thumb_strip()
        self._result_panel.hide()
        self._thumb_strip_widget.hide()
        self._session_btns.hide()
        self._identify_btn.show()
        self._identify_btn.setEnabled(True)
        self._status.setText("Ready")

    def _on_cancel_session(self):
        self._end_session()

    def _on_view_results(self):
        """Finalise: emit result signal then reset to idle."""
        paths   = list(self._query_paths)
        results = list(self._current_results)
        self._end_session()
        self.identify_done.emit(paths, results)

    # Minimum captures before a live prediction is displayed.  Matches the
    # query size used for OOD tau calibration in model._compute_ood_tau.
    _MIN_QUERY_FOR_RESULT = 3

    def _update_live_result(self):
        """Refresh the live-result panel from _query_paths / _current_results."""
        n     = len(self._query_paths)
        n_str = f"{n} image" if n == 1 else f"{n} images"
        results = self._current_results

        if not results:
            self._live_name.setText("No species registered")
            self._live_name.setStyleSheet("color: #888; font-size: 15px;")
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #252525; color: #666; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            return

        if n < self._MIN_QUERY_FOR_RESULT:
            self._live_name.setText("Collecting…")
            self._live_name.setStyleSheet(
                "color: #888; font-size: 15px; font-style: italic;"
            )
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #252525; color: #666; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            self._add_photo_btn.setText("Add more photo")
            return

        self._add_photo_btn.setText("+ Add Photo")
        sid, conf = results[0]

        if sid == UNIDENTIFIED_ID:
            self._live_name.setText("Cannot identify")
            self._live_name.setStyleSheet(
                "color: #ef9a9a; font-size: 15px; font-style: normal;"
            )
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #2e1010; color: #ef9a9a; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            return

        pct     = int(conf * 100)
        species = self._db.get_species_by_id(sid)
        name    = (
            species.get("scientific_name", f"Species #{sid}")
            if species else f"Species #{sid}"
        )

        if pct >= 80:
            conf_color   = "#81c784"
            badge_style  = (
                "background: #1e3a1e; color: #81c784; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        elif pct >= 50:
            conf_color  = "#ffcc02"
            badge_style = (
                "background: #2a2010; color: #ffcc02; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        else:
            conf_color  = "#e57373"
            badge_style = (
                "background: #2a1010; color: #e57373; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )

        self._live_name.setText(name)
        self._live_name.setStyleSheet(
            "color: #e0e0e0; font-size: 15px; font-style: italic;"
        )
        self._photo_count_badge.setText(n_str)
        self._photo_count_badge.setStyleSheet(badge_style)

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _update_status(self):
        if self._busy:
            return
        meta = self._controller.get_metadata()
        if not meta:
            return
        iso        = meta.get("ISO", "--")
        shutter_us = meta.get("ExposureTime", 0)
        shutter    = f"1/{int(1e6 / shutter_us)}" if shutter_us > 0 else "--"
        lux        = meta.get("Lux", None)
        lux_str    = f"   Lux: {lux:.0f}" if lux is not None else ""
        self._status.setText(f"ISO: {iso}   Shutter: {shutter}s{lux_str}")
