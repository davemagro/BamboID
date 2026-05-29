"""Reusable left-side drawer with overlay backdrop and mode selector.

Each screen owns its own Drawer instance. The mode selector at the top
emits `mode_changed` (str), which MainWindow listens to in order to swap
the active stack page (BamboID flow ↔ Data Collection flow).

The drawer body has a public `content_layout` (QVBoxLayout) that callers
append items into — nav buttons, toggles, anything.
"""

from PyQt5.QtCore import (
    QEasingCurve, QPropertyAnimation, QRect, Qt, pyqtSignal,
)
from PyQt5.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
    QWidget,
)

DRAWER_WIDTH = 260
DRAWER_ANIM_MS = 220

MODE_BAMBOID = "bamboid"
MODE_COLLECT = "collect"

_MODES = [
    (MODE_BAMBOID, "BamboID"),
    (MODE_COLLECT, "Data Collection"),
]


class _Backdrop(QWidget):
    clicked = pyqtSignal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setStyleSheet("background: rgba(0, 0, 0, 140);")
        self.hide()

    def mousePressEvent(self, _event):
        self.clicked.emit()


class Drawer(QFrame):
    item_clicked  = pyqtSignal(str)
    mode_changed  = pyqtSignal(str)

    def __init__(self, parent, current_mode: str = MODE_BAMBOID):
        super().__init__(parent)
        self.setStyleSheet(
            "Drawer { background: #1a1a1a; border-right: 1px solid #2a2a2a; }"
        )
        self.setFixedWidth(DRAWER_WIDTH)
        self.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        header = QWidget()
        header.setFixedHeight(64)
        header.setStyleSheet("background: #141414;")
        h = QHBoxLayout(header)
        h.setContentsMargins(16, 0, 16, 0)
        title = QLabel("BamboID")
        title.setStyleSheet("color: #81c784; font-size: 16px; font-weight: 700;")
        h.addWidget(title)
        h.addStretch(1)
        outer.addWidget(header)

        # Mode selector
        mode_wrap = QWidget()
        mw = QVBoxLayout(mode_wrap)
        mw.setContentsMargins(16, 12, 16, 12)
        mw.setSpacing(4)
        mode_lbl = QLabel("Mode")
        mode_lbl.setStyleSheet("color: #888; font-size: 11px;")
        self._mode_combo = QComboBox()
        self._mode_combo.setStyleSheet(
            "QComboBox { background:#252525; color:#e0e0e0;"
            " border:1px solid #383838; border-radius:4px;"
            " padding:6px 8px; font-size:14px; }"
            "QComboBox::drop-down { border:none; }"
            "QComboBox QAbstractItemView { background:#252525; color:#e0e0e0;"
            " selection-background-color:#2e7d32; }"
        )
        for key, label in _MODES:
            self._mode_combo.addItem(label, key)
        # Set current without firing the signal yet
        idx = next((i for i, (k, _) in enumerate(_MODES) if k == current_mode), 0)
        self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_index)
        mw.addWidget(mode_lbl)
        mw.addWidget(self._mode_combo)
        outer.addWidget(mode_wrap)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        outer.addWidget(sep)

        # Content area (callers populate this)
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 8, 0, 8)
        self.content_layout.setSpacing(0)
        outer.addLayout(self.content_layout)
        outer.addStretch(1)

        self._anim = QPropertyAnimation(self, b"geometry")
        self._anim.setDuration(DRAWER_ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    # ----- public API ---------------------------------------------------

    def add_nav_item(self, key: str, label: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setFixedHeight(52)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background: transparent; color: #e0e0e0;"
            " border: none; text-align: left; padding-left: 22px;"
            " font-size: 15px; }"
            "QPushButton:hover  { background: #232323; }"
            "QPushButton:pressed { background: #2e7d32; color: white; }"
        )
        btn.clicked.connect(lambda _=False, k=key: self.item_clicked.emit(k))
        self.content_layout.addWidget(btn)
        return btn

    def add_separator(self):
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a; margin: 8px 16px;")
        self.content_layout.addWidget(sep)

    def set_mode(self, mode: str):
        """Update the mode dropdown without emitting a signal."""
        idx = next((i for i, (k, _) in enumerate(_MODES) if k == mode), 0)
        self._mode_combo.blockSignals(True)
        self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.blockSignals(False)

    # ----- animation ----------------------------------------------------

    def slide_in(self):
        h = self.parent().height()
        self.setGeometry(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h)
        self.show()
        self.raise_()
        self._anim.stop()
        try:
            self._anim.finished.disconnect()
        except TypeError:
            pass
        self._anim.setStartValue(QRect(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h))
        self._anim.setEndValue(QRect(0, 0, DRAWER_WIDTH, h))
        self._anim.start()

    def slide_out(self):
        h = self.parent().height()
        self._anim.stop()
        try:
            self._anim.finished.disconnect()
        except TypeError:
            pass
        self._anim.setStartValue(self.geometry())
        self._anim.setEndValue(QRect(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h))
        self._anim.finished.connect(self.hide)
        self._anim.start()

    def _on_mode_index(self, idx: int):
        key = self._mode_combo.itemData(idx)
        self.mode_changed.emit(key)


def install_drawer(screen: QWidget, current_mode: str = MODE_BAMBOID):
    """Create a drawer + backdrop as children of `screen`.

    Returns (drawer, backdrop). Caller is responsible for:
      * adding nav items via drawer.add_nav_item(...)
      * wiring drawer.item_clicked and drawer.mode_changed
      * calling drawer.slide_in() / slide_out() from a burger handler
      * resyncing geometry on resizeEvent (helper provided below)
    """
    backdrop = _Backdrop(screen)
    drawer = Drawer(screen, current_mode=current_mode)
    backdrop.clicked.connect(lambda: (backdrop.hide(), drawer.slide_out()))
    return drawer, backdrop


def reflow_drawer(screen: QWidget, drawer: Drawer, backdrop: _Backdrop):
    """Call from screen.resizeEvent to keep overlay sized correctly."""
    if backdrop.isVisible():
        backdrop.setGeometry(0, 0, screen.width(), screen.height())
    if drawer.isVisible():
        drawer.setGeometry(0, 0, DRAWER_WIDTH, screen.height())
