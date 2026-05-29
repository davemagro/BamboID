from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QScroller,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from bamboo.model import UNIDENTIFIED_ID
from bamboo.widgets.species_card import SpeciesCard


class _ClickableLabel(QLabel):
    clicked = pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class _FullImageOverlay(QWidget):
    """Full-screen overlay that shows the captured image; tap anywhere to dismiss."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background: #000;")
        self.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._img_label = QLabel()
        self._img_label.setAlignment(Qt.AlignCenter)
        self._img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self._img_label, stretch=1)

        hint = QLabel("Tap anywhere to close")
        hint.setAlignment(Qt.AlignCenter)
        hint.setFixedHeight(32)
        hint.setStyleSheet("color: #555; font-size: 11px; background: #000;")
        layout.addWidget(hint)

    def show_image(self, filepath: str):
        self._filepath = filepath
        self._reload()
        self.show()
        self.raise_()

    def _reload(self):
        pixmap = QPixmap(self._filepath)
        if not pixmap.isNull():
            self._img_label.setPixmap(
                pixmap.scaled(
                    self.width() or 480,
                    (self.height() - 32) or 600,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible():
            self._reload()

    def mousePressEvent(self, event):
        self.hide()

_CONF = {
    "green":  "background:#2e7d32; color:white; padding:4px 14px; border-radius:12px; font-weight:700; font-size:13px;",
    "yellow": "background:#f57f17; color:white; padding:4px 14px; border-radius:12px; font-weight:700; font-size:13px;",
    "red":    "background:#b71c1c; color:white; padding:4px 14px; border-radius:12px; font-weight:700; font-size:13px;",
}


class ResultScreen(QWidget):
    """Displays identification result and full species profile."""

    go_back     = pyqtSignal()
    go_register = pyqtSignal()

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self._db = db
        self._build_ui()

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

        back_btn = QPushButton("← Back")
        back_btn.setFixedWidth(80)
        back_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #81c784;"
            " border: none; font-size: 14px; }"
            "QPushButton:pressed { color: #4caf50; }"
        )
        back_btn.clicked.connect(self.go_back)

        self._title = QLabel("Identification Result")
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")
        title = self._title

        top_h.addWidget(back_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addSpacing(80)
        root.addWidget(top)

        # ── Thumbnail strip + confidence ──────────────────────────────
        info = QWidget()
        self._info_widget = info
        info.setFixedHeight(148)
        info.setStyleSheet("background: #111;")
        info_v = QVBoxLayout(info)
        info_v.setContentsMargins(12, 10, 12, 8)
        info_v.setSpacing(10)

        # Scrollable horizontal thumbnail strip
        strip_container = QWidget()
        strip_container.setStyleSheet("background: transparent;")
        self._thumb_layout = QHBoxLayout(strip_container)
        self._thumb_layout.setContentsMargins(0, 0, 0, 0)
        self._thumb_layout.setSpacing(6)
        self._thumb_layout.setSizeConstraint(QHBoxLayout.SetFixedSize)

        self._thumb_scroll = QScrollArea()
        self._thumb_scroll.setFixedHeight(88)
        self._thumb_scroll.setWidget(strip_container)
        self._thumb_scroll.setWidgetResizable(False)
        self._thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setFrameShape(QFrame.NoFrame)
        self._thumb_scroll.setStyleSheet("background: transparent; border: none;")
        QScroller.grabGesture(
            self._thumb_scroll.viewport(), QScroller.TouchGesture
        )
        info_v.addWidget(self._thumb_scroll)

        # Confidence row (centred below the strip)
        conf_row = QHBoxLayout()
        conf_row.setSpacing(8)
        conf_row.addStretch()

        self._conf_lbl = QLabel("Confidence")
        self._conf_lbl.setStyleSheet("color: #888; font-size: 11px;")
        conf_row.addWidget(self._conf_lbl)

        self._conf_badge = QLabel("—")
        self._conf_badge.setAlignment(Qt.AlignCenter)
        self._conf_badge.setStyleSheet(_CONF["green"])
        conf_row.addWidget(self._conf_badge)

        conf_row.addStretch()
        info_v.addLayout(conf_row)

        root.addWidget(info)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        root.addWidget(sep)

        # ── Species profile card ──────────────────────────────────────
        self._card = SpeciesCard()
        root.addWidget(self._card, stretch=1)

        # ── Register button ───────────────────────────────────────────
        self._reg_btn = QPushButton("Register as New Species")
        self._reg_btn.setFixedHeight(56)
        self._reg_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 15px; font-weight: 600; border: none; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        self._reg_btn.clicked.connect(self.go_register)
        root.addWidget(self._reg_btn)

        # Full-image overlay — parented to self so it covers the whole screen
        self._overlay = _FullImageOverlay(self)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._overlay.setGeometry(self.rect())

    # ------------------------------------------------------------------

    def load_result(self, image_paths: list, results: list):
        """Populate the screen with one or more query images and aggregated results.

        Args:
            image_paths: List of captured image file paths (1 or more).
            results:     [(species_id, confidence 0–1), …] sorted desc.
                         Pass [] when no prototypes are registered yet.
        """
        self._title.setText("Identification Result")
        self._show_identify_ui(True)

        # ── Rebuild thumbnail strip ───────────────────────────────────────
        # Clear old thumbnails
        while self._thumb_layout.count():
            item = self._thumb_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        THUMB_W, THUMB_H = 62, 82
        image_paths = image_paths if isinstance(image_paths, list) else [image_paths]

        for path in image_paths:
            lbl = _ClickableLabel()
            lbl.setFixedSize(THUMB_W, THUMB_H)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(
                "border: 1px solid #444; border-radius: 3px; background: #000;"
            )
            lbl.setCursor(Qt.PointingHandCursor)
            px = QPixmap(path)
            if not px.isNull():
                lbl.setPixmap(
                    px.scaled(THUMB_W, THUMB_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            else:
                lbl.setText("?")
            # Each thumbnail shows its own image in the overlay
            lbl.clicked.connect(lambda p=path: self._on_thumb_clicked(p))
            self._thumb_layout.addWidget(lbl)

        # Scroll to the rightmost (latest) thumbnail
        QTimer.singleShot(
            50,
            lambda: self._thumb_scroll.horizontalScrollBar().setValue(
                self._thumb_scroll.horizontalScrollBar().maximum()
            ),
        )

        # ── Confidence + species card ─────────────────────────────────────
        if not results:
            self._conf_lbl.setText("Result")
            self._conf_badge.setText("No species registered")
            self._conf_badge.setStyleSheet(_CONF["red"])
            self._card.clear()
            return

        species_id, confidence = results[0]

        # "Cannot be identified" sentinel
        if species_id == UNIDENTIFIED_ID:
            self._conf_lbl.setText("Result")
            self._conf_badge.setText("Cannot identify")
            self._conf_badge.setStyleSheet(_CONF["red"])
            self._card.clear()
            return

        pct = int(confidence * 100)
        self._conf_lbl.setText("Confidence")
        self._conf_badge.setText(f"{pct}% match")
        if pct >= 80:
            self._conf_badge.setStyleSheet(_CONF["green"])
        elif pct >= 50:
            self._conf_badge.setStyleSheet(_CONF["yellow"])
        else:
            self._conf_badge.setStyleSheet(_CONF["red"])

        species = self._db.get_species_by_id(species_id)
        if species:
            self._card.set_species(species)
        else:
            self._card.clear()

    def _on_thumb_clicked(self, path: str):
        self._overlay.setGeometry(self.rect())
        self._overlay.show_image(path)

    def show_profile(self, species_id: int):
        """Show a species profile without confidence UI (used from species list)."""
        self._title.setText("Species Profile")
        self._show_identify_ui(False)   # hides _info_widget (thumbnail strip + confidence)
        self._card.clear()

        species = self._db.get_species_by_id(species_id)
        if species:
            self._card.set_species(species)

    def _show_identify_ui(self, visible: bool):
        """Toggle visibility of identification-specific widgets."""
        self._info_widget.setVisible(visible)
        self._reg_btn.setVisible(visible)
