import sys
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from camera_app import (
    AF_MODES,
    DEFAULT_RESOLUTION,
    PREVIEW_SIZE,
    RESOLUTIONS,
    ROTATION_LABELS,
    PhotoCaptureWorker,
    RotatedPreview,
    RotateWorker,
)
from bamboo.widgets.drawer import (
    MODE_BAMBOID, MODE_COLLECT, install_drawer, reflow_drawer,
)

NO_GL = "--no-gl" in sys.argv

_COMBO_SS = (
    "QComboBox {"
    "  background: #252525; color: #ddd;"
    "  border: 1px solid #383838; border-radius: 4px;"
    "  padding: 2px 6px; font-size: 12px;"
    "}"
    "QComboBox::drop-down { border: none; }"
    "QComboBox QAbstractItemView {"
    "  background: #252525; color: #ddd;"
    "  selection-background-color: #1976D2;"
    "}"
)

THUMB_SIZE = 82


class _Thumbnail(QLabel):
    """Thumbnail; tap opens a fullscreen preview."""

    clicked = pyqtSignal(str)

    def __init__(self, filepath: str, parent=None):
        super().__init__(parent)
        self._filepath = filepath
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(THUMB_SIZE, THUMB_SIZE)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("border: 1px solid #333; border-radius: 3px;")
        px = QPixmap(filepath)
        if not px.isNull():
            self.setPixmap(px.scaled(
                THUMB_SIZE, THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))

    def mousePressEvent(self, _event):
        self.clicked.emit(self._filepath)


class _FullscreenViewer(QDialog):
    """Fullscreen preview of a captured image with delete + close buttons."""

    delete_requested = pyqtSignal(str)

    def __init__(self, filepath: str, parent=None):
        super().__init__(parent)
        self._filepath = filepath
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Dialog)
        self.setStyleSheet("background: #000;")
        self.setModal(True)

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)

        # Image
        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignCenter)
        self._img_lbl.setStyleSheet("background: #000;")
        self._img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        v.addWidget(self._img_lbl, stretch=1)

        # Bottom bar
        bar = QWidget()
        bar.setFixedHeight(64)
        bar.setStyleSheet("background: #111;")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 8, 12, 8)
        h.setSpacing(10)

        del_btn = QPushButton("🗑  Delete")
        del_btn.setFixedHeight(48)
        del_btn.setStyleSheet(
            "QPushButton { background: #3a1a1a; color: #e57373;"
            "  border: none; border-radius: 4px;"
            "  font-size: 14px; font-weight: 600; padding: 0 16px; }"
            "QPushButton:pressed { background: #5a2020; }"
        )
        del_btn.clicked.connect(self._on_delete)

        close_btn = QPushButton("Close")
        close_btn.setFixedHeight(48)
        close_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            "  border: none; border-radius: 4px;"
            "  font-size: 14px; font-weight: 600; padding: 0 22px; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        close_btn.clicked.connect(self.accept)

        h.addWidget(del_btn)
        h.addStretch(1)
        h.addWidget(close_btn)
        v.addWidget(bar)

    def showEvent(self, event):
        super().showEvent(event)
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        self._rescale_pixmap()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._rescale_pixmap()

    def _rescale_pixmap(self):
        px = QPixmap(self._filepath)
        if px.isNull():
            return
        area = self._img_lbl.size()
        self._img_lbl.setPixmap(px.scaled(
            area, Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def _on_delete(self):
        reply = QMessageBox.question(
            self, "Delete Image",
            "Delete this image?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.delete_requested.emit(self._filepath)
            self.accept()


class CaptureScreen(QWidget):
    """Live camera capture screen — single-session, fullscreen preview on thumbs."""

    new_session_requested = pyqtSignal()
    mode_changed          = pyqtSignal(str)  # "bamboid" | "collect"
    close_app             = pyqtSignal()

    def __init__(self, controller, parent=None):
        super().__init__(parent)
        self._controller = controller
        self._session_id: str = ""
        self._session_dir: Path | None = None
        self._image_paths: list = []
        self._vf_inserted = False
        self._cap_worker = None
        self._cap_thread = None
        self._rotate_worker = None
        self._rotate_thread = None
        self._build_ui()

        # Drawer overlay
        self._drawer, self._backdrop = install_drawer(self, MODE_COLLECT)
        self._drawer.mode_changed.connect(self._on_drawer_mode)
        self._drawer.item_clicked.connect(self._on_drawer_item)
        self._drawer.add_nav_item("new_session", "🆕  New Session")

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

        outer.addWidget(self._build_top_bar())
        outer.addWidget(self._build_vf_container(), stretch=1)
        outer.addWidget(self._make_sep())
        outer.addWidget(self._build_controls_row())
        outer.addWidget(self._make_sep())
        outer.addWidget(self._build_capture_row())
        outer.addWidget(self._make_sep())
        outer.addWidget(self._build_thumb_strip())

    def _build_top_bar(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(52)
        bar.setStyleSheet("background: #141414;")
        h = QHBoxLayout(bar)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(8)

        burger_btn = QPushButton("☰")
        burger_btn.setFixedWidth(40)
        burger_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #ccc;"
            " border: none; font-size: 22px; font-weight: 600; }"
            "QPushButton:pressed { color: #81c784; }"
        )
        burger_btn.clicked.connect(self._open_drawer)
        self._burger_btn = burger_btn

        self._session_lbl = QLabel("—")
        self._session_lbl.setStyleSheet("color: #aaa; font-size: 12px;")
        self._session_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        self._counter_lbl = QLabel("0 images")
        self._counter_lbl.setStyleSheet(
            "color: #81c784; font-size: 14px; font-weight: 700;"
        )
        self._counter_lbl.setFixedWidth(80)
        self._counter_lbl.setAlignment(Qt.AlignCenter)

        new_btn = QPushButton("+ New")
        new_btn.setFixedWidth(70)
        new_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            "  border: none; border-radius: 4px;"
            "  font-size: 13px; font-weight: 600; padding: 6px 10px; }"
            "QPushButton:pressed { background: #1b5e20; }"
        )
        new_btn.clicked.connect(self._on_new_session)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(36, 36)
        close_btn.setStyleSheet(
            "QPushButton { background: #3a1a1a; color: #e57373;"
            "  border: none; border-radius: 4px; font-size: 16px; font-weight: 700; }"
            "QPushButton:pressed { background: #5a2020; }"
        )
        close_btn.clicked.connect(self.close_app)

        h.addWidget(burger_btn)
        h.addWidget(self._session_lbl)
        h.addWidget(self._counter_lbl)
        h.addWidget(new_btn)
        h.addWidget(close_btn)
        return bar

    def _build_vf_container(self) -> QWidget:
        self._vf_container = QWidget()
        self._vf_container.setStyleSheet("background: black;")
        self._vf_layout = QVBoxLayout(self._vf_container)
        self._vf_layout.setContentsMargins(0, 0, 0, 0)
        self._vf_placeholder = QLabel("Initialising camera…")
        self._vf_placeholder.setAlignment(Qt.AlignCenter)
        self._vf_placeholder.setStyleSheet("color: #555; font-size: 16px;")
        self._vf_layout.addWidget(self._vf_placeholder)
        return self._vf_container

    def _build_controls_row(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(52)
        bar.setStyleSheet("background: #161616;")
        h = QHBoxLayout(bar)
        h.setContentsMargins(10, 6, 10, 6)
        h.setSpacing(8)

        self._res_combo = QComboBox()
        self._res_combo.setStyleSheet(_COMBO_SS)
        self._res_combo.setFixedWidth(110)
        for lbl in RESOLUTIONS:
            self._res_combo.addItem(lbl)
        self._res_combo.setCurrentText(DEFAULT_RESOLUTION)
        self._res_combo.currentTextChanged.connect(self._controller.set_resolution)

        self._af_combo = QComboBox()
        self._af_combo.setStyleSheet(_COMBO_SS)
        self._af_combo.setFixedWidth(82)
        self._af_combo.addItems(AF_MODES)
        self._af_combo.currentTextChanged.connect(self._controller.apply_af_mode)

        self._ev_slider = QSlider(Qt.Horizontal)
        self._ev_slider.setRange(-16, 16)
        self._ev_slider.setValue(0)
        self._ev_slider.setMinimumWidth(60)
        self._ev_slider.setStyleSheet(
            "QSlider::groove:horizontal {"
            "  height: 4px; background: #333; border-radius: 2px;"
            "}"
            "QSlider::handle:horizontal {"
            "  background: #1976D2; width: 16px; height: 16px;"
            "  margin: -6px 0; border-radius: 8px;"
            "}"
            "QSlider::sub-page:horizontal { background: #1976D2; border-radius: 2px; }"
        )
        self._ev_lbl = QLabel(" 0.0")
        self._ev_lbl.setFixedWidth(34)
        self._ev_lbl.setStyleSheet("color: #aaa; font-size: 12px;")
        self._ev_slider.valueChanged.connect(self._on_ev_changed)

        self._rotate_btn = QPushButton(f"⟳  {ROTATION_LABELS[self._controller.get_rotation()]}")
        self._rotate_btn.setFixedHeight(36)
        self._rotate_btn.setFixedWidth(72)
        self._rotate_btn.setStyleSheet(
            "QPushButton {"
            "  background: #1e2d1e; color: #81c784;"
            "  border: 1px solid #2e4d2e; border-radius: 5px;"
            "  font-size: 13px; font-weight: 600;"
            "}"
            "QPushButton:disabled { background: #1a1a1a; color: #555; border-color: #333; }"
            "QPushButton:pressed  { background: #0d1f0d; }"
        )
        self._rotate_btn.clicked.connect(self._on_rotate)

        h.addWidget(self._res_combo)
        h.addWidget(self._af_combo)
        h.addStretch(1)
        h.addWidget(self._ev_slider, stretch=1)
        h.addWidget(self._ev_lbl)
        h.addWidget(self._rotate_btn)
        return bar

    def _build_capture_row(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(72)
        bar.setStyleSheet("background: #111111;")
        h = QHBoxLayout(bar)
        h.setContentsMargins(12, 10, 12, 10)

        self._capture_btn = QPushButton("  📷  Capture")
        self._capture_btn.setFixedHeight(52)
        self._capture_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._capture_btn.setStyleSheet(
            "QPushButton {"
            "  background: #1565C0; color: white;"
            "  font-size: 17px; font-weight: 700; border: none; border-radius: 5px;"
            "}"
            "QPushButton:disabled { background: #141e2e; color: #444; }"
            "QPushButton:pressed  { background: #0D47A1; }"
        )
        self._capture_btn.clicked.connect(self._on_capture)
        h.addWidget(self._capture_btn)
        return bar

    def _build_thumb_strip(self) -> QWidget:
        container = QWidget()
        container.setFixedHeight(THUMB_SIZE + 20)
        container.setStyleSheet("background: #141414;")

        h = QHBoxLayout(container)
        h.setContentsMargins(4, 6, 4, 6)

        self._thumb_scroll = QScrollArea()
        self._thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setWidgetResizable(True)
        self._thumb_scroll.setStyleSheet("background: #141414; border: none;")

        self._thumb_inner = QWidget()
        self._thumb_inner.setStyleSheet("background: #141414;")
        self._thumb_hbox = QHBoxLayout(self._thumb_inner)
        self._thumb_hbox.setAlignment(Qt.AlignLeft)
        self._thumb_hbox.setSpacing(6)
        self._thumb_hbox.setContentsMargins(2, 0, 2, 0)

        self._thumb_scroll.setWidget(self._thumb_inner)
        h.addWidget(self._thumb_scroll)
        return container

    @staticmethod
    def _make_sep() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        return sep

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert_viewfinder(self, picam2):
        if self._vf_inserted:
            return
        self._vf_inserted = True
        self._vf_placeholder.deleteLater()
        self._vf_placeholder = None

        if picam2 is None:
            lbl = QLabel("Camera unavailable")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color: #555; font-size: 16px;")
            self._vf_layout.addWidget(lbl)
            return

        self._preview = RotatedPreview(picam2, self._controller.get_rotation)
        self._vf_layout.addWidget(self._preview)

    # ------------------------------------------------------------------
    # Drawer
    # ------------------------------------------------------------------

    def _open_drawer(self):
        self._backdrop.setGeometry(0, 0, self.width(), self.height())
        self._backdrop.show()
        self._backdrop.raise_()
        self._drawer.slide_in()

    def _close_drawer(self):
        self._backdrop.hide()
        self._drawer.slide_out()

    def _on_drawer_item(self, key: str):
        self._close_drawer()
        if key == "new_session":
            self._on_new_session()

    def _on_drawer_mode(self, mode: str):
        self._close_drawer()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)

    # ------------------------------------------------------------------

    def shutdown(self):
        """Stop preview timer and wait for any in-flight workers."""
        if getattr(self, "_preview", None) is not None:
            self._preview.stop()
        for attr in ("_cap_thread", "_rotate_thread"):
            t = getattr(self, attr, None)
            if t and t.isRunning():
                t.quit()
                t.wait(2000)

    def start_session(self, session_id: str, session_dir: Path):
        self._session_id = session_id
        self._session_dir = session_dir
        self._image_paths = []
        self._session_lbl.setText(f"Session  ·  {session_id}")
        self._clear_thumbnails()
        self._update_counter()

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def _on_capture(self):
        if self._controller.is_busy or self._session_dir is None:
            return

        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath = self._session_dir / f"img_{ts}.jpg"

        self._controller.is_busy = True
        self._capture_btn.setEnabled(False)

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
        self._capture_btn.setEnabled(True)
        self._image_paths.append(filepath)
        self._add_thumbnail(filepath)
        self._update_counter()

    def _on_capture_error(self, msg: str):
        self._controller.is_busy = False
        self._capture_btn.setEnabled(True)
        QMessageBox.warning(self, "Capture Error", msg)

    def _on_new_session(self):
        self.new_session_requested.emit()

    # ------------------------------------------------------------------
    # Rotation
    # ------------------------------------------------------------------

    def _on_rotate(self):
        if self._controller.is_busy:
            return
        new_deg = self._controller.next_rotation()
        self._rotate_btn.setText(f"⟳  {ROTATION_LABELS[new_deg]}")
        self._rotate_btn.setEnabled(False)
        self._capture_btn.setEnabled(False)

        picam2 = self._controller.get_picamera2()
        if picam2 is None:
            self._rotate_btn.setEnabled(True)
            self._capture_btn.setEnabled(True)
            return

        self._rotate_worker = RotateWorker(picam2, new_deg)
        self._rotate_thread = QThread()
        self._rotate_worker.moveToThread(self._rotate_thread)
        self._rotate_thread.started.connect(self._rotate_worker.run)
        self._rotate_worker.finished.connect(self._on_rotate_done)
        self._rotate_worker.finished.connect(self._rotate_thread.quit)
        self._rotate_worker.error.connect(self._on_rotate_done)
        self._rotate_worker.error.connect(self._rotate_thread.quit)
        self._rotate_thread.finished.connect(self._rotate_thread.deleteLater)
        self._rotate_thread.start()

    def _on_rotate_done(self, *_):
        self._rotate_btn.setEnabled(True)
        self._capture_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # Thumbnails
    # ------------------------------------------------------------------

    def _on_ev_changed(self, value: int):
        self._ev_lbl.setText(f"{value / 2.0:+.1f}")
        self._controller.apply_ev(value)

    def _add_thumbnail(self, filepath: str):
        thumb = _Thumbnail(filepath)
        thumb.clicked.connect(self._open_fullscreen)
        self._thumb_hbox.addWidget(thumb)
        QTimer.singleShot(
            50,
            lambda: self._thumb_scroll.horizontalScrollBar().setValue(
                self._thumb_scroll.horizontalScrollBar().maximum()
            ),
        )

    def _open_fullscreen(self, filepath: str):
        viewer = _FullscreenViewer(filepath, self)
        viewer.delete_requested.connect(self._delete_image)
        viewer.exec_()

    def _delete_image(self, filepath: str):
        if filepath in self._image_paths:
            self._image_paths.remove(filepath)

        for i in range(self._thumb_hbox.count()):
            item = self._thumb_hbox.itemAt(i)
            w = item.widget() if item else None
            if isinstance(w, _Thumbnail) and w._filepath == filepath:
                self._thumb_hbox.removeItem(item)
                w.deleteLater()
                break

        try:
            Path(filepath).unlink(missing_ok=True)
        except Exception:
            pass

        self._update_counter()

    def _clear_thumbnails(self):
        while self._thumb_hbox.count():
            item = self._thumb_hbox.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

    def _update_counter(self):
        n = len(self._image_paths)
        self._counter_lbl.setText(f"{n} image{'s' if n != 1 else ''}")
