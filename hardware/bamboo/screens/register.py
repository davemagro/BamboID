import shutil
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from bamboo.widgets.drawer import MODE_BAMBOID, install_drawer, reflow_drawer

CAPTURE_DIR = Path.home() / "Pictures" / "bamboid"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "species"

_INPUT_SS = (
    "QLineEdit, QTextEdit {"
    "  background: #1c1c1c; color: #ddd;"
    "  border: 1px solid #333; border-radius: 4px;"
    "  padding: 8px; font-size: 13px;"
    "}"
    "QLineEdit:focus, QTextEdit:focus { border-color: #1976D2; }"
)
_LABEL_SS = "color: #888; font-size: 11px; font-weight: 700; letter-spacing: 1px;"


def _label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(_LABEL_SS)
    return lbl


class _SaveWorker(QObject):
    finished = pyqtSignal(int)   # species_id
    error    = pyqtSignal(str)

    def __init__(self, db, model, fields: tuple, image_paths: list):
        super().__init__()
        self._db     = db
        self._model  = model
        self._fields = fields        # (sci, com, origin, desc, uses, prop)
        self._images = image_paths

    @pyqtSlot()
    def run(self):
        try:
            scientific_name = self._fields[0]
            species_id = self._db.add_species(*self._fields)

            dest_dir = _DATA_DIR / scientific_name.replace(" ", "_")
            dest_dir.mkdir(parents=True, exist_ok=True)

            dest_paths = []
            for i, src in enumerate(self._images):
                ext  = Path(src).suffix or ".jpg"
                dest = dest_dir / f"support_{i + 1:03d}{ext}"
                shutil.copy2(src, dest)
                self._db.add_species_image(species_id, str(dest), is_support=True)
                dest_paths.append(str(dest))

            prototype = self._model.compute_prototype(dest_paths)
            self._db.save_prototype(species_id, prototype)

            self.finished.emit(species_id)
        except Exception as exc:
            self.error.emit(str(exc))


class RegisterScreen(QWidget):
    """Registration form: species details + configurable support image capture."""

    go_back       = pyqtSignal()
    go_species    = pyqtSignal()   # navigate to species list after successful save
    nav_requested = pyqtSignal(str)
    mode_changed  = pyqtSignal(str)

    def __init__(self, controller, model, db, parent=None):
        super().__init__(parent)
        self._controller  = controller
        self._model       = model
        self._db          = db
        self._captured: list[str] = []
        self._save_worker = None
        self._save_thread = None
        self._cap_worker  = None
        self._cap_thread  = None
        self._build_ui()

        # ── Drawer ────────────────────────────────────────────────────
        self._drawer, self._backdrop = install_drawer(self, MODE_BAMBOID)
        self._drawer.item_clicked.connect(self._on_drawer_item)
        self._drawer.mode_changed.connect(self._on_drawer_mode)
        for key, label in (
            ("identify", "📷  Identify"),
            ("species",  "🌿  Species"),
            ("register", "➕  Register"),
            ("sync",     "☁️  Sync Gallery"),
        ):
            self._drawer.add_nav_item(key, label)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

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

        title = QLabel("Register New Species")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        back_btn = QPushButton("← Back")
        back_btn.setFixedWidth(72)
        back_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #81c784;"
            " border: none; font-size: 14px; }"
            "QPushButton:pressed { color: #4caf50; }"
        )
        back_btn.clicked.connect(self.go_back)

        top_h.addWidget(burger_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(back_btn)
        outer.addWidget(top)

        # ── Scrollable form ───────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: #111;")
        from PyQt5.QtWidgets import QScroller
        QScroller.grabGesture(scroll.viewport(), QScroller.TouchGesture)

        form_w = QWidget()
        form_w.setStyleSheet("background: #111;")
        form = QVBoxLayout(form_w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(14)

        def section(lbl_text, widget):
            box = QVBoxLayout()
            box.setSpacing(4)
            box.addWidget(_label(lbl_text))
            box.addWidget(widget)
            return box

        self._sci  = QLineEdit(); self._sci.setPlaceholderText("e.g. Bambusa vulgaris")
        self._com  = QLineEdit(); self._com.setPlaceholderText("e.g. Kawayan tinik")
        self._ori  = QLineEdit(); self._ori.setPlaceholderText("e.g. Southeast Asia, Philippines")
        self._desc = QTextEdit(); self._desc.setFixedHeight(88); self._desc.setPlaceholderText("Brief description…")
        self._uses = QTextEdit(); self._uses.setFixedHeight(88); self._uses.setPlaceholderText("Known / common uses…")
        self._prop = QTextEdit(); self._prop.setFixedHeight(88); self._prop.setPlaceholderText("Propagation methods…")

        for w in (self._sci, self._com, self._ori, self._desc, self._uses, self._prop):
            w.setStyleSheet(_INPUT_SS)
        for w in (self._sci, self._com, self._ori):
            w.textChanged.connect(self._refresh_save_btn)
        for w in (self._desc, self._uses, self._prop):
            w.textChanged.connect(self._refresh_save_btn)

        form.addLayout(section("SCIENTIFIC NAME *", self._sci))
        form.addLayout(section("COMMON NAME", self._com))
        form.addLayout(section("ORIGIN & DISTRIBUTION", self._ori))
        form.addLayout(section("DESCRIPTION", self._desc))
        form.addLayout(section("KNOWN / COMMON USES", self._uses))
        form.addLayout(section("PROPAGATION METHODS", self._prop))

        # Separator
        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color:#2a2a2a;")
        form.addWidget(sep)

        # Minimum image spinner
        min_row = QHBoxLayout()
        min_row.addWidget(_label("MINIMUM SUPPORT IMAGES"))
        min_row.addStretch()
        self._min_spin = QSpinBox()
        self._min_spin.setRange(1, 20)
        self._min_spin.setValue(5)
        self._min_spin.setFixedWidth(72)
        self._min_spin.setStyleSheet(
            "QSpinBox { background: #1c1c1c; color: #ddd; border: 1px solid #333;"
            " border-radius: 4px; padding: 4px 8px; font-size: 13px; }"
        )
        self._min_spin.valueChanged.connect(self._refresh_save_btn)
        self._min_spin.valueChanged.connect(self._update_count_label)
        min_row.addWidget(self._min_spin)
        form.addLayout(min_row)

        # Image count label
        self._count_lbl = QLabel("0 / 5 images captured")
        self._count_lbl.setStyleSheet("color: #aaa; font-size: 13px;")
        form.addWidget(self._count_lbl)

        # Capture button
        cap_btn = QPushButton("+ Capture Support Image")
        cap_btn.setFixedHeight(48)
        cap_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 14px; font-weight: 600; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        cap_btn.clicked.connect(self._on_capture)
        form.addWidget(cap_btn)

        # Thumbnail strip
        self._thumb_row = QHBoxLayout()
        self._thumb_row.setSpacing(6)
        self._thumb_row.setAlignment(Qt.AlignLeft)
        form.addLayout(self._thumb_row)
        form.addStretch()

        scroll.setWidget(form_w)
        outer.addWidget(scroll, stretch=1)

        # ── Save button ───────────────────────────────────────────────
        self._save_btn = QPushButton("Save Species")
        self._save_btn.setFixedHeight(64)
        self._save_btn.setEnabled(False)
        self._save_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            " font-size: 17px; font-weight: 700; border: none; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
            "QPushButton:pressed  { background: #1b5e20; }"
        )
        self._save_btn.clicked.connect(self._on_save)
        outer.addWidget(self._save_btn)

    # ------------------------------------------------------------------
    # Drawer
    # ------------------------------------------------------------------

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
        if key == "register":
            pass                          # already here
        elif key == "species":
            self.go_species.emit()        # reuse existing signal
        else:
            self.nav_requested.emit(key)  # "identify" → MainWindow

    def _on_drawer_mode(self, mode: str):
        self._close_drawer()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        """Called by MainWindow when mode changes on another screen."""
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)

    # ------------------------------------------------------------------
    # Reset / lifecycle
    # ------------------------------------------------------------------

    def reset(self):
        for w in (self._sci, self._com, self._ori):
            w.clear()
        for w in (self._desc, self._uses, self._prop):
            w.clear()
        self._min_spin.setValue(5)
        self._captured.clear()
        while self._thumb_row.count():
            item = self._thumb_row.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self._update_count_label()
        self._refresh_save_btn()

    # ------------------------------------------------------------------
    # Capture support image
    # ------------------------------------------------------------------

    def _on_capture(self):
        if self._controller.is_busy:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath  = CAPTURE_DIR / f"support_{timestamp}.jpg"

        self._controller.is_busy = True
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
        self._cap_worker.finished.connect(self._on_image_captured)
        self._cap_worker.finished.connect(self._cap_thread.quit)
        self._cap_worker.error.connect(self._on_cap_error)
        self._cap_worker.error.connect(self._cap_thread.quit)
        self._cap_thread.finished.connect(self._cap_thread.deleteLater)
        self._cap_thread.start()

    def _on_image_captured(self, filepath: str):
        self._controller.is_busy = False
        self._captured.append(filepath)
        self._add_thumbnail(filepath)
        self._update_count_label()
        self._refresh_save_btn()

    def _on_cap_error(self, msg: str):
        self._controller.is_busy = False
        QMessageBox.warning(self, "Capture Error", msg)

    def _add_thumbnail(self, filepath: str):
        pixmap = QPixmap(filepath)
        if pixmap.isNull():
            return
        pixmap = pixmap.scaled(80, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        lbl = QLabel()
        lbl.setPixmap(pixmap)
        lbl.setFixedSize(80, 60)
        lbl.setStyleSheet("border: 1px solid #333; border-radius: 3px;")
        self._thumb_row.addWidget(lbl)

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def _on_save(self):
        fields = (
            self._sci.text().strip(),
            self._com.text().strip(),
            self._ori.text().strip(),
            self._desc.toPlainText().strip(),
            self._uses.toPlainText().strip(),
            self._prop.toPlainText().strip(),
        )
        self._save_btn.setEnabled(False)
        self._save_btn.setText("Saving…")

        self._save_worker = _SaveWorker(
            self._db, self._model, fields, list(self._captured)
        )
        self._save_thread = QThread()
        self._save_worker.moveToThread(self._save_thread)
        self._save_thread.started.connect(self._save_worker.run)
        self._save_worker.finished.connect(self._on_saved)
        self._save_worker.finished.connect(self._save_thread.quit)
        self._save_worker.error.connect(self._on_save_error)
        self._save_worker.error.connect(self._save_thread.quit)
        self._save_thread.finished.connect(self._save_thread.deleteLater)
        self._save_thread.start()

    def _on_saved(self, _species_id: int):
        self._save_btn.setText("Save Species")
        QMessageBox.information(self, "Saved", "Species registered successfully.")
        self.reset()
        self.go_species.emit()

    def _on_save_error(self, msg: str):
        self._save_btn.setText("Save Species")
        self._save_btn.setEnabled(True)
        QMessageBox.critical(self, "Save Error", msg)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _update_count_label(self):
        required = self._min_spin.value()
        captured = len(self._captured)
        self._count_lbl.setText(f"{captured} / {required} images captured")
        color = "#81c784" if captured >= required else "#aaa"
        self._count_lbl.setStyleSheet(f"color: {color}; font-size: 13px;")

    def _refresh_save_btn(self):
        has_name   = bool(self._sci.text().strip())
        has_images = len(self._captured) >= self._min_spin.value()
        self._save_btn.setEnabled(has_name and has_images)
