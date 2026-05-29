#!/home/rpi/thesis/camera/.venv/bin/python3
"""
RPi CM5 Camera App — PyQt5 + picamera2 (Camera Module 3 / imx708)
VERTICAL / PORTRAIT display layout  +  live rotation control

Setup (run on Raspberry Pi):
  sudo apt install -y python3-picamera2 python3-pyqt5 python3-pyqt5.qtopengl
  # /boot/firmware/config.txt: dtoverlay=imx708, camera_auto_detect=0

Rotation:
  A ⟳ button in the controls row cycles 0° → 90° → 180° → 270° → 0°.
  Rotation is applied via libcamera Transform, so BOTH the live preview
  and every captured JPEG are rotated — no post-processing required.
  The camera is briefly stopped and restarted when rotation changes.

Freeze fixes applied:
  1. Camera init deferred to QTimer.singleShot(0).
  2. QGlPicamera2 constructed AFTER configure().
  3. pre_callback assigned AFTER configure().
  4. GL preview falls back to software preview gracefully.
  5. start() and meta-timer both deferred.
  6. If Wayland still causes GL issues, set:
       export QT_QPA_PLATFORM=xcb
     before launching, or pass  --no-gl  to use the software preview.

Layout (portrait / vertical screen):
  ┌──────────────────────────────────────┐
  │            Viewfinder                │  ← expands to fill space
  ├──────────────────────────────────────┤
  │  [Res▾] [AF▾]  [EV──────]  [⟳ 0°]  │  ← compact controls row
  ├──────────────────────────────────────┤
  │      [📷 Capture Photo]   [✕ Close] │  ← action buttons
  ├──────────────────────────────────────┤
  │  [thumb][thumb][thumb]...            │  ← thumbnail strip
  └──────────────────────────────────────┘
  Status bar
"""

import sys
import threading
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QObject, QThread, pyqtSignal, pyqtSlot, QTimer
from PyQt5.QtGui import QImage, QPixmap, QTransform
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QComboBox, QSlider, QLabel, QPushButton,
    QScrollArea, QMessageBox, QSizePolicy, QFrame,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAVE_DIR = Path.home() / "Pictures" / "camera_app"
SAVE_DIR.mkdir(parents=True, exist_ok=True)

PREVIEW_SIZE = (1920, 1080)          # landscape (sensor-native; we rotate at display time)
SENSOR_FULL  = (4608, 2592)          # imx708 full-FOV mode (sensor-native, landscape)
DISPLAY_ROTATION = 270               # PIL/QTransform CCW degrees applied to captures + preview

# Output resolutions are portrait-native: the camera is physically mounted
# vertically (rotated 90° CCW from its original horizontal mount), so the
# sensor's long axis is now the world-vertical axis. Requesting portrait
# dimensions matches this physical orientation directly.
RESOLUTIONS = {
    "11.9 MP  (2592×4608)": (2592, 4608),
    "4 MP     (1440×2560)": (1440, 2560),
    "2 MP     (1080×1920)": (1080, 1920),
    "0.9 MP   (720×1280)":  (720, 1280),
}
DEFAULT_RESOLUTION = "2 MP     (1080×1920)"

AF_MODES = ["Auto", "Continuous", "Manual"]

# Rotation cycle: degrees → libcamera Transform name
ROTATION_CYCLE  = [0, 90, 180, 270]
ROTATION_LABELS = {0: "0°", 90: "90°", 180: "180°", 270: "270°"}

THUMBNAIL_W, THUMBNAIL_H = 100, 68
MAX_THUMBNAILS = 10

NO_GL = "--no-gl" in sys.argv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_transform(degrees: int):
    """Return the libcamera Transform for a given rotation in degrees."""
    try:
        from libcamera import Transform
        mapping = {
            0:   Transform(),
            90:  Transform(rotation=90),
            180: Transform(rotation=180),
            270: Transform(rotation=270),
        }
        return mapping.get(degrees, Transform())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# RotateWorker  — stops camera, reconfigures with new Transform, restarts
# ---------------------------------------------------------------------------

class RotateWorker(QObject):
    finished = pyqtSignal()
    error    = pyqtSignal(str)

    def __init__(self, picam2, degrees: int):
        super().__init__()
        self._picam2  = picam2
        self._degrees = degrees

    @pyqtSlot()
    def run(self):
        try:
            self._picam2.stop()
            cfg = self._picam2.create_preview_configuration(
                main={"size": PREVIEW_SIZE, "format": "XRGB8888"},
                lores={"size": (960, 540), "format": "YUV420"},
                sensor={"output_size": SENSOR_FULL},
                display="main",
                encode="lores",
            )
            self._picam2.configure(cfg)
            self._picam2.start()
            self.finished.emit()
        except Exception as exc:
            try:
                self._picam2.start()
            except Exception:
                pass
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# CameraController
# ---------------------------------------------------------------------------

class CameraController(QObject):
    ready          = pyqtSignal()
    error_occurred = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._picam2             = None
        self._lock               = threading.Lock()
        self.is_busy             = False
        self._current_resolution = RESOLUTIONS[DEFAULT_RESOLUTION]
        self._last_metadata      = {}
        self._meta_lock          = threading.Lock()
        self._rotation           = 270      # degrees: 0 / 90 / 180 / 270
                                            # camera is physically mounted with
                                            # ribbon on the right; 270° rotates
                                            # the sensor output to upright portrait

    def init_camera(self):
        try:
            from picamera2 import Picamera2
            cameras = Picamera2.global_camera_info()
            cam_info = next(
                (c for c in cameras if "imx708" in c.get("Model", "").lower()),
                cameras[0] if cameras else None,
            )
            if cam_info is None:
                raise RuntimeError("No cameras detected by libcamera.")

            self._picam2 = Picamera2(camera_num=cam_info["Num"])
            self._apply_preview_config()
            self._picam2.pre_callback = self._frame_callback
            self.ready.emit()
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def _apply_preview_config(self):
        # Capture landscape-native (no libcamera Transform). Rotation to
        # portrait is applied at display time and via PIL post-capture.
        cfg = self._picam2.create_preview_configuration(
            main={"size": PREVIEW_SIZE, "format": "XRGB8888"},
            lores={"size": (960, 540), "format": "YUV420"},
            sensor={"output_size": SENSOR_FULL},
            display="main",
            encode="lores",
        )
        self._picam2.configure(cfg)

    def get_picamera2(self):
        return self._picam2

    def start(self):
        if self._picam2:
            self._picam2.start()

    def stop(self):
        if self._picam2:
            try:
                self._picam2.stop()
            except Exception:
                pass

    def close(self):
        """Fully release the camera. Call once on app shutdown."""
        self.stop()
        if self._picam2:
            try:
                self._picam2.close()
            except Exception:
                pass
            self._picam2 = None

    # Rotation -----------------------------------------------------------
    def get_rotation(self) -> int:
        return self._rotation

    def set_rotation(self, degrees: int):
        self._rotation = degrees

    def next_rotation(self) -> int:
        idx = ROTATION_CYCLE.index(self._rotation)
        self._rotation = ROTATION_CYCLE[(idx + 1) % len(ROTATION_CYCLE)]
        return self._rotation

    # AF / EV ------------------------------------------------------------
    def apply_af_mode(self, mode: str):
        if not self._picam2:
            return
        try:
            from libcamera import controls
            mapping = {
                "Auto":       controls.AfModeEnum.Auto,
                "Continuous": controls.AfModeEnum.Continuous,
                "Manual":     controls.AfModeEnum.Manual,
            }
            self._picam2.set_controls({"AfMode": mapping[mode]})
        except Exception as exc:
            self.error_occurred.emit(f"AF mode error: {exc}")

    def apply_ev(self, slider_value: int):
        if not self._picam2:
            return
        try:
            self._picam2.set_controls({"ExposureValue": slider_value / 2.0})
        except Exception as exc:
            self.error_occurred.emit(f"EV error: {exc}")

    def set_resolution(self, label: str):
        self._current_resolution = RESOLUTIONS.get(label, RESOLUTIONS[DEFAULT_RESOLUTION])

    def get_resolution(self):
        return self._current_resolution

    def _frame_callback(self, request):
        with self._meta_lock:
            self._last_metadata = request.get_metadata()

    def get_metadata(self):
        with self._meta_lock:
            return dict(self._last_metadata)


# ---------------------------------------------------------------------------
# PhotoCaptureWorker
# ---------------------------------------------------------------------------

class PhotoCaptureWorker(QObject):
    finished = pyqtSignal(str)
    error    = pyqtSignal(str)

    def __init__(self, picam2, filepath: Path, resolution: tuple, rotation: int):
        super().__init__()
        self._picam2     = picam2
        self._filepath   = filepath
        self._resolution = resolution
        self._rotation   = rotation

    @pyqtSlot()
    def run(self):
        try:
            self._picam2.stop()

            # Capture at sensor-native landscape (swap user-facing portrait dims).
            # libcamera silently aligns the main buffer to the sensor's
            # landscape aspect, so requesting a portrait buffer + Transform
            # produces landscape-with-rotated-contents. Bypass by capturing
            # landscape directly and rotating in software.
            capture_size = (self._resolution[1], self._resolution[0])

            still_cfg = self._picam2.create_still_configuration(
                main={"size": capture_size, "format": "BGR888"},
                lores={"size": (960, 540), "format": "YUV420"},
                sensor={"output_size": SENSOR_FULL},
                display="lores",
            )
            self._picam2.configure(still_cfg)
            self._picam2.start()

            try:
                self._picam2.autofocus_cycle(wait=True, timeout=3.0)
            except Exception:
                pass

            self._picam2.capture_file(str(self._filepath))

            # Restore preview (landscape; rotation handled by display widget).
            self._picam2.stop()
            preview_cfg = self._picam2.create_preview_configuration(
                main={"size": PREVIEW_SIZE, "format": "XRGB8888"},
                lores={"size": (960, 540), "format": "YUV420"},
                sensor={"output_size": SENSOR_FULL},
                display="main",
                encode="lores",
            )
            self._picam2.configure(preview_cfg)
            self._picam2.start()

            # Software rotation on the saved JPEG (matches the working snippet:
            # PIL.Image.rotate(270, expand=True) — positive = CCW).
            if self._rotation:
                from PIL import Image
                img = Image.open(str(self._filepath))
                img = img.rotate(self._rotation, expand=True)
                img.save(str(self._filepath), quality=95)

            self.finished.emit(str(self._filepath))

        except Exception as exc:
            try:
                self._picam2.stop()
                fallback = self._picam2.create_preview_configuration(
                    main={"size": PREVIEW_SIZE, "format": "XRGB8888"},
                )
                self._picam2.configure(fallback)
                self._picam2.start()
            except Exception:
                pass
            self.error.emit(str(exc))


# ---------------------------------------------------------------------------
# ThumbnailStrip
# ---------------------------------------------------------------------------

class ThumbnailStrip(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(THUMBNAIL_H + 16)
        self._count = 0

        outer = QHBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self._scroll = QScrollArea()
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet("background: #141414; border: none;")

        self._inner = QWidget()
        self._inner.setStyleSheet("background: #141414;")
        self._hbox = QHBoxLayout(self._inner)
        self._hbox.setAlignment(Qt.AlignLeft)
        self._hbox.setSpacing(4)
        self._hbox.setContentsMargins(2, 2, 2, 2)

        self._scroll.setWidget(self._inner)
        outer.addWidget(self._scroll)

    def add_thumbnail(self, filepath: str):
        pixmap = QPixmap(filepath)
        if pixmap.isNull():
            return
        pixmap = pixmap.scaled(
            THUMBNAIL_W, THUMBNAIL_H,
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        label = QLabel()
        label.setPixmap(pixmap)
        label.setFixedSize(THUMBNAIL_W, THUMBNAIL_H)
        label.setToolTip(Path(filepath).name)
        label.setStyleSheet("border: 1px solid #3a3a3a; border-radius: 3px;")
        self._hbox.insertWidget(0, label)
        self._count += 1

        if self._count > MAX_THUMBNAILS:
            item = self._hbox.takeAt(self._hbox.count() - 1)
            if item and item.widget():
                item.widget().deleteLater()
            self._count -= 1

        QTimer.singleShot(50, lambda: self._scroll.horizontalScrollBar().setValue(0))


# ---------------------------------------------------------------------------
# RotatedPreview  — pulls main-stream frames and rotates them for display
# ---------------------------------------------------------------------------

class RotatedPreview(QLabel):
    """Software viewfinder that rotates each frame for portrait display.

    Pulls XRGB8888 frames from picam2.capture_array("main") at ~30 fps,
    rotates them via QTransform, and paints them as the label's pixmap.
    This is the display-time counterpart to PhotoCaptureWorker's PIL
    rotation — both keep libcamera's main buffer in sensor-native
    landscape and apply rotation outside the camera pipeline.
    """

    def __init__(self, picam2, rotation_provider, parent=None):
        super().__init__(parent)
        self._picam2 = picam2
        self._get_rotation = rotation_provider
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background: black;")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(1, 1)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        # Started/stopped automatically via show/hide events so the inactive
        # screen in a QStackedWidget doesn't keep polling the camera.

    def showEvent(self, event):
        super().showEvent(event)
        if not self._timer.isActive():
            self._timer.start(33)  # ~30 fps

    def hideEvent(self, event):
        super().hideEvent(event)
        self._timer.stop()

    def _tick(self):
        try:
            arr = self._picam2.capture_array("main")
        except Exception:
            return
        if arr is None or arr.size == 0:
            return

        h, w = arr.shape[:2]
        if arr.ndim == 3 and arr.shape[2] == 4:
            qimg = QImage(arr.data, w, h, w * 4, QImage.Format_RGB32)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            qimg = QImage(arr.data, w, h, w * 3, QImage.Format_RGB888)
        else:
            return

        rot = self._get_rotation() or 0
        if rot:
            # PIL rotate(θ) is CCW; QTransform.rotate(θ) is CW. Negate to match.
            qimg = qimg.transformed(QTransform().rotate(-rot), Qt.FastTransformation)

        pm = QPixmap.fromImage(qimg).scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.setPixmap(pm)

    def stop(self):
        self._timer.stop()


# ---------------------------------------------------------------------------
# MainWindow
# ---------------------------------------------------------------------------

class MainWindow(QMainWindow):

    _BTN_BASE = (
        "border-radius: 5px; font-size: 14px; font-weight: 600; "
        "padding: 0 12px;"
    )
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

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Camera")
        self.setStyleSheet("background-color: #0e0e0e; color: #e8e8e8;")

        self._controller = CameraController()
        self._controller.error_occurred.connect(self._on_camera_error)
        self._controller.ready.connect(self._on_camera_ready)

        self._worker_thread = None
        self._worker        = None
        self._rotate_worker = None
        self._rotate_thread = None

        self._setup_ui()
        QTimer.singleShot(0, self._controller.init_camera)

    # ------------------------------------------------------------------
    def _on_camera_ready(self):
        self._insert_viewfinder()
        self._controller.start()
        self._meta_timer.start()
        self.statusBar().showMessage("Ready")

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # 1. Viewfinder
        self._viewfinder_container = QWidget()
        self._viewfinder_container.setStyleSheet("background: black;")
        self._vf_layout = QVBoxLayout(self._viewfinder_container)
        self._vf_layout.setContentsMargins(0, 0, 0, 0)
        self._vf_placeholder = QLabel("Initialising camera…")
        self._vf_placeholder.setAlignment(Qt.AlignCenter)
        self._vf_placeholder.setStyleSheet("color: #555; font-size: 16px;")
        self._vf_layout.addWidget(self._vf_placeholder)
        root.addWidget(self._viewfinder_container, stretch=1)

        root.addWidget(self._make_sep())
        root.addWidget(self._build_controls_row())
        root.addWidget(self._make_sep())
        root.addWidget(self._build_action_row())
        root.addWidget(self._make_sep())

        self._thumbnails = ThumbnailStrip()
        root.addWidget(self._thumbnails)

        self.statusBar().setStyleSheet(
            "background: #0e0e0e; color: #666; font-size: 11px;"
        )
        self.statusBar().showMessage("Initialising camera…")

        self._meta_timer = QTimer()
        self._meta_timer.setInterval(500)
        self._meta_timer.timeout.connect(self._update_status)

    @staticmethod
    def _make_sep() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        return sep

    def _build_controls_row(self) -> QWidget:
        """Resolution | AF | EV slider | Rotate button"""
        bar = QWidget()
        bar.setFixedHeight(52)
        bar.setStyleSheet("background: #161616;")

        hbox = QHBoxLayout(bar)
        hbox.setContentsMargins(10, 6, 10, 6)
        hbox.setSpacing(8)

        def small_lbl(text):
            l = QLabel(text)
            l.setStyleSheet("color: #888; font-size: 11px;")
            return l

        # Resolution
        self._res_combo = QComboBox()
        self._res_combo.setStyleSheet(self._COMBO_SS)
        self._res_combo.setFixedWidth(138)
        for label in RESOLUTIONS:
            self._res_combo.addItem(label)
        self._res_combo.setCurrentText(DEFAULT_RESOLUTION)
        self._res_combo.currentTextChanged.connect(self._controller.set_resolution)

        # AF
        self._af_combo = QComboBox()
        self._af_combo.setStyleSheet(self._COMBO_SS)
        self._af_combo.setFixedWidth(98)
        self._af_combo.addItems(AF_MODES)
        self._af_combo.currentTextChanged.connect(self._controller.apply_af_mode)

        # EV
        self._ev_slider = QSlider(Qt.Horizontal)
        self._ev_slider.setRange(-16, 16)
        self._ev_slider.setValue(0)
        self._ev_slider.setTickInterval(4)
        self._ev_slider.setTickPosition(QSlider.TicksBelow)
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
        self._ev_value_lbl = QLabel(" 0.0")
        self._ev_value_lbl.setFixedWidth(34)
        self._ev_value_lbl.setStyleSheet("color: #aaa; font-size: 12px;")
        self._ev_slider.valueChanged.connect(self._on_ev_changed)

        # Rotate button — cycles 0° → 90° → 180° → 270° → 0°
        self._rotate_btn = QPushButton(f"⟳  {ROTATION_LABELS[self._controller.get_rotation()]}")
        self._rotate_btn.setFixedHeight(36)
        self._rotate_btn.setFixedWidth(72)
        self._rotate_btn.setToolTip(
            "Rotate the capture view\n0° → 90° → 180° → 270° → 0°"
        )
        self._rotate_btn.setStyleSheet(
            "QPushButton {"
            "  background: #1e2d1e; color: #81c784;"
            "  border: 1px solid #2e4d2e; border-radius: 5px;"
            "  font-size: 13px; font-weight: 600;"
            "}"
            "QPushButton:disabled { background: #1a1a1a; color: #555; border-color: #333; }"
            "QPushButton:pressed  { background: #0d1f0d; }"
        )
        self._rotate_btn.clicked.connect(self._on_rotate_clicked)

        hbox.addWidget(small_lbl("Res"))
        hbox.addWidget(self._res_combo)
        hbox.addWidget(small_lbl("AF"))
        hbox.addWidget(self._af_combo)
        hbox.addStretch(1)
        hbox.addWidget(small_lbl("EV"))
        hbox.addWidget(self._ev_slider, stretch=1)
        hbox.addWidget(self._ev_value_lbl)
        hbox.addWidget(self._rotate_btn)

        return bar

    def _build_action_row(self) -> QWidget:
        bar = QWidget()
        bar.setFixedHeight(64)
        bar.setStyleSheet("background: #111111;")

        hbox = QHBoxLayout(bar)
        hbox.setContentsMargins(12, 8, 12, 8)
        hbox.setSpacing(10)

        self._capture_btn = QPushButton("  📷  Capture Photo")
        self._capture_btn.setFixedHeight(48)
        self._capture_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._capture_btn.setStyleSheet(
            "QPushButton {"
            f"  background: #1565C0; color: white; {self._BTN_BASE}"
            "}"
            "QPushButton:disabled { background: #2a2a2a; color: #555; }"
            "QPushButton:pressed  { background: #0D47A1; }"
        )
        self._capture_btn.clicked.connect(self._on_capture_clicked)

        close_btn = QPushButton("✕  Close")
        close_btn.setFixedHeight(48)
        close_btn.setFixedWidth(100)
        close_btn.setStyleSheet(
            "QPushButton {"
            f"  background: #3a1a1a; color: #e57373; {self._BTN_BASE}"
            "}"
            "QPushButton:pressed { background: #5a2020; }"
        )
        close_btn.clicked.connect(self._confirm_close)

        hbox.addWidget(self._capture_btn)
        hbox.addWidget(close_btn)

        return bar

    def _insert_viewfinder(self):
        self._vf_placeholder.deleteLater()

        picam2 = self._controller.get_picamera2()
        if picam2 is None:
            lbl = QLabel("Camera unavailable")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet("color: #555; font-size: 16px;")
            self._vf_layout.addWidget(lbl)
            return

        self._preview = RotatedPreview(picam2, self._controller.get_rotation)
        self._vf_layout.addWidget(self._preview)

    # ------------------------------------------------------------------
    # Rotation
    # ------------------------------------------------------------------

    def _on_rotate_clicked(self):
        if self._controller.is_busy:
            return

        new_deg = self._controller.next_rotation()
        self._rotate_btn.setText(f"⟳  {ROTATION_LABELS[new_deg]}")
        self._rotate_btn.setEnabled(False)
        self._capture_btn.setEnabled(False)
        self.statusBar().showMessage(f"Rotating to {new_deg}°…")

        picam2 = self._controller.get_picamera2()
        if picam2 is None:
            self._rotate_btn.setEnabled(True)
            self._capture_btn.setEnabled(True)
            return

        self._rotate_worker = RotateWorker(picam2, new_deg)
        self._rotate_thread = QThread()
        self._rotate_worker.moveToThread(self._rotate_thread)

        self._rotate_thread.started.connect(self._rotate_worker.run)
        self._rotate_worker.finished.connect(lambda: self._on_rotate_done(new_deg))
        self._rotate_worker.finished.connect(self._rotate_thread.quit)
        self._rotate_worker.error.connect(self._on_rotate_error)
        self._rotate_worker.error.connect(self._rotate_thread.quit)
        self._rotate_thread.finished.connect(self._rotate_thread.deleteLater)

        self._rotate_thread.start()

    def _on_rotate_done(self, degrees: int):
        self._rotate_btn.setEnabled(True)
        self._capture_btn.setEnabled(True)
        self.statusBar().showMessage(f"Rotated to {degrees}°  — Ready")

    def _on_rotate_error(self, message: str):
        self._rotate_btn.setEnabled(True)
        self._capture_btn.setEnabled(True)
        self.statusBar().showMessage(f"Rotation failed: {message}")

    # ------------------------------------------------------------------
    # Capture
    # ------------------------------------------------------------------

    def _on_capture_clicked(self):
        if self._controller.is_busy or self._controller.get_picamera2() is None:
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath  = SAVE_DIR / f"photo_{timestamp}.jpg"

        self._controller.is_busy = True
        self._capture_btn.setEnabled(False)
        self._rotate_btn.setEnabled(False)
        self.statusBar().showMessage("Capturing…")

        self._worker = PhotoCaptureWorker(
            self._controller.get_picamera2(),
            filepath,
            self._controller.get_resolution(),
            self._controller.get_rotation(),
        )
        self._worker_thread = QThread()
        self._worker.moveToThread(self._worker_thread)

        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_capture_complete)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.error.connect(self._on_capture_error)
        self._worker.error.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)

        self._worker_thread.start()

    def _on_capture_complete(self, filepath: str):
        self._controller.is_busy = False
        self._capture_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self.statusBar().showMessage(f"Saved: {Path(filepath).name}")
        self._thumbnails.add_thumbnail(filepath)

    def _on_capture_error(self, message: str):
        self._controller.is_busy = False
        self._capture_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self.statusBar().showMessage(f"Capture failed: {message}")

    # ------------------------------------------------------------------
    # EV / Status
    # ------------------------------------------------------------------

    def _on_ev_changed(self, value: int):
        self._ev_value_lbl.setText(f"{value / 2.0:+.1f}")
        self._controller.apply_ev(value)

    def _update_status(self):
        meta = self._controller.get_metadata()
        if not meta:
            return
        iso        = meta.get("ISO", "--")
        shutter_us = meta.get("ExposureTime", 0)
        shutter_str = f"1/{int(1e6 / shutter_us)}" if shutter_us > 0 else "--"
        lux        = meta.get("Lux", None)
        lux_str    = f"  Lux: {lux:.0f}" if lux is not None else ""
        rot        = self._controller.get_rotation()
        self.statusBar().showMessage(
            f"ISO: {iso}   Shutter: {shutter_str}s{lux_str}   "
            f"Rot: {rot}°   "
            f"{'Busy…' if self._controller.is_busy else 'Ready'}"
        )

    # ------------------------------------------------------------------
    # Close / error
    # ------------------------------------------------------------------

    def _confirm_close(self):
        if self._controller.is_busy:
            QMessageBox.warning(self, "Busy", "Please wait for the current operation to finish.")
            return
        reply = QMessageBox.question(
            self, "Close App", "Close the camera app?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.close()

    def _on_camera_error(self, message: str):
        self.statusBar().showMessage(f"Camera error: {message}")
        QMessageBox.critical(self, "Camera Error", message)

    def closeEvent(self, event):
        self._meta_timer.stop()
        preview = getattr(self, "_preview", None)
        if preview is not None:
            preview.stop()
        for attr in ("_worker_thread", "_rotate_thread"):
            t = getattr(self, attr, None)
            if t and t.isRunning():
                t.quit()
                t.wait(3000)
        self._controller.close()
        event.accept()
        QApplication.instance().quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)
    app.setApplicationName("RPi Camera")
    app.setStyle("Fusion")

    window = MainWindow()
    window.showFullScreen()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()