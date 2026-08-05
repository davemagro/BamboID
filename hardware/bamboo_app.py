#!/home/rpi/thesis/bamboo/.venv/bin/python3
"""
BamboID — Bamboo Species Identification App
PyQt5 + picamera2 + Prototypical Network (stub, swap in real model later)
Target: Raspberry Pi CM5, Camera Module v3, portrait touchscreen

Layout:
  ┌─────────────────────────────┐
  │ [☰]  Title         [✕]      │  top bar (per-screen, with burger)
  ├─────────────────────────────┤
  │                             │
  │      Screen content         │  QStackedWidget
  │                             │
  └─────────────────────────────┘

The burger opens a side Drawer that contains a Mode dropdown
(BamboID ↔ Data Collection) plus mode-specific nav items.

Screens:
  0 — HomeScreen      (camera preview + Identify button)
  1 — ResultScreen    (identification result + species profile)
  2 — SpeciesListScreen (browse / search registered species)
  3 — RegisterScreen  (register a novel species)
  4 — CaptureScreen   (data-collection session — landscape JPG batches)

Run on desktop (no camera):
  python bamboo_app.py --no-gl    # skips GL preview, uses software fallback
"""

import sys
from datetime import datetime
from pathlib import Path

import torch  # must load before Qt on Windows to avoid WinError 1114 DLL conflict

from PyQt5.QtCore import QObject, QThread, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from camera_app import CameraController
from bamboo.database import BambooDatabase
from bamboo.model import ProtoNetModel
from bamboo.screens.home import HomeScreen
from bamboo.screens.result import ResultScreen
from bamboo.screens.species_list import SpeciesListScreen
from bamboo.screens.register import RegisterScreen
from bamboo.screens.sync import SyncScreen
from bamboo.widgets.drawer import MODE_BAMBOID, MODE_COLLECT
from bamboo.mock_server import MockServer
from collection.screens.capture import CaptureScreen

DB_PATH      = Path.home() / ".local" / "share" / "bamboid" / "species.db"
COLLECT_DIR  = Path.home() / "Pictures" / "bamboid_collect"

# Open-set reject gate: target false-reject budget for the "Cannot identify"
# threshold. Lower => fewer real plants wrongly rejected, but more unregistered
# species slip through; higher => stronger rejection. Tune here. (See
# bamboo/model.py and bamboo-fsl/scripts/eval_ood_threshold.py.)
DINO_OOD_BUDGET = 0.05

# Stack indices
IDX_HOME     = 0
IDX_RESULT   = 1
IDX_SPECIES  = 2
IDX_REGISTER = 3
IDX_COLLECT  = 4
IDX_SYNC     = 5


class _ModelWarmupWorker(QObject):
    """Run model.warmup() off the main thread so cold-start JIT + LP training
    don't freeze the UI on the first 'Identify Species' tap."""

    finished = pyqtSignal()

    def __init__(self, model, prototypes):
        super().__init__()
        self._model      = model
        self._prototypes = prototypes

    @pyqtSlot()
    def run(self):
        try:
            self._model.warmup(self._prototypes)
        except Exception:
            pass
        self.finished.emit()


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BamboID")
        self.setStyleSheet("background: #0e0e0e; color: #e8e8e8;")

        self._db         = BambooDatabase(DB_PATH)
        self._model      = ProtoNetModel(ood_budget=DINO_OOD_BUDGET)
        self._controller = CameraController()
        self._mock_server = MockServer(self._db, self._model)
        self._controller.error_occurred.connect(self._on_camera_error)
        self._controller.ready.connect(self._on_camera_ready)
        self._setup_ui()
        self._mock_server.start()
        QTimer.singleShot(0, self._controller.init_camera)
        QTimer.singleShot(0, self._start_model_warmup)

    # ------------------------------------------------------------------
    # UI setup
    # ------------------------------------------------------------------

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Screens ───────────────────────────────────────────────────
        self._stack    = QStackedWidget()
        self._home     = HomeScreen(self._controller, self._model, self._db)
        self._result   = ResultScreen(self._db)
        self._species  = SpeciesListScreen(self._db)
        self._register = RegisterScreen(self._controller, self._model, self._db)
        self._collect  = CaptureScreen(self._controller)

        self._sync     = SyncScreen(self._db)

        self._stack.addWidget(self._home)      # 0
        self._stack.addWidget(self._result)    # 1
        self._stack.addWidget(self._species)   # 2
        self._stack.addWidget(self._register)  # 3
        self._stack.addWidget(self._collect)   # 4
        self._stack.addWidget(self._sync)      # 5

        root.addWidget(self._stack, stretch=1)

        # ── Signal wiring ─────────────────────────────────────────────
        self._home.identify_done.connect(self._show_result)
        self._home.close_app.connect(self.close)
        self._home.nav_requested.connect(self._on_nav)
        self._home.mode_changed.connect(self._on_mode_changed)

        self._result.go_back.connect(self._go_home)
        self._result.go_register.connect(self._go_register)

        self._species.go_register.connect(self._go_register)
        self._species.go_detail.connect(self._show_species_detail)
        self._species.nav_requested.connect(self._on_nav)
        self._species.mode_changed.connect(self._on_mode_changed)

        self._register.go_back.connect(self._go_home)
        self._register.go_species.connect(lambda: self._go_screen(IDX_SPECIES))
        self._register.nav_requested.connect(self._on_nav)
        self._register.mode_changed.connect(self._on_mode_changed)

        self._collect.mode_changed.connect(self._on_mode_changed)
        self._collect.new_session_requested.connect(self._start_collect_session)
        self._collect.close_app.connect(self.close)

        self._sync.go_back.connect(self._go_home)
        self._sync.nav_requested.connect(self._on_nav)
        self._sync.mode_changed.connect(self._on_mode_changed)

        self._collect_session_started = False

    # ------------------------------------------------------------------
    # Model warmup
    # ------------------------------------------------------------------

    def _start_model_warmup(self):
        """Launch a background warmup so first capture is as fast as subsequent ones."""
        prototypes = self._db.get_all_prototypes()
        worker = _ModelWarmupWorker(self._model, prototypes)
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)
        thread.finished.connect(thread.deleteLater)
        self._warmup_thread = thread   # keep reference
        self._warmup_worker = worker
        thread.start()

    # ------------------------------------------------------------------
    # Camera lifecycle
    # ------------------------------------------------------------------

    def _on_camera_ready(self):
        picam2 = self._controller.get_picamera2()
        self._home.insert_viewfinder(picam2)
        self._collect.insert_viewfinder(picam2)
        self._controller.start()
        self._home.activate()
        self._home.on_camera_ready()

    def _on_camera_error(self, msg: str):
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.critical(self, "Camera Error", msg)

    # ------------------------------------------------------------------
    # Navigation helpers
    # ------------------------------------------------------------------

    def _on_nav(self, key: str):
        idx = {"identify": IDX_HOME, "species": IDX_SPECIES,
               "register": IDX_REGISTER, "sync": IDX_SYNC}.get(key, IDX_HOME)
        self._go_screen(idx)

    def _go_home(self):
        self._go_screen(IDX_HOME)

    def _go_register(self):
        self._register.reset()
        self._go_screen(IDX_REGISTER)

    # ----- mode switching ----------------------------------------------

    def _on_mode_changed(self, mode: str):
        if mode == MODE_COLLECT:
            if not self._collect_session_started:
                self._start_collect_session()
            self._go_screen(IDX_COLLECT)
        else:
            self._go_screen(IDX_HOME)
        # Keep all drawer dropdowns in sync
        self._home.sync_mode(mode)
        self._species.sync_mode(mode)
        self._register.sync_mode(mode)
        self._collect.sync_mode(mode)
        self._sync.sync_mode(mode)

    def _start_collect_session(self):
        session_id  = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = COLLECT_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        self._collect.start_session(session_id, session_dir)
        self._collect_session_started = True

    def _go_screen(self, idx: int, nav_key: str = "identify"):
        current = self._stack.currentIndex()

        # Deactivate outgoing screen
        if current == 0:
            self._home.deactivate()

        # Activate incoming screen
        if idx == 0:
            self._home.activate()
        elif idx == 2:
            self._species.activate()

        self._stack.setCurrentIndex(idx)

    def _show_result(self, image_paths: list, results: list):
        self._result.load_result(image_paths, results)
        # ResultScreen doesn't map to a nav tab; keep current nav highlight
        if self._stack.currentIndex() == 0:
            self._home.deactivate()
        self._stack.setCurrentIndex(1)

    def _show_species_detail(self, species_id: int):
        """Show the profile for a species tapped in the list (no confidence UI)."""
        self._result.show_profile(species_id)
        self._stack.setCurrentIndex(1)

    # ------------------------------------------------------------------
    # Close
    # ------------------------------------------------------------------

    def closeEvent(self, event):
        # Order matters: stop polling timers + worker threads BEFORE closing
        # picamera2, otherwise a frame-grab tick can land mid-shutdown and
        # block the event loop forever.
        self._home.shutdown()
        self._collect.shutdown()
        self._controller.close()
        self._mock_server.stop()
        self._db.close()
        event.accept()
        QApplication.instance().quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setApplicationName("BamboID")
    app.setStyle("Fusion")

    window = MainWindow()
    window.showFullScreen()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
