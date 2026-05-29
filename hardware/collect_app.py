#!/usr/bin/env python3
"""
BamboID Data Collection App — minimal capture-only flow.

Each launch creates a fresh session folder under:
  data/collection/{timestamp}/img_*.jpg
"""

import sys
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from camera_app import CameraController
from collection.screens.capture import CaptureScreen

_DATA_DIR = Path(__file__).resolve().parent / "data" / "collection"


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BamboID Collect")
        self.setStyleSheet("background: #0e0e0e; color: #e8e8e8;")

        self._controller = CameraController()
        self._controller.error_occurred.connect(self._on_camera_error)
        self._controller.ready.connect(self._on_camera_ready)

        self._setup_ui()
        self._start_new_session()
        QTimer.singleShot(0, self._controller.init_camera)

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        self._capture_screen = CaptureScreen(self._controller)
        self._capture_screen.new_session_requested.connect(self._start_new_session)
        root.addWidget(self._capture_screen)

    def _start_new_session(self):
        session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = _DATA_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        self._capture_screen.start_session(session_id, session_dir)

    def _on_camera_ready(self):
        picam2 = self._controller.get_picamera2()
        self._capture_screen.insert_viewfinder(picam2)
        self._controller.start()

    def _on_camera_error(self, msg: str):
        QMessageBox.critical(self, "Camera Error", msg)

    def closeEvent(self, event):
        self._capture_screen.shutdown()
        self._controller.close()
        event.accept()
        QApplication.instance().quit()


def main():
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setApplicationName("BamboID Collect")
    app.setStyle("Fusion")

    window = MainWindow()
    window.showFullScreen()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
