import csv
import json
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "collection"

THUMB_SIZE = 90
GRID_COLS = 4

_CSV_FIELDS = [
    "session_id", "species", "collector", "sample_part",
    "location", "notes", "timestamp", "image_filename", "image_path",
]


class ReviewScreen(QWidget):
    """Shows captured images + metadata; lets user save, export CSV, or continue."""

    add_more   = pyqtSignal(dict, list)   # resume capture with existing paths
    new_session = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session_data: dict = {}
        self._image_paths: list = []
        self._build_ui()

    def load_session(self, session_data: dict, image_paths: list):
        self._session_data = session_data
        self._image_paths = list(image_paths)
        self._refresh_content()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

        # Top bar
        top = QWidget()
        top.setFixedHeight(52)
        top.setStyleSheet("background: #141414;")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(16, 10, 16, 10)
        title = QLabel("Session Review")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 16px; font-weight: 700;")
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(36, 36)
        close_btn.setStyleSheet(
            "QPushButton { background: #3a1a1a; color: #e57373;"
            "  border: none; border-radius: 4px; font-size: 16px; font-weight: 700; }"
            "QPushButton:pressed { background: #5a2020; }"
        )
        close_btn.clicked.connect(QApplication.instance().quit)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(close_btn)
        outer.addWidget(top)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        outer.addWidget(sep)

        # Scrollable body
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setStyleSheet("background: #111;")
        try:
            from PyQt5.QtWidgets import QScroller
            QScroller.grabGesture(self._scroll.viewport(), QScroller.TouchGesture)
        except Exception:
            pass

        self._body = QWidget()
        self._body.setStyleSheet("background: #111;")
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(16, 16, 16, 24)
        self._body_layout.setSpacing(16)
        self._scroll.setWidget(self._body)
        outer.addWidget(self._scroll, stretch=1)

        # Bottom button bar
        btn_bar = QWidget()
        btn_bar.setStyleSheet("background: #111111;")
        btn_h = QHBoxLayout(btn_bar)
        btn_h.setContentsMargins(12, 8, 12, 8)
        btn_h.setSpacing(8)

        self._add_more_btn = QPushButton("+ Add More")
        self._add_more_btn.setFixedHeight(52)
        self._add_more_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            "  font-size: 14px; font-weight: 600; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        self._add_more_btn.clicked.connect(self._on_add_more)

        self._save_btn = QPushButton("Save Session")
        self._save_btn.setFixedHeight(52)
        self._save_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            "  font-size: 15px; font-weight: 700; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #1b5e20; }"
        )
        self._save_btn.clicked.connect(self._on_save)

        self._export_btn = QPushButton("Export CSV")
        self._export_btn.setFixedHeight(52)
        self._export_btn.setFixedWidth(110)
        self._export_btn.setStyleSheet(
            "QPushButton { background: #33691e; color: white;"
            "  font-size: 13px; font-weight: 600; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #1b5e20; }"
        )
        self._export_btn.clicked.connect(self._on_export_csv)

        new_btn = QPushButton("New Session")
        new_btn.setFixedHeight(52)
        new_btn.setFixedWidth(110)
        new_btn.setStyleSheet(
            "QPushButton { background: #3a1a1a; color: #e57373;"
            "  font-size: 13px; font-weight: 600; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #5a2020; }"
        )
        new_btn.clicked.connect(self.new_session)

        btn_h.addWidget(self._add_more_btn)
        btn_h.addWidget(self._save_btn, stretch=1)
        btn_h.addWidget(self._export_btn)
        btn_h.addWidget(new_btn)
        outer.addWidget(btn_bar)

    # ------------------------------------------------------------------
    # Content refresh
    # ------------------------------------------------------------------

    def _refresh_content(self):
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self._body_layout.addWidget(self._build_metadata_card())

        if self._image_paths:
            self._body_layout.addWidget(self._build_thumbnail_grid())

        self._body_layout.addStretch()

    def _build_metadata_card(self) -> QWidget:
        card = QWidget()
        card.setStyleSheet(
            "background: #1a1a1a; border-radius: 6px;"
        )
        v = QVBoxLayout(card)
        v.setContentsMargins(14, 14, 14, 14)
        v.setSpacing(10)

        sd = self._session_data
        n = len(self._image_paths)

        def row(label, value):
            h = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #666; font-size: 11px; font-weight: 700;")
            lbl.setFixedWidth(90)
            val = QLabel(str(value) if value else "—")
            val.setStyleSheet("color: #ccc; font-size: 13px;")
            val.setWordWrap(True)
            h.addWidget(lbl)
            h.addWidget(val, stretch=1)
            return h

        v.addLayout(row("SPECIES",    sd.get("species", "")))
        v.addLayout(row("COLLECTOR",  sd.get("collector", "")))
        v.addLayout(row("PART",       sd.get("sample_part", "")))
        v.addLayout(row("LOCATION",   sd.get("location", "")))
        v.addLayout(row("NOTES",      sd.get("notes", "")))

        count_lbl = QLabel(f"{n} image{'s' if n != 1 else ''} captured")
        count_lbl.setStyleSheet(
            f"color: {'#81c784' if n > 0 else '#aaa'}; font-size: 14px; font-weight: 700;"
        )
        v.addWidget(count_lbl)
        return card

    def _build_thumbnail_grid(self) -> QWidget:
        grid_w = QWidget()
        grid_w.setStyleSheet("background: transparent;")
        grid = QGridLayout(grid_w)
        grid.setSpacing(6)
        grid.setContentsMargins(0, 0, 0, 0)

        for i, path in enumerate(self._image_paths):
            r, c = divmod(i, GRID_COLS)
            lbl = QLabel()
            lbl.setFixedSize(THUMB_SIZE, THUMB_SIZE)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(
                "border: 1px solid #2a2a2a; border-radius: 3px; background: #0e0e0e;"
            )
            px = QPixmap(path)
            if not px.isNull():
                lbl.setPixmap(
                    px.scaled(THUMB_SIZE, THUMB_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            grid.addWidget(lbl, r, c)

        return grid_w

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_add_more(self):
        self.add_more.emit(self._session_data, list(self._image_paths))

    def _on_save(self):
        if not self._session_data:
            return

        sd = self._session_data
        species_slug = "".join(
            c if c.isalnum() else "_" for c in sd["species"]
        ).strip("_").lower()
        session_dir = _DATA_DIR / species_slug / sd["session_id"]
        session_dir.mkdir(parents=True, exist_ok=True)

        metadata = {
            **sd,
            "image_count": len(self._image_paths),
            "images": [Path(p).name for p in self._image_paths],
        }
        meta_path = session_dir / "metadata.json"
        try:
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)
            QMessageBox.information(
                self, "Saved",
                f"Session saved.\n"
                f"{len(self._image_paths)} image{'s' if len(self._image_paths) != 1 else ''}\n"
                f"{meta_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Save Error", str(exc))

    def _on_export_csv(self):
        if not self._session_data or not self._image_paths:
            QMessageBox.warning(self, "Nothing to Export", "No images in this session.")
            return

        _DATA_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = _DATA_DIR / f"export_{ts}.csv"

        sd = self._session_data
        rows = [
            {
                "session_id":     sd.get("session_id", ""),
                "species":        sd.get("species", ""),
                "collector":      sd.get("collector", ""),
                "sample_part":    sd.get("sample_part", ""),
                "location":       sd.get("location", ""),
                "notes":          sd.get("notes", ""),
                "timestamp":      sd.get("timestamp", ""),
                "image_filename": Path(p).name,
                "image_path":     str(p),
            }
            for p in self._image_paths
        ]

        try:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            QMessageBox.information(self, "Exported", f"CSV saved to:\n{csv_path}")
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))
