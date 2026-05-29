from datetime import datetime

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

_COMBO_SS = (
    "QComboBox {"
    "  background: #1c1c1c; color: #ddd;"
    "  border: 1px solid #333; border-radius: 4px;"
    "  padding: 12px 8px; font-size: 15px;"
    "}"
    "QComboBox::drop-down { border: none; width: 28px; }"
    "QComboBox QAbstractItemView {"
    "  background: #252525; color: #ddd;"
    "  selection-background-color: #1976D2;"
    "  font-size: 15px;"
    "}"
)
_LABEL_SS = "color: #888; font-size: 11px; font-weight: 700; letter-spacing: 1px;"

SAMPLE_PARTS = ["Culm", "Leaf", "Node", "Rhizome", "Shoot", "Root", "Other"]


class SessionSetupScreen(QWidget):
    session_started = pyqtSignal(dict)

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self._db = db
        self._build_ui()
        self.refresh()

    def refresh(self):
        pass

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

        # Top bar
        top = QWidget()
        top.setFixedHeight(56)
        top.setStyleSheet("background: #141414;")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(16, 10, 16, 10)
        title = QLabel("New Collection Session")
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

        # Form body
        form_w = QWidget()
        form_w.setStyleSheet("background: #111;")
        form = QVBoxLayout(form_w)
        form.setContentsMargins(20, 24, 20, 24)
        form.setSpacing(22)

        def field(label_text, widget):
            box = QVBoxLayout()
            box.setSpacing(6)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(_LABEL_SS)
            box.addWidget(lbl)
            box.addWidget(widget)
            return box

        # Sample part
        self._part_combo = QComboBox()
        self._part_combo.addItems(SAMPLE_PARTS)
        self._part_combo.setStyleSheet(_COMBO_SS)
        form.addLayout(field("SAMPLE PART", self._part_combo))

        form.addStretch()
        outer.addWidget(form_w, stretch=1)

        # Start button
        self._start_btn = QPushButton("Start Session  →")
        self._start_btn.setFixedHeight(64)
        self._start_btn.setStyleSheet(
            "QPushButton {"
            "  background: #1565C0; color: white;"
            "  font-size: 17px; font-weight: 700; border: none;"
            "}"
            "QPushButton:pressed  { background: #0D47A1; }"
        )
        self._start_btn.clicked.connect(self._on_start)
        outer.addWidget(self._start_btn)

    def _on_start(self):
        now = datetime.now()
        part = self._part_combo.currentText()
        session_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{part.lower()}"

        self.session_started.emit({
            "session_id": session_id,
            "species": "unknown",
            "collector": "",
            "sample_part": part,
            "location": "",
            "notes": "",
            "timestamp": now.isoformat(),
        })
