from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QPushButton, QWidget

_ACTIVE = (
    "QPushButton {"
    "  background: #1a3a1a; color: #81c784;"
    "  border: none; border-top: 2px solid #81c784;"
    "  font-size: 13px; font-weight: 700;"
    "}"
)
_INACTIVE = (
    "QPushButton {"
    "  background: #111; color: #666;"
    "  border: none; border-top: 2px solid transparent;"
    "  font-size: 13px;"
    "}"
    "QPushButton:pressed { color: #bbb; }"
)

_TABS = [
    ("identify", "Identify"),
    ("species",  "Species"),
    ("register", "Register"),
]


class NavBar(QWidget):
    """Three-tab bottom navigation bar."""

    tab_changed = pyqtSignal(str)  # emits the tab key string

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(56)
        self.setStyleSheet("background: #111;")

        self._buttons: dict[str, QPushButton] = {}
        hbox = QHBoxLayout(self)
        hbox.setContentsMargins(0, 0, 0, 0)
        hbox.setSpacing(0)

        for key, label in _TABS:
            btn = QPushButton(label)
            btn.setFixedHeight(56)
            btn.setStyleSheet(_INACTIVE)
            btn.clicked.connect(lambda _=False, k=key: self._on_clicked(k))
            self._buttons[key] = btn
            hbox.addWidget(btn)

        self.set_active("identify")

    def _on_clicked(self, key: str):
        self.set_active(key)
        self.tab_changed.emit(key)

    def set_active(self, key: str):
        for k, btn in self._buttons.items():
            btn.setStyleSheet(_ACTIVE if k == key else _INACTIVE)
