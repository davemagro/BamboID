from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QFrame,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

_LABEL_SS = (
    "color: #81c784; font-size: 11px; font-weight: 700; letter-spacing: 1px;"
)
_VALUE_SS = "color: #e0e0e0; font-size: 14px;"
_SEP_SS   = "color: #2a2a2a;"

FIELDS = [
    ("scientific_name", "SCIENTIFIC NAME"),
    ("common_name",     "COMMON NAME"),
    ("origin",          "ORIGIN & DISTRIBUTION"),
    ("description",     "DESCRIPTION"),
    ("uses",            "KNOWN / COMMON USES"),
    ("propagation",     "PROPAGATION METHODS"),
]


class SpeciesCard(QWidget):
    """Scrollable card displaying all six bamboo species profile fields."""

    def __init__(self, species: dict = None, parent=None):
        super().__init__(parent)
        self._labels: dict[str, QLabel] = {}
        self._build_ui()
        if species:
            self.set_species(species)

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        from PyQt5.QtWidgets import QScroller
        QScroller.grabGesture(scroll.viewport(), QScroller.TouchGesture)

        card = QWidget()
        card.setStyleSheet("background: #1a1a1a; border-radius: 8px;")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(16, 16, 16, 24)
        layout.setSpacing(0)

        for i, (key, heading) in enumerate(FIELDS):
            lbl_heading = QLabel(heading)
            lbl_heading.setStyleSheet(_LABEL_SS)
            layout.addWidget(lbl_heading)
            layout.addSpacing(4)

            lbl_value = QLabel("—")
            lbl_value.setStyleSheet(_VALUE_SS)
            lbl_value.setWordWrap(True)
            lbl_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl_value.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            layout.addWidget(lbl_value)
            self._labels[key] = lbl_value

            if i < len(FIELDS) - 1:
                layout.addSpacing(12)
                sep = QFrame()
                sep.setFrameShape(QFrame.HLine)
                sep.setStyleSheet(_SEP_SS)
                layout.addWidget(sep)
                layout.addSpacing(12)

        scroll.setWidget(card)
        outer.addWidget(scroll)

    def set_species(self, species: dict):
        for key, _ in FIELDS:
            value = (species.get(key) or "").strip() or "—"
            self._labels[key].setText(value)

    def clear(self):
        for lbl in self._labels.values():
            lbl.setText("—")
