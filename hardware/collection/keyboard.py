from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

# Exported so collect_app.py can position the window
KB_HEIGHT = 240

_KEY_SS = (
    "QPushButton { background:#2c2c2c; color:#e8e8e8; border:1px solid #444;"
    " border-radius:5px; font-size:15px; font-weight:600; }"
    "QPushButton:pressed { background:#1565C0; border-color:#1976D2; }"
)
_SPEC_SS = (
    "QPushButton { background:#1a1a1a; color:#aaa; border:1px solid #383838;"
    " border-radius:5px; font-size:13px; font-weight:600; }"
    "QPushButton:pressed { background:#1565C0; }"
)
_SHIFT_ON_SS = (
    "QPushButton { background:#1565C0; color:#fff; border:none;"
    " border-radius:5px; font-size:13px; font-weight:700; }"
    "QPushButton:pressed { background:#0D47A1; }"
)
_DONE_SS = (
    "QPushButton { background:#2e7d32; color:#fff; border:none;"
    " border-radius:5px; font-size:14px; font-weight:700; }"
    "QPushButton:pressed { background:#1b5e20; }"
)

_ALPHA = [
    list("qwertyuiop"),
    list("asdfghjkl"),
    ["⇧"] + list("zxcvbnm") + ["⌫"],
]
_NUM = [
    list("1234567890"),
    list("-/:;()&@\"'"),
    list(".,?!_#%") + ["⌫"],
]

_ROW_H   = 46
_SPACING = 5


class FloatingKeyboard(QWidget):
    """Self-contained on-screen keyboard; never steals focus from the text field."""

    key_pressed = pyqtSignal()   # emitted on every keystroke to cancel pending hides

    def __init__(self):
        super().__init__(
            None,
            Qt.Tool
            | Qt.FramelessWindowHint
            | Qt.WindowDoesNotAcceptFocus
            | Qt.WindowStaysOnTopHint,
        )
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setStyleSheet("background:#111; border-top:2px solid #2a2a2a;")

        self._shifted   = False
        self._num_mode  = False
        self._shift_btn = None
        self._mode_btn  = None
        self._alpha_w   = None
        self._num_w     = None

        self._build_ui()

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 10)
        outer.setSpacing(_SPACING)

        self._alpha_w = self._panel(_ALPHA)
        self._num_w   = self._panel(_NUM)
        self._num_w.hide()

        outer.addWidget(self._alpha_w)
        outer.addWidget(self._num_w)
        outer.addLayout(self._bottom_row())

    def _panel(self, rows):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(_SPACING)
        for row in rows:
            h = QHBoxLayout()
            h.setSpacing(5)
            h.setContentsMargins(0, 0, 0, 0)
            for key in row:
                h.addWidget(self._key_btn(key))
            v.addLayout(h)
        return w

    def _key_btn(self, key):
        btn = QPushButton(key)
        btn.setFixedHeight(_ROW_H)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setFocusPolicy(Qt.NoFocus)
        if key == "⌫":
            btn.setStyleSheet(_SPEC_SS)
            btn.clicked.connect(self._backspace)
        elif key == "⇧":
            btn.setStyleSheet(_SPEC_SS)
            btn.clicked.connect(self._toggle_shift)
            self._shift_btn = btn
        else:
            btn.setStyleSheet(_KEY_SS)
            btn.clicked.connect(lambda _, k=key: self._type(k))
        return btn

    def _bottom_row(self):
        row = QHBoxLayout()
        row.setSpacing(5)

        self._mode_btn = QPushButton("123")
        self._mode_btn.setFixedSize(60, _ROW_H)
        self._mode_btn.setFocusPolicy(Qt.NoFocus)
        self._mode_btn.setStyleSheet(_SPEC_SS)
        self._mode_btn.clicked.connect(self._toggle_mode)

        space = QPushButton("space")
        space.setFixedHeight(_ROW_H)
        space.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        space.setFocusPolicy(Qt.NoFocus)
        space.setStyleSheet(_KEY_SS)
        space.clicked.connect(lambda: self._type(" "))

        done = QPushButton("Done ✓")
        done.setFixedSize(90, _ROW_H)
        done.setFocusPolicy(Qt.NoFocus)
        done.setStyleSheet(_DONE_SS)
        done.clicked.connect(self._on_done)

        row.addWidget(self._mode_btn)
        row.addWidget(space)
        row.addWidget(done)
        return row

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _type(self, char):
        self.key_pressed.emit()
        if self._shifted and char.isalpha():
            char = char.upper()
            self._shifted = False
            if self._shift_btn:
                self._shift_btn.setStyleSheet(_SPEC_SS)

        w = QApplication.focusWidget()
        if w is None:
            return
        if hasattr(w, "insert"):              # QLineEdit
            w.insert(char)
        elif hasattr(w, "insertPlainText"):   # QPlainTextEdit
            w.insertPlainText(char)

    def _backspace(self):
        self.key_pressed.emit()
        w = QApplication.focusWidget()
        if w is None:
            return
        if hasattr(w, "backspace"):
            w.backspace()
        else:
            from PyQt5.QtCore import QEvent
            from PyQt5.QtGui import QKeyEvent
            QApplication.sendEvent(
                w, QKeyEvent(QEvent.KeyPress, Qt.Key_Backspace, Qt.NoModifier)
            )

    def _toggle_shift(self):
        self.key_pressed.emit()
        self._shifted = not self._shifted
        if self._shift_btn:
            self._shift_btn.setStyleSheet(_SHIFT_ON_SS if self._shifted else _SPEC_SS)

    def _toggle_mode(self):
        self.key_pressed.emit()
        self._num_mode = not self._num_mode
        self._alpha_w.setVisible(not self._num_mode)
        self._num_w.setVisible(self._num_mode)
        self._mode_btn.setText("ABC" if self._num_mode else "123")

    def _on_done(self):
        w = QApplication.focusWidget()
        if w:
            w.clearFocus()
        self.hide()
