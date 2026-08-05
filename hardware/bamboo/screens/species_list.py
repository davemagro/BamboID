from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QScroller,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from bamboo.widgets.drawer import MODE_BAMBOID, install_drawer, reflow_drawer


class _SpeciesRow(QWidget):
    clicked = pyqtSignal(int)  # species_id

    def __init__(self, species: dict, parent=None):
        super().__init__(parent)
        self._id = species["id"]
        self.setFixedHeight(64)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet(
            "QWidget { background: #161616; border-bottom: 1px solid #252525; }"
            "QWidget:hover { background: #1e2a1e; }"
        )

        hbox = QHBoxLayout(self)
        hbox.setContentsMargins(16, 8, 16, 8)

        sci  = QLabel(species.get("scientific_name") or "Unknown")
        sci.setStyleSheet("color: #e0e0e0; font-size: 14px; font-style: italic;")
        com  = QLabel(species.get("common_name") or "")
        com.setStyleSheet("color: #888; font-size: 12px;")

        col = QVBoxLayout()
        col.setSpacing(2)
        col.addWidget(sci)
        col.addWidget(com)

        arr = QLabel("›")
        arr.setStyleSheet("color: #555; font-size: 20px;")

        hbox.addLayout(col, stretch=1)
        hbox.addWidget(arr)

    def mousePressEvent(self, _event):
        self.clicked.emit(self._id)


class SpeciesListScreen(QWidget):
    """Browseable, searchable list of all registered bamboo species."""

    go_register   = pyqtSignal()
    go_detail     = pyqtSignal(int)   # species_id
    nav_requested = pyqtSignal(str)   # "identify" | "register"
    mode_changed  = pyqtSignal(str)   # "bamboid"  | "collect"

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self._db = db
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

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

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

        title = QLabel("Species Registry")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        top_h.addWidget(burger_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addSpacing(40)   # balance the burger so the title stays centred
        root.addWidget(top)

        # ── Search bar ───────────────────────────────────────────────
        self._search = QLineEdit()
        self._search.setPlaceholderText("Search species…")
        self._search.setFixedHeight(40)
        self._search.setStyleSheet(
            "QLineEdit {"
            "  background: #1c1c1c; color: #ddd; border: none;"
            "  border-bottom: 1px solid #333; padding: 0 12px; font-size: 13px;"
            "}"
        )
        self._search.textChanged.connect(self._on_search)
        root.addWidget(self._search)

        # ── Scrollable list ──────────────────────────────────────────
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        self._scroll.setStyleSheet("background: #111;")
        QScroller.grabGesture(self._scroll.viewport(), QScroller.TouchGesture)

        self._list_widget = QWidget()
        self._list_widget.setStyleSheet("background: #111;")
        self._list_layout = QVBoxLayout(self._list_widget)
        self._list_layout.setSpacing(0)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.addStretch()

        self._scroll.setWidget(self._list_widget)
        root.addWidget(self._scroll, stretch=1)

        # ── Register button ───────────────────────────────────────────
        reg_btn = QPushButton("+ Register New Species")
        reg_btn.setFixedHeight(56)
        reg_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 15px; font-weight: 600; border: none; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        reg_btn.clicked.connect(self.go_register)
        root.addWidget(reg_btn)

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
        if key == "species":
            pass                          # already here
        elif key == "register":
            self.go_register.emit()       # use existing signal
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

    def activate(self):
        self._refresh(self._search.text().strip())

    def _on_search(self, text: str):
        self._refresh(text.strip())

    def _refresh(self, query: str = ""):
        # Remove all rows (keep the trailing stretch at index count-1)
        while self._list_layout.count() > 1:
            item = self._list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        species = (
            self._db.search_species(query) if query
            else self._db.get_all_species()
        )

        if not species:
            msg = "No species registered yet." if not query else "No results found."
            empty = QLabel(msg)
            empty.setAlignment(Qt.AlignCenter)
            empty.setStyleSheet("color: #555; font-size: 14px; padding: 40px;")
            self._list_layout.insertWidget(0, empty)
            return

        for sp in species:
            row = _SpeciesRow(sp)
            row.clicked.connect(self.go_detail)
            self._list_layout.insertWidget(self._list_layout.count() - 1, row)
