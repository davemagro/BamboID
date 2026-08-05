from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from bamboo.github_gallery import GithubGallery
from bamboo.widgets.drawer import MODE_BAMBOID, install_drawer, reflow_drawer


class _SyncWorker(QObject):
    status   = pyqtSignal(str)
    finished = pyqtSignal(bool, str)  # (success, message)

    def __init__(self, operation: str, db, token: str = "",
                 repo_url: str = "", import_url: str = ""):
        super().__init__()
        self._operation  = operation   # "export" | "import"
        self._db         = db
        self._token      = token
        self._repo_url   = repo_url
        self._import_url = import_url

    @pyqtSlot()
    def run(self):
        try:
            if self._operation == "export":
                gallery = GithubGallery(self._token, self._repo_url)
                gallery.export(self._db)
                n = len([s for s in self._db.get_all_species()
                          if self._db.get_prototype(s["id"]) is not None])
                self.finished.emit(True, f"Exported {n} species")
            else:
                result = GithubGallery.import_from_url(self._import_url, self._db)
                msg = (
                    f"Done — {result['new_species']} new, "
                    f"{result['merged_species']} merged, "
                    f"{result['embeddings_added']} embeddings added"
                )
                self.finished.emit(True, msg)
        except Exception as exc:
            self.finished.emit(False, str(exc))


class SyncScreen(QWidget):
    """GitHub gallery sync screen — export your gallery or import from a repo URL."""

    go_back      = pyqtSignal()
    nav_requested = pyqtSignal(str)
    mode_changed  = pyqtSignal(str)

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self._db         = db
        self._worker     = None
        self._thread     = None
        self._build_ui()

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
        root = QVBoxLayout(self)
        root.setSpacing(0)
        root.setContentsMargins(0, 0, 0, 0)

        # ── Top bar ───────────────────────────────────────────────────
        top = QWidget()
        top.setFixedHeight(52)
        top.setStyleSheet("background: #141414;")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(8, 6, 8, 6)

        back_btn = QPushButton("← Back")
        back_btn.setFixedWidth(80)
        back_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #81c784;"
            " border: none; font-size: 14px; }"
            "QPushButton:pressed { color: #4caf50; }"
        )
        back_btn.clicked.connect(self.go_back)

        title = QLabel("Sync Gallery")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        burger_btn = QPushButton("☰")
        burger_btn.setFixedWidth(40)
        burger_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #ccc;"
            " border: none; font-size: 22px; font-weight: 600; }"
            "QPushButton:pressed { color: #81c784; }"
        )
        burger_btn.clicked.connect(self._open_burger_menu)

        top_h.addWidget(back_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(burger_btn)
        root.addWidget(top)

        # ── Scrollable content ────────────────────────────────────────
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.NoFrame)
        scroll_area.setStyleSheet("background: #0e0e0e; border: none;")
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        content = QWidget()
        content.setStyleSheet("background: #0e0e0e;")
        v = QVBoxLayout(content)
        v.setContentsMargins(20, 20, 20, 20)
        v.setSpacing(12)

        # ── Export section ────────────────────────────────────────────
        v.addWidget(self._section_label("YOUR GALLERY"))

        self._export_repo_input = self._input(
            placeholder="github.com/you/repo",
            stored_key="sync_repo_url",
        )
        v.addWidget(self._field_label("Repo URL"))
        v.addWidget(self._export_repo_input)

        self._token_input = self._input(
            placeholder="GitHub personal access token",
            stored_key="sync_token",
            password=True,
        )
        v.addWidget(self._field_label("Token"))
        v.addWidget(self._token_input)

        self._export_btn = self._action_btn("Export Gallery")
        self._export_btn.clicked.connect(self._on_export)
        v.addWidget(self._export_btn)

        self._export_status = self._status_label()
        v.addWidget(self._export_status)

        v.addSpacing(8)
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        v.addWidget(sep)
        v.addSpacing(8)

        # ── Import section ────────────────────────────────────────────
        v.addWidget(self._section_label("IMPORT FROM REPO"))

        self._import_url_input = self._input(
            placeholder="github.com/someone/their-repo",
        )
        v.addWidget(self._field_label("Repo URL"))
        v.addWidget(self._import_url_input)

        self._import_btn = self._action_btn("Import Gallery")
        self._import_btn.clicked.connect(self._on_import)
        v.addWidget(self._import_btn)

        self._import_status = self._status_label()
        v.addWidget(self._import_status)

        v.addStretch(1)
        scroll_area.setWidget(content)
        root.addWidget(scroll_area, stretch=1)

    # ── Widget helpers ─────────────────────────────────────────────────

    def _section_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #555; font-size: 11px; font-weight: 700;")
        return lbl

    def _field_label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("color: #888; font-size: 12px;")
        return lbl

    def _input(self, placeholder: str, stored_key: str = "",
               password: bool = False) -> QLineEdit:
        inp = QLineEdit()
        inp.setPlaceholderText(placeholder)
        inp.setFixedHeight(44)
        if password:
            inp.setEchoMode(QLineEdit.Password)
        inp.setStyleSheet(
            "QLineEdit { background: #1a1a1a; color: #e0e0e0;"
            " border: 1px solid #333; border-radius: 6px;"
            " padding: 0 12px; font-size: 14px; }"
            "QLineEdit:focus { border-color: #2e7d32; }"
        )
        if stored_key:
            saved = self._db.get_config(stored_key)
            if saved:
                inp.setText(saved)
        return inp

    def _action_btn(self, label: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setFixedHeight(56)
        btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 15px; font-weight: 600; border: none; border-radius: 6px; }"
            "QPushButton:pressed  { background: #0D47A1; }"
            "QPushButton:disabled { background: #1a2030; color: #555; }"
        )
        return btn

    def _status_label(self) -> QLabel:
        lbl = QLabel("")
        lbl.setFixedHeight(20)
        lbl.setStyleSheet("color: #888; font-size: 12px;")
        return lbl

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_export(self):
        repo_url = self._export_repo_input.text().strip()
        token    = self._token_input.text().strip()

        if not repo_url:
            self._export_status.setStyleSheet("color: #ef9a9a; font-size: 12px;")
            self._export_status.setText("Enter your repo URL first.")
            return
        if not token:
            self._export_status.setStyleSheet("color: #ef9a9a; font-size: 12px;")
            self._export_status.setText("Enter your GitHub token first.")
            return

        self._db.save_config("sync_repo_url", repo_url)
        self._db.save_config("sync_token",    token)

        self._set_busy(True, "export")
        self._export_status.setStyleSheet("color: #888; font-size: 12px;")
        self._export_status.setText("Exporting…")

        self._run_worker("export", token=token, repo_url=repo_url)

    def _on_import(self):
        import_url = self._import_url_input.text().strip()
        if not import_url:
            self._import_status.setStyleSheet("color: #ef9a9a; font-size: 12px;")
            self._import_status.setText("Enter a repo URL to import from.")
            return

        self._set_busy(True, "import")
        self._import_status.setStyleSheet("color: #888; font-size: 12px;")
        self._import_status.setText("Importing…")

        self._run_worker("import", import_url=import_url)

    def _run_worker(self, operation: str, token: str = "",
                    repo_url: str = "", import_url: str = ""):
        self._worker = _SyncWorker(
            operation  = operation,
            db         = self._db,
            token      = token,
            repo_url   = repo_url,
            import_url = import_url,
        )
        self._thread = QThread()
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(lambda ok, msg: self._on_finished(operation, ok, msg))
        self._worker.finished.connect(self._thread.quit)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.start()

    def _on_finished(self, operation: str, ok: bool, msg: str):
        self._set_busy(False, operation)
        color = "#81c784" if ok else "#ef9a9a"
        if operation == "export":
            self._export_status.setStyleSheet(f"color: {color}; font-size: 12px;")
            self._export_status.setText(msg)
        else:
            self._import_status.setStyleSheet(f"color: {color}; font-size: 12px;")
            self._import_status.setText(msg)

    def _set_busy(self, busy: bool, operation: str):
        self._export_btn.setEnabled(not busy or operation != "export")
        self._import_btn.setEnabled(not busy or operation != "import")

    # ------------------------------------------------------------------
    # Drawer
    # ------------------------------------------------------------------

    def _open_burger_menu(self):
        self._backdrop.setGeometry(0, 0, self.width(), self.height())
        self._backdrop.show()
        self._backdrop.raise_()
        self._drawer.slide_in()

    def _on_drawer_item(self, key: str):
        self._backdrop.hide()
        self._drawer.slide_out()
        if key != "sync":
            self.nav_requested.emit(key)

    def _on_drawer_mode(self, mode: str):
        self._backdrop.hide()
        self._drawer.slide_out()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)
