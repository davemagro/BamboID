**APPENDICE B**

**APPLICATION SOURCE CODE**

The following pages contain the full source code of the BamboID application (PyQt5 interface, DINOv3 + linear probe inference pipeline, SQLite data layer, and supporting screens/widgets). Data-collection tooling, dev/test utilities, and the demo-only mock inference server are omitted; only the code that constitutes the deployed identification system is included. Verbose docstrings and block comments have been trimmed for readability; short inline comments are retained.

# 

**B.1. Main Application Entry Point** (`bamboo_app.py`)

```python
#!/home/rpi/thesis/bamboo/.venv/bin/python3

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

DINO_OOD_BUDGET = 0.05

# Stack indices
IDX_HOME     = 0
IDX_RESULT   = 1
IDX_SPECIES  = 2
IDX_REGISTER = 3
IDX_COLLECT  = 4
IDX_SYNC     = 5

class _ModelWarmupWorker(QObject):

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

    def _start_model_warmup(self):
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
        self._result.show_profile(species_id)
        self._stack.setCurrentIndex(1)

    def closeEvent(self, event):
        self._home.shutdown()
        self._collect.shutdown()
        self._controller.close()
        self._mock_server.stop()
        self._db.close()
        event.accept()
        QApplication.instance().quit()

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
```

# 

**B.2. DINOv3 + Linear Probe Model** (`bamboo/model.py`)

```python
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────
EMBEDDING_DIM    = 384   # DINOv3 ViT-S+/16 CLS-token output dimension
UNIDENTIFIED_ID  = -1    # sentinel species_id meaning "cannot be identified"
                         # (SQLite AUTOINCREMENT always starts at 1, so -1 is safe)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)
_IMAGE_SIZE    = 224         # model input size (px)

# Linear-Probe hyper-params — match canonical research config (Phase 1 Step D)
_LP_STEPS = 100
_LP_LR    = 0.01
_LP_WD    = 1e-3

_OOD_BUDGET         = 0.03   # target false-reject rate used to calibrate tau
_OOD_GATE           = True   # enable the reject gate by default
_OOD_CAL_FOLDS      = 5      # K for cross-fit threshold calibration
_OOD_CAL_SEED       = 42     # deterministic calibration
_OOD_CAL_QUERY_SIZE = 3      # query group size for tau calibration (matches UI min)

# ── Helpers ────────────────────────────────────────────────────────────────

def _build_eval_transform():
    import torchvision.transforms as T
    from torchvision.transforms import InterpolationMode

    resize_size = int(_IMAGE_SIZE * 256 / 224)   # = 256
    return T.Compose([
        T.Resize(resize_size, interpolation=InterpolationMode.BICUBIC),
        T.CenterCrop(_IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])

class _HFViTWrapper:

    def __init__(self, hf_model) -> None:
        self.model = hf_model

    def __call__(self, x):
        return self.model(pixel_values=x).last_hidden_state[:, 0]

    def eval(self):
        self.model.eval()
        return self

    def to(self, device):
        self.model = self.model.to(device)
        return self

# ── Model ──────────────────────────────────────────────────────────────────

class DinoLinearProbeModel:

    def __init__(
        self,
        model_path: "Path | None" = None,
        device: str = "cpu",
        lp_steps: int = _LP_STEPS,
        lp_lr:    float = _LP_LR,
        lp_wd:    float = _LP_WD,
        ood_gate:   bool  = _OOD_GATE,
        ood_budget: float = _OOD_BUDGET,
    ) -> None:
        import torch

        self._device   = torch.device(device)
        self._lp_steps = lp_steps
        self._lp_lr    = lp_lr
        self._lp_wd    = lp_wd

        # Open-set reject gate (configurable; tau recalibrated on prototype change).
        self._ood_enabled = bool(ood_gate)
        self._ood_budget  = float(ood_budget)

        logger.info("Loading DINOv3 ViT-S+/16 backbone …")

        from transformers import AutoModel  # type: ignore[import]

        hf_id = "facebook/dinov3-vits16-pretrain-lvd1689m"
        if model_path is not None and Path(model_path).exists():
            # ── Local HuggingFace snapshot (fully offline) ─────────────────
            hf_model = AutoModel.from_pretrained(str(model_path))
            logger.info("DINOv3 weights loaded from local directory: %s", model_path)
        else:
            # ── HuggingFace Hub (downloaded once, cached at ~/.cache/huggingface/) ─
            hf_model = AutoModel.from_pretrained(hf_id)
            logger.info("DINOv3 weights loaded from HuggingFace Hub (cached)")

        backbone = _HFViTWrapper(hf_model)

        self._backbone  = backbone.eval().to(self._device)
        self._transform = _build_eval_transform()
        self._mock_id: "int | None" = None   # controlled by set_mock() / clear_mock()

        self._lp_cache_key:  "str | None" = None
        self._lp_cache_ids:  "list[int]"  = []
        self._lp_cache_head = None
        self._lp_cache_nway: int = 0
        self._lp_cache_tau:  "float | None" = None   # MSP reject threshold

        logger.info(
            "DinoLinearProbeModel (DINOv3 ViT-S+/16) ready — device=%s, lp_steps=%d",
            self._device, self._lp_steps,
        )

    # ── Startup warmup ────────────────────────────────────────────────────

    def warmup(self, prototypes: "dict | None" = None) -> None:
        import torch

        dummy = torch.zeros(
            1, 3, _IMAGE_SIZE, _IMAGE_SIZE, dtype=torch.float32
        ).to(self._device)
        with torch.no_grad():
            self._backbone(dummy)

        if prototypes and len(prototypes) >= 2:
            self._get_or_train_lp(prototypes)

    # ── Public API (same as the old ProtoNetModel stub) ────────────────────

    def encode(self, image_path: str) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        x   = self._transform(img).unsqueeze(0).to(self._device)
        with torch.no_grad():
            emb = self._backbone(x).squeeze(0)          # (384,)
            emb = F.normalize(emb, p=2, dim=0)
        return emb.cpu().numpy()                         # float32, shape (384,)

    def compute_prototype(self, support_paths: list) -> np.ndarray:
        if not support_paths:
            raise ValueError("support_paths must contain at least one image.")
        embs = [self.encode(p) for p in support_paths]
        return np.stack(embs)   # (n_support, 384), each row L2-normalized

    # ── Private helpers ───────────────────────────────────────────────────

    def _build_support(self, prototypes: dict):
        import torch

        ids: list[int]          = sorted(prototypes.keys())
        emb_rows: list          = []
        label_list: list[int]   = []

        for class_idx, sid in enumerate(ids):
            proto = prototypes[sid]
            if proto.ndim == 1:
                emb_rows.append(proto.reshape(1, -1))
                label_list.append(class_idx)
            else:
                emb_rows.append(proto)
                label_list.extend([class_idx] * len(proto))

        try:
            sup_np = np.vstack(emb_rows)
        except ValueError as exc:
            raise RuntimeError(
                "Prototype shape mismatch — the database likely contains entries "
                "from the old random stub (128-dim) mixed with DINO entries "
                "(384-dim). Clear the DB and re-register all species."
            ) from exc

        sup_emb   = torch.tensor(sup_np,     dtype=torch.float32).to(self._device)
        sup_label = torch.tensor(label_list, dtype=torch.long).to(self._device)
        return ids, sup_emb, sup_label, len(ids), sup_emb.shape[1]

    def _train_lp(self, sup_emb, sup_label, n_way: int, feat_dim: int):
        import torch.nn as nn
        import torch.nn.functional as F

        head = nn.Linear(feat_dim, n_way).to(self._device)
        nn.init.xavier_uniform_(head.weight)
        nn.init.zeros_(head.bias)

        import torch
        opt = torch.optim.Adam(
            head.parameters(), lr=self._lp_lr, weight_decay=self._lp_wd,
        )
        head.train()
        for _ in range(self._lp_steps):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(head(sup_emb), sup_label).backward()
            opt.step()
        head.eval()
        return head

    def _proto_cache_key(self, prototypes: dict) -> str:
        h = hashlib.sha1()
        for sid in sorted(prototypes.keys()):
            h.update(int(sid).to_bytes(8, "little", signed=True))
            h.update(np.ascontiguousarray(prototypes[sid]).tobytes())
        return h.hexdigest()

    def _get_or_train_lp(self, prototypes: dict):
        import torch

        key = self._proto_cache_key(prototypes)
        if key == self._lp_cache_key and self._lp_cache_head is not None:
            return (self._lp_cache_ids, self._lp_cache_head,
                    self._lp_cache_nway, self._lp_cache_tau)

        ids, sup_emb, sup_label, n_way, feat_dim = self._build_support(prototypes)
        torch.manual_seed(42)
        head = self._train_lp(sup_emb, sup_label, n_way, feat_dim)
        tau = self._compute_ood_tau(prototypes) if self._ood_enabled else None

        self._lp_cache_key  = key
        self._lp_cache_ids  = ids
        self._lp_cache_head = head
        self._lp_cache_nway = n_way
        self._lp_cache_tau  = tau
        return ids, head, n_way, tau

    def _compute_ood_tau(self, prototypes: dict) -> "float | None":
        import torch
        import torch.nn.functional as F

        ids = sorted(prototypes.keys())
        n_way = len(ids)
        if n_way < 2:
            return None

        # Per-class row matrices (2-D); legacy 1-D prototypes -> single row.
        per_class_rows = []
        for sid in ids:
            proto = prototypes[sid]
            rows = proto.reshape(1, -1) if proto.ndim == 1 else proto
            per_class_rows.append(np.ascontiguousarray(rows, dtype=np.float32))

        max_shots = max(r.shape[0] for r in per_class_rows)
        if max_shots < 2:          # nothing can be held out -> cannot calibrate
            return None
        K = min(_OOD_CAL_FOLDS, max_shots)

        rng = np.random.RandomState(_OOD_CAL_SEED)
        fold_assign = [
            np.array_split(rng.permutation(rows.shape[0]), K)
            for rows in per_class_rows
        ]

        cal_msp: list = []
        for f in range(K):
            fit_rows: list = []
            fit_labels: list = []
            held: dict = {}        # class_idx -> held-out row matrix
            for c, rows in enumerate(per_class_rows):
                held_idx = fold_assign[c][f] if f < len(fold_assign[c]) else np.array([], dtype=int)
                mask = np.ones(rows.shape[0], dtype=bool)
                if held_idx.size:
                    mask[held_idx] = False
                fit = rows[mask]
                if fit.shape[0] == 0:          # holding out would empty the class
                    fit = rows                  # keep it whole in the fit set
                    held_idx = np.array([], dtype=int)
                fit_rows.append(fit)
                fit_labels.extend([c] * fit.shape[0])
                if held_idx.size:
                    held[c] = rows[held_idx]
            if not held:
                continue

            sup = torch.tensor(np.vstack(fit_rows), dtype=torch.float32).to(self._device)
            lbl = torch.tensor(fit_labels, dtype=torch.long).to(self._device)
            torch.manual_seed(_OOD_CAL_SEED + f)
            head = self._train_lp(sup, lbl, n_way, sup.shape[1])

            for c, rows in held.items():
                q_size = _OOD_CAL_QUERY_SIZE
                rng_g  = np.random.RandomState(_OOD_CAL_SEED + f * 1000 + c)
                idx    = rng_g.permutation(rows.shape[0])
                for start in range(0, len(idx), q_size):
                    group = rows[idx[start:start + q_size]]
                    q = group.mean(axis=0)
                    nrm = float(np.linalg.norm(q))
                    if nrm > 0:
                        q = q / nrm
                    qt = torch.tensor(q, dtype=torch.float32).unsqueeze(0).to(self._device)
                    with torch.no_grad():
                        p = F.softmax(head(qt), dim=1).squeeze(0)
                    cal_msp.append(1.0 - float(p.max()))

        if not cal_msp:
            return None
        return float(np.quantile(np.asarray(cal_msp, dtype=np.float64),
                                 1.0 - self._ood_budget))

    def _apply_ood_gate(self, results: list, tau: "float | None") -> list:
        if not self._ood_enabled or tau is None or not results:
            return results
        top_sid, top_conf = results[0]
        if top_sid == UNIDENTIFIED_ID:
            return results
        if (1.0 - float(top_conf)) >= tau:
            return [(UNIDENTIFIED_ID, float(top_conf))] + results
        return results

    # ── Public API ────────────────────────────────────────────────────────

    def identify(
        self,
        query_path: str,
        prototypes: dict,   # dict[int, np.ndarray] — 1-D mean OR 2-D matrix
    ) -> list:
        import torch
        import torch.nn.functional as F

        if not prototypes:
            return []

        # ── Mock override ─────────────────────────────────────────────────
        if self._mock_id is not None:
            logger.debug("identify() short-circuited by mock_id=%d", self._mock_id)
            if self._mock_id == UNIDENTIFIED_ID:
                return [(UNIDENTIFIED_ID, 0.0)]
            return [(self._mock_id, 1.0)]

        ids = sorted(prototypes.keys())
        if len(ids) == 1:
            return [(ids[0], 1.0)]

        ids, head, n_way, tau = self._get_or_train_lp(prototypes)

        q_vec = torch.tensor(
            self.encode(query_path), dtype=torch.float32,
        ).unsqueeze(0).to(self._device)

        with torch.no_grad():
            probs = F.softmax(head(q_vec), dim=1).squeeze(0)

        results = [(ids[i], float(probs[i])) for i in range(n_way)]
        results.sort(key=lambda x: x[1], reverse=True)
        return self._apply_ood_gate(results, tau)

    def identify_from_embeddings(
        self,
        query_embs: list,    # list[np.ndarray] — each (384,), unit-norm
        prototypes: dict,    # dict[int, np.ndarray]
    ) -> list:
        import torch
        import torch.nn.functional as F

        if not prototypes or not query_embs:
            return []

        # ── Mock override ─────────────────────────────────────────────────
        if self._mock_id is not None:
            logger.debug(
                "identify_from_embeddings() short-circuited by mock_id=%d",
                self._mock_id,
            )
            if self._mock_id == UNIDENTIFIED_ID:
                return [(UNIDENTIFIED_ID, 0.0)]
            return [(self._mock_id, 1.0)]

        ids = sorted(prototypes.keys())
        if len(ids) == 1:
            return [(ids[0], 1.0)]

        # ── Aggregate queries: mean of embeddings, then L2 renorm ────────
        q_mean = np.stack(query_embs).mean(axis=0)        # (384,)
        norm   = float(np.linalg.norm(q_mean))
        if norm > 0:
            q_mean = q_mean / norm

        # ── Reuse or train LP head ────────────────────────────────────────
        ids, head, n_way, tau = self._get_or_train_lp(prototypes)

        # ── One forward + softmax on the aggregated query ────────────────
        q_vec = torch.tensor(
            q_mean, dtype=torch.float32,
        ).unsqueeze(0).to(self._device)
        with torch.no_grad():
            probs = F.softmax(head(q_vec), dim=1).squeeze(0)

        results = [(ids[i], float(probs[i])) for i in range(n_way)]
        results.sort(key=lambda x: x[1], reverse=True)
        return self._apply_ood_gate(results, tau)

    # ── Mock override control ──────────────────────────────────────────────

    def set_mock(self, species_id: int) -> None:
        self._mock_id = species_id
        logger.info("Mock override SET — species_id=%d", species_id)

    def clear_mock(self) -> None:
        self._mock_id = None
        logger.info("Mock override CLEARED — real inference restored")

    def get_mock(self) -> "int | None":
        return self._mock_id

    # ── Open-set reject gate control ────────────────────────────────────────

    def set_ood_budget(self, budget: float) -> None:
        self._ood_budget = float(budget)
        self._lp_cache_key = None
        logger.info("OOD reject budget set to %.4f (tau will recalibrate)", self._ood_budget)

    def get_ood_budget(self) -> float:
        return self._ood_budget

    def set_ood_enabled(self, enabled: bool) -> None:
        self._ood_enabled = bool(enabled)
        self._lp_cache_key = None
        logger.info("OOD reject gate %s", "ENABLED" if self._ood_enabled else "DISABLED")

    def is_ood_enabled(self) -> bool:
        return self._ood_enabled

    def __repr__(self) -> str:
        return (
            f"DinoLinearProbeModel(backbone=dinov3_vits16, "
            f"device={self._device}, "
            f"lp_steps={self._lp_steps}, "
            f"lp_lr={self._lp_lr}, "
            f"lp_wd={self._lp_wd})"
        )

ProtoNetModel = DinoLinearProbeModel
```

# 

**B.3. SQLite Data Layer** (`bamboo/database.py`)

```python
import io
import sqlite3
from pathlib import Path

import numpy as np

DB_PATH = Path.home() / ".local" / "share" / "bamboid" / "species.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS species (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    scientific_name  TEXT    NOT NULL UNIQUE,
    common_name      TEXT    DEFAULT '',
    origin           TEXT    DEFAULT '',
    description      TEXT    DEFAULT '',
    uses             TEXT    DEFAULT '',
    propagation      TEXT    DEFAULT '',
    created_at       TEXT    DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS species_images (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    species_id  INTEGER NOT NULL REFERENCES species(id) ON DELETE CASCADE,
    image_path  TEXT    NOT NULL,
    is_support  INTEGER DEFAULT 1
);

CREATE TABLE IF NOT EXISTS prototypes (
    species_id  INTEGER PRIMARY KEY REFERENCES species(id) ON DELETE CASCADE,
    embedding   BLOB    NOT NULL
);

CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

class BambooDatabase:
    def __init__(self, db_path: Path = DB_PATH):
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self):
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def get_all_species(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM species ORDER BY scientific_name"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_species_by_id(self, species_id: int) -> dict | None:
        row = self._conn.execute(
            "SELECT * FROM species WHERE id = ?", (species_id,)
        ).fetchone()
        return dict(row) if row else None

    def search_species(self, query: str) -> list[dict]:
        like = f"%{query}%"
        rows = self._conn.execute(
            "SELECT * FROM species "
            "WHERE scientific_name LIKE ? OR common_name LIKE ? "
            "ORDER BY scientific_name",
            (like, like),
        ).fetchall()
        return [dict(r) for r in rows]

    def add_species(
        self,
        scientific_name: str,
        common_name: str = "",
        origin: str = "",
        description: str = "",
        uses: str = "",
        propagation: str = "",
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO species "
            "(scientific_name, common_name, origin, description, uses, propagation) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (scientific_name, common_name, origin, description, uses, propagation),
        )
        self._conn.commit()
        return cur.lastrowid

    def add_species_image(
        self, species_id: int, image_path: str, is_support: bool = True
    ):
        self._conn.execute(
            "INSERT INTO species_images (species_id, image_path, is_support) "
            "VALUES (?, ?, ?)",
            (species_id, image_path, 1 if is_support else 0),
        )
        self._conn.commit()

    def get_species_images(self, species_id: int) -> list[dict]:
        rows = self._conn.execute(
            "SELECT * FROM species_images WHERE species_id = ?", (species_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def save_prototype(self, species_id: int, embedding: np.ndarray):
        buf = io.BytesIO()
        np.save(buf, embedding)
        self._conn.execute(
            "INSERT OR REPLACE INTO prototypes (species_id, embedding) VALUES (?, ?)",
            (species_id, buf.getvalue()),
        )
        self._conn.commit()

    def get_prototype(self, species_id: int) -> "np.ndarray | None":
        row = self._conn.execute(
            "SELECT embedding FROM prototypes WHERE species_id = ?", (species_id,)
        ).fetchone()
        if row is None:
            return None
        return np.load(io.BytesIO(row["embedding"]))

    def get_all_prototypes(self) -> "dict[int, np.ndarray]":
        rows = self._conn.execute(
            "SELECT species_id, embedding FROM prototypes"
        ).fetchall()
        return {
            row["species_id"]: np.load(io.BytesIO(row["embedding"]))
            for row in rows
        }

    def merge_prototype(self, species_id: int, new_embeddings: "np.ndarray") -> int:
        existing = self.get_prototype(species_id)
        if existing is None:
            self.save_prototype(species_id, new_embeddings)
            return len(new_embeddings)
        merged = np.vstack([existing, new_embeddings])
        _, idx = np.unique(merged.round(6), axis=0, return_index=True)
        deduped = merged[np.sort(idx)]
        added = len(deduped) - len(existing)
        self.save_prototype(species_id, deduped)
        return max(0, added)

    def get_species_by_scientific_name(self, name: str) -> "dict | None":
        row = self._conn.execute(
            "SELECT * FROM species WHERE scientific_name = ?", (name,)
        ).fetchone()
        return dict(row) if row else None

    def save_config(self, key: str, value: str):
        self._conn.execute(
            "INSERT OR REPLACE INTO config (key, value) VALUES (?, ?)", (key, value)
        )
        self._conn.commit()

    def get_config(self, key: str, default: str = "") -> str:
        row = self._conn.execute(
            "SELECT value FROM config WHERE key = ?", (key,)
        ).fetchone()
        return row["value"] if row else default
```

# 

**B.4. Session Logger** (`bamboo/session_logger.py`)

```python
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

# Keep in sync with bamboo.model.UNIDENTIFIED_ID
_UNIDENTIFIED_ID = -1

LOG_PATH = Path.home() / ".local" / "share" / "bamboid" / "session_log.jsonl"

def log_session(
    image_paths: list,
    results: list,              # [(species_id, confidence), …] sorted desc
    db,                         # BambooDatabase — read-only name lookups
    session_id: str = "",       # shared ID for all captures in one session
    capture_index: int = 1,     # 1-based index of this capture within the session
    mode: str = "bamboid",
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    if not session_id:
        session_id = now.strftime("%Y%m%d_%H%M%S")

    # ── Build top-result block ────────────────────────────────────────────
    if not results:
        top = {
            "species_id":      None,
            "scientific_name": "No species registered",
            "common_name":     "",
            "confidence_pct":  0.0,
        }
    else:
        sid, conf = results[0]
        if sid == _UNIDENTIFIED_ID:
            top = {
                "species_id":      _UNIDENTIFIED_ID,
                "scientific_name": "Cannot identify",
                "common_name":     "",
                "confidence_pct":  0.0,
            }
        else:
            sp  = db.get_species_by_id(sid) or {}
            top = {
                "species_id":      sid,
                "scientific_name": sp.get("scientific_name", f"Species #{sid}"),
                "common_name":     sp.get("common_name", ""),
                "confidence_pct":  round(conf * 100, 1),
            }

    entry = {
        "timestamp":     now.isoformat(),
        "session_id":    session_id,
        "capture_index": capture_index,
        "n_images":      len(image_paths),
        "images":        [str(p) for p in image_paths],
        "top_result":    top,
        "all_results":   [[sid, round(conf, 4)] for sid, conf in results],
        "mode":          mode,
    }

    try:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info(
            "Session logged — %s [capture %d]  |  %s  %.0f%%  |  %d image(s)",
            session_id,
            capture_index,
            top["scientific_name"],
            top["confidence_pct"],
            len(image_paths),
        )
    except OSError as exc:
        logger.warning("Could not write session log: %s", exc)
```

# 

**B.5. GitHub Gallery Sync** (`bamboo/github_gallery.py`)

```python
import base64
import json
from datetime import datetime, timezone

import numpy as np
import requests

class GithubGallery:
    _API = "https://api.github.com"
    _RAW = "https://raw.githubusercontent.com"

    def __init__(self, token: str, repo_url: str):
        self._token = token.strip()
        self._owner, self._repo = self._parse_repo(repo_url)

    def export(self, db) -> str:
        species_list = db.get_all_species()
        if not species_list:
            raise ValueError("No species registered — nothing to export.")

        entries = []
        for sp in species_list:
            proto = db.get_prototype(sp["id"])
            if proto is None:
                continue
            entries.append({
                "scientific_name": sp["scientific_name"],
                "common_name":     sp.get("common_name", ""),
                "origin":          sp.get("origin", ""),
                "description":     sp.get("description", ""),
                "uses":            sp.get("uses", ""),
                "propagation":     sp.get("propagation", ""),
                "embeddings":      proto.tolist(),
            })

        if not entries:
            raise ValueError("No species with embeddings — nothing to export.")

        gallery = {
            "version":     1,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "species":     entries,
        }
        content_bytes = json.dumps(gallery, indent=2).encode()
        content_b64   = base64.b64encode(content_bytes).decode()

        sha     = self._get_file_sha("gallery.json")
        payload = {
            "message": f"Update gallery ({len(entries)} species)",
            "content": content_b64,
        }
        if sha:
            payload["sha"] = sha

        url  = f"{self._API}/repos/{self._owner}/{self._repo}/contents/gallery.json"
        resp = requests.put(url, json=payload, headers=self._headers(), timeout=30)
        if resp.status_code == 401:
            raise PermissionError("Invalid GitHub token — check your token and try again.")
        if resp.status_code == 404:
            raise FileNotFoundError(
                f"Repo not found: github.com/{self._owner}/{self._repo}\n"
                "Make sure the repo exists and your token has 'Contents: write' access."
            )
        resp.raise_for_status()

        # Push README.md alongside gallery.json
        readme_content   = self._build_readme(self._owner, self._repo, entries, gallery["exported_at"])
        readme_b64        = base64.b64encode(readme_content.encode()).decode()
        readme_sha        = self._get_file_sha("README.md")
        readme_payload    = {
            "message": f"Update gallery README ({len(entries)} species)",
            "content": readme_b64,
        }
        if readme_sha:
            readme_payload["sha"] = readme_sha
        readme_url = f"{self._API}/repos/{self._owner}/{self._repo}/contents/README.md"
        requests.put(readme_url, json=readme_payload, headers=self._headers(), timeout=30).raise_for_status()

        return f"https://github.com/{self._owner}/{self._repo}"

    def _get_file_sha(self, filename: str) -> "str | None":
        url  = f"{self._API}/repos/{self._owner}/{self._repo}/contents/{filename}"
        resp = requests.get(url, headers=self._headers(), timeout=15)
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        return resp.json().get("sha")

    @staticmethod
    def _build_readme(owner: str, repo: str, entries: list, exported_at: str) -> str:
        n = len(entries)
        date_str = exported_at[:10]  # YYYY-MM-DD

        lines = [
            f"# BamboID Gallery — {owner}/{repo}",
            "",
            f"**{n} species** · Exported {date_str}",
            "",
            f"To import into BamboID: open the drawer → **Sync Gallery** → paste `github.com/{owner}/{repo}`",
            "",
            "---",
            "",
            "## Species",
            "",
            "| # | Scientific Name | Common Name | Support Embeddings |",
            "|---|----------------|-------------|-------------------|",
        ]
        for i, entry in enumerate(entries, 1):
            n_support = len(entry["embeddings"])
            lines.append(
                f"| {i} | {entry['scientific_name']} "
                f"| {entry['common_name'] or '—'} "
                f"| {n_support} |"
            )

        lines += ["", "---", "", "## Species Details", ""]

        for entry in entries:
            lines += [
                f"### {entry['scientific_name']}",
                f"**Common Name:** {entry['common_name'] or '—'}  ",
                f"**Origin:** {entry['origin'] or '—'}  ",
                f"**Description:** {entry['description'] or '—'}  ",
                f"**Uses:** {entry['uses'] or '—'}  ",
                f"**Propagation:** {entry['propagation'] or '—'}  ",
                "",
            ]

        return "\n".join(lines)

    def _headers(self) -> dict:
        return {
            "Authorization": f"token {self._token}",
            "Accept": "application/vnd.github.v3+json",
        }

    @staticmethod
    def import_from_url(repo_url: str, db) -> dict:
        owner, repo = GithubGallery._parse_repo(repo_url)

        gallery = None
        for branch in ("main", "master"):
            url  = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/gallery.json"
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                gallery = resp.json()
                break

        if gallery is None:
            raise FileNotFoundError(
                f"gallery.json not found in {repo_url}\n"
                "Make sure the repo is public and has been exported at least once."
            )

        new_species      = 0
        merged_species   = 0
        embeddings_added = 0

        for entry in gallery.get("species", []):
            sci_name = entry.get("scientific_name", "").strip()
            if not sci_name:
                continue

            raw = entry.get("embeddings", [])
            if not raw:
                continue
            embeddings = np.array(raw, dtype=np.float32)
            if embeddings.ndim == 1:
                embeddings = embeddings.reshape(1, -1)

            existing = db.get_species_by_scientific_name(sci_name)
            if existing is None:
                species_id = db.add_species(
                    scientific_name = sci_name,
                    common_name     = entry.get("common_name", ""),
                    origin          = entry.get("origin", ""),
                    description     = entry.get("description", ""),
                    uses            = entry.get("uses", ""),
                    propagation     = entry.get("propagation", ""),
                )
                new_species += 1
            else:
                species_id = existing["id"]
                merged_species += 1

            added = db.merge_prototype(species_id, embeddings)
            embeddings_added += added

        return {
            "new_species":      new_species,
            "merged_species":   merged_species,
            "embeddings_added": embeddings_added,
        }

    @staticmethod
    def _parse_repo(repo_url: str) -> "tuple[str, str]":
        url = repo_url.strip().rstrip("/")
        # Strip .git suffix
        if url.endswith(".git"):
            url = url[:-4]
        # Strip protocol + host
        if "github.com/" in url:
            url = url.split("github.com/", 1)[1]
        # Drop any trailing path segments beyond owner/repo
        parts = [p for p in url.split("/") if p]
        if len(parts) < 2:
            raise ValueError(
                f"Cannot parse GitHub repo from: {repo_url!r}\n"
                "Expected format: github.com/owner/repo"
            )
        return parts[0], parts[1]
```

# 

**B.6. Identify Screen** (`bamboo/screens/home.py`)

```python
import sys
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import (
    QObject, QThread, QTimer, Qt, pyqtSignal, pyqtSlot,
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton,
    QScrollArea, QScroller, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from camera_app import ROTATION_CYCLE, ROTATION_LABELS, RotatedPreview, RotateWorker
from bamboo.model import UNIDENTIFIED_ID
from bamboo.session_logger import log_session
from bamboo.widgets.drawer import (
    MODE_BAMBOID, MODE_COLLECT, install_drawer, reflow_drawer,
)

AF_MODES = ["Continuous", "Auto", "Manual"]
DEFAULT_AF = "Continuous"

# Portrait-native resolutions (width < height) to match the live preview
BAMBOO_RESOLUTIONS = {
    "11.9 MP  (2592×4608)": (2592, 4608),
    "4 MP     (1440×2560)": (1440, 2560),
    "2 MP     (1080×1920)": (1080, 1920),
    "0.9 MP   (720×1280)":  (720,  1280),
}
DEFAULT_RES = "2 MP     (1080×1920)"

CAPTURE_DIR = Path.home() / "Pictures" / "bamboid"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

NO_GL = "--no-gl" in sys.argv

class _ThumbLabel(QLabel):

    tapped = pyqtSignal(int)

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self._idx = index
        self.setCursor(Qt.PointingHandCursor)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.tapped.emit(self._idx)
        super().mousePressEvent(event)

class _ImagePreviewOverlay(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background: #000;")
        self.hide()

        self._paths: list = []
        self._idx:   int  = 0

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Top bar ────────────────────────────────────────────────────
        top = QWidget()
        top.setFixedHeight(52)
        top.setStyleSheet("background: rgba(0,0,0,160);")
        top_h = QHBoxLayout(top)
        top_h.setContentsMargins(12, 8, 12, 8)

        self._counter = QLabel("1 / 1")
        self._counter.setStyleSheet(
            "color: #ccc; font-size: 14px; font-weight: 600;"
        )

        hint = QLabel("Tap image to close")
        hint.setAlignment(Qt.AlignCenter)
        hint.setStyleSheet("color: #4a4a4a; font-size: 11px;")

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(40, 40)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888;"
            " border: none; font-size: 20px; }"
            "QPushButton:pressed { color: #fff; }"
        )
        close_btn.clicked.connect(self.hide)

        top_h.addWidget(self._counter)
        top_h.addWidget(hint, stretch=1)
        top_h.addWidget(close_btn)
        root.addWidget(top)

        # ── Image area ─────────────────────────────────────────────────
        self._img_lbl = QLabel()
        self._img_lbl.setAlignment(Qt.AlignCenter)
        self._img_lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self._img_lbl, stretch=1)

        # ── Nav bar ────────────────────────────────────────────────────
        nav = QWidget()
        nav.setFixedHeight(60)
        nav.setStyleSheet("background: rgba(0,0,0,160);")
        nav_h = QHBoxLayout(nav)
        nav_h.setContentsMargins(12, 8, 12, 8)
        nav_h.setSpacing(12)

        _btn_ss = (
            "QPushButton { background: #1e1e1e; color: #ccc;"
            " border: 1px solid #333; border-radius: 6px;"
            " font-size: 15px; font-weight: 700; }"
            "QPushButton:pressed  { background: #2e2e2e; }"
            "QPushButton:disabled { color: #3a3a3a; border-color: #222; }"
        )
        self._prev_btn = QPushButton("‹  Prev")
        self._prev_btn.setFixedHeight(44)
        self._prev_btn.setStyleSheet(_btn_ss)
        self._prev_btn.clicked.connect(self._go_prev)

        self._next_btn = QPushButton("Next  ›")
        self._next_btn.setFixedHeight(44)
        self._next_btn.setStyleSheet(_btn_ss)
        self._next_btn.clicked.connect(self._go_next)

        nav_h.addWidget(self._prev_btn, stretch=1)
        nav_h.addWidget(self._next_btn, stretch=1)
        root.addWidget(nav)

    # ── Public ─────────────────────────────────────────────────────────

    def show_images(self, paths: list, index: int = 0):
        self._paths = list(paths)
        self._idx   = max(0, min(index, len(paths) - 1))
        self._reload()
        self.show()
        self.raise_()

    # ── Private ────────────────────────────────────────────────────────

    def _reload(self):
        n = len(self._paths)
        if not n:
            return
        self._counter.setText(f"{self._idx + 1}  /  {n}")
        self._prev_btn.setEnabled(self._idx > 0)
        self._next_btn.setEnabled(self._idx < n - 1)

        px = QPixmap(self._paths[self._idx])
        if not px.isNull():
            avail_w = max(self.width(), 100)
            avail_h = max(self.height() - 112, 100)   # 52 top + 60 nav
            self._img_lbl.setPixmap(
                px.scaled(avail_w, avail_h,
                          Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        else:
            self._img_lbl.clear()
            self._img_lbl.setText("Image unavailable")

    def _go_prev(self):
        if self._idx > 0:
            self._idx -= 1
            self._reload()

    def _go_next(self):
        if self._idx < len(self._paths) - 1:
            self._idx += 1
            self._reload()

    # Tap anywhere outside the buttons → close
    def mousePressEvent(self, event):
        self.hide()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible() and self._paths:
            self._reload()

class _MultiIdentifyWorker(QObject):

    # (image_paths, new_embedding, [(species_id, confidence)])
    finished = pyqtSignal(list, object, list)
    error    = pyqtSignal(str)

    def __init__(
        self,
        new_path:    str,
        cached_embs: list,    # list[np.ndarray] — prior captures, may be empty
        all_paths:   list,    # paths AFTER appending new_path
        model,
        prototypes:  dict,
    ):
        super().__init__()
        self._new_path    = new_path
        self._cached_embs = list(cached_embs)
        self._all_paths   = list(all_paths)
        self._model       = model
        self._prototypes  = prototypes

    @pyqtSlot()
    def run(self):
        try:
            new_emb  = self._model.encode(self._new_path)        # (384,) unit-norm
            all_embs = self._cached_embs + [new_emb]
            results  = self._model.identify_from_embeddings(
                all_embs, self._prototypes,
            )
            self.finished.emit(self._all_paths, new_emb, results)
        except Exception as exc:
            self.error.emit(str(exc))

class HomeScreen(QWidget):

    identify_done = pyqtSignal(list, list)  # (image_paths, results) → MainWindow
    close_app     = pyqtSignal()
    nav_requested = pyqtSignal(str)        # "species" | "register"
    mode_changed  = pyqtSignal(str)        # "bamboid" | "collect"

    def __init__(self, controller, model, db, parent=None):
        super().__init__(parent)
        self._controller = controller
        self._model      = model
        self._db         = db
        self._busy       = False

        # ── Session state (multi-image query accumulation) ─────────────────
        self._session_active  : bool      = False
        self._session_id      : str       = ""   # shared ID for all captures in session
        self._query_paths     : list[str] = []   # all images captured this session
        self._query_embeddings: list      = []   # parallel to _query_paths; one (384,) np.ndarray per capture
        self._current_results : list      = []   # latest aggregated identify result

        self._cap_worker = None
        self._cap_thread = None
        self._id_worker  = None
        self._id_thread  = None

        self._build_ui()
        self._meta_timer = QTimer()
        self._meta_timer.setInterval(500)
        self._meta_timer.timeout.connect(self._update_status)

        # Drawer + backdrop overlay (children of this screen)
        self._drawer, self._backdrop = install_drawer(self, MODE_BAMBOID)
        self._drawer.item_clicked.connect(self._on_drawer_item)
        self._drawer.mode_changed.connect(self._on_drawer_mode)

        # Nav items for the BamboID flow
        for key, label in (
            ("identify", "📷  Identify"),
            ("species",  "🌿  Species"),
            ("register", "➕  Register"),
            ("sync",     "☁️  Sync Gallery"),
        ):
            self._drawer.add_nav_item(key, label)

        # Screen-specific extra: toggle the camera controls row
        self._drawer.add_separator()
        self._controls_toggle = QCheckBox("Show camera controls")
        self._controls_toggle.setChecked(False)
        self._controls_toggle.setStyleSheet(
            "QCheckBox { color: #d0d0d0; font-size: 14px; padding: 12px 22px; }"
            "QCheckBox::indicator { width: 18px; height: 18px; }"
            "QCheckBox::indicator:unchecked {"
            "  background: #1a1a1a; border: 1px solid #444; border-radius: 3px; }"
            "QCheckBox::indicator:checked {"
            "  background: #2e7d32; border: 1px solid #2e7d32; border-radius: 3px; }"
        )
        self._controls_toggle.toggled.connect(self._controls_row.setVisible)
        self._drawer.content_layout.addWidget(self._controls_toggle)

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
        self._burger_btn = burger_btn

        title = QLabel("BamboID")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        close_btn = QPushButton("✕")
        close_btn.setFixedWidth(40)
        close_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888;"
            " border: none; font-size: 18px; }"
            "QPushButton:pressed { color: #e57373; }"
        )
        close_btn.clicked.connect(self.close_app)

        top_h.addWidget(burger_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(close_btn)
        root.addWidget(top)

        # ── Viewfinder ────────────────────────────────────────────────
        self._vf_container = QWidget()
        self._vf_container.setStyleSheet("background: black;")
        self._vf_layout = QVBoxLayout(self._vf_container)
        self._vf_layout.setContentsMargins(0, 0, 0, 0)
        self._vf_placeholder = QLabel("Initialising camera…")
        self._vf_placeholder.setAlignment(Qt.AlignCenter)
        self._vf_placeholder.setStyleSheet("color: #555; font-size: 16px;")
        self._vf_layout.addWidget(self._vf_placeholder)
        root.addWidget(self._vf_container, stretch=1)

        # ── Camera controls row (toggleable via the drawer) ───────────
        self._controls_row = self._build_controls_row()
        self._controls_row.hide()  # hidden by default for max preview area
        root.addWidget(self._controls_row)

        # ── Live-result panel (hidden until first image identified) ──────
        self._result_panel = self._build_result_panel()
        root.addWidget(self._result_panel)

        # ── Captured-image thumbnail strip (hidden until session starts) ─
        self._thumb_strip_widget = self._build_thumb_strip()
        root.addWidget(self._thumb_strip_widget)

        # ── Identify button (idle mode) ────────────────────────────────
        self._identify_btn = QPushButton("Identify Species")
        self._identify_btn.setFixedHeight(72)
        self._identify_btn.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._identify_btn.setStyleSheet(
            "QPushButton {"
            "  background: #2e7d32; color: white;"
            "  font-size: 20px; font-weight: 700;"
            "  border: none; border-radius: 0;"
            "}"
            "QPushButton:pressed  { background: #1b5e20; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
        )
        self._identify_btn.clicked.connect(self._on_identify)
        root.addWidget(self._identify_btn)

        # ── Session buttons (shown during multi-image session) ────────
        self._session_btns = self._build_session_btns()
        root.addWidget(self._session_btns)

        # ── Status line ───────────────────────────────────────────────
        self._status = QLabel("Initialising…")
        self._status.setFixedHeight(24)
        self._status.setAlignment(Qt.AlignCenter)
        self._status.setStyleSheet(
            "background: #0e0e0e; color: #666; font-size: 11px;"
        )
        root.addWidget(self._status)

        # ── Preview overlay (created last so it sits on top) ──────────
        self._preview_overlay = _ImagePreviewOverlay(self)
        self._preview_overlay.setGeometry(self.rect())

    def activate(self):
        self._meta_timer.start()

    def deactivate(self):
        self._meta_timer.stop()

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
        # "identify" is this screen — just dismiss; anything else navigates.
        if key != "identify":
            self.nav_requested.emit(key)

    def _on_drawer_mode(self, mode: str):
        self._close_drawer()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)
        if hasattr(self, "_preview_overlay"):
            self._preview_overlay.setGeometry(self.rect())

    def _build_controls_row(self) -> QWidget:
        _COMBO = (
            "QComboBox { background:#252525; color:#ddd; border:1px solid #383838;"
            " border-radius:4px; padding:2px 6px; font-size:12px; }"
            "QComboBox::drop-down { border:none; }"
            "QComboBox QAbstractItemView { background:#252525; color:#ddd;"
            " selection-background-color:#1976D2; }"
        )
        _LBL = "color:#888; font-size:11px;"

        bar = QWidget()
        bar.setStyleSheet("background: #161616;")
        root_v = QVBoxLayout(bar)
        root_v.setContentsMargins(10, 4, 10, 4)
        root_v.setSpacing(4)

        # ── Row 1: AF | Res | Rotate ──────────────────────────────────
        row1 = QHBoxLayout()
        row1.setSpacing(6)

        af_lbl = QLabel("AF")
        af_lbl.setStyleSheet(_LBL)

        self._af_combo = QComboBox()
        self._af_combo.setStyleSheet(_COMBO)
        self._af_combo.addItems(AF_MODES)
        self._af_combo.setCurrentText(DEFAULT_AF)
        self._af_combo.setEnabled(False)
        self._af_combo.currentTextChanged.connect(self._controller.apply_af_mode)

        res_lbl = QLabel("Res")
        res_lbl.setStyleSheet(_LBL)

        self._res_combo = QComboBox()
        self._res_combo.setStyleSheet(_COMBO)
        for label in BAMBOO_RESOLUTIONS:
            self._res_combo.addItem(label)
        self._res_combo.setCurrentText(DEFAULT_RES)
        self._res_combo.setEnabled(False)
        self._res_combo.currentTextChanged.connect(self._on_res_changed)
        self._controller._current_resolution = BAMBOO_RESOLUTIONS[DEFAULT_RES]

        self._rotate_btn = QPushButton(f"⟳  {ROTATION_LABELS[0]}")
        self._rotate_btn.setFixedHeight(32)
        self._rotate_btn.setFixedWidth(70)
        self._rotate_btn.setEnabled(False)
        self._rotate_btn.setStyleSheet(
            "QPushButton { background:#1e2d1e; color:#81c784;"
            " border:1px solid #2e4d2e; border-radius:5px;"
            " font-size:12px; font-weight:600; }"
            "QPushButton:disabled { background:#1a1a1a; color:#555; border-color:#333; }"
            "QPushButton:pressed  { background:#0d1f0d; }"
        )
        self._rotate_btn.clicked.connect(self._on_rotate_clicked)
        self._rot_thread = None
        self._rot_worker = None

        row1.addWidget(af_lbl)
        row1.addWidget(self._af_combo, stretch=1)
        row1.addSpacing(4)
        row1.addWidget(res_lbl)
        row1.addWidget(self._res_combo, stretch=2)
        row1.addSpacing(4)
        row1.addWidget(self._rotate_btn)

        # ── Row 2: EV slider ──────────────────────────────────────────
        row2 = QHBoxLayout()
        row2.setSpacing(6)

        ev_lbl = QLabel("EV")
        ev_lbl.setStyleSheet(_LBL)

        self._ev_slider = QSlider(Qt.Horizontal)
        self._ev_slider.setRange(-16, 16)
        self._ev_slider.setValue(0)
        self._ev_slider.setEnabled(False)
        self._ev_slider.setStyleSheet(
            "QSlider::groove:horizontal { height:4px; background:#333; border-radius:2px; }"
            "QSlider::handle:horizontal { background:#1976D2; width:18px; height:18px;"
            " margin:-7px 0; border-radius:9px; }"
            "QSlider::sub-page:horizontal { background:#1976D2; border-radius:2px; }"
        )
        self._ev_lbl = QLabel(" 0.0")
        self._ev_lbl.setFixedWidth(34)
        self._ev_lbl.setStyleSheet("color:#aaa; font-size:12px;")
        self._ev_slider.valueChanged.connect(self._on_ev_changed)

        row2.addWidget(ev_lbl)
        row2.addWidget(self._ev_slider, stretch=1)
        row2.addWidget(self._ev_lbl)

        root_v.addLayout(row1)
        root_v.addLayout(row2)
        return bar

    def _build_result_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedHeight(68)
        panel.setStyleSheet("background: #161616; border-top: 1px solid #252525;")
        panel.hide()

        h = QHBoxLayout(panel)
        h.setContentsMargins(16, 8, 12, 8)
        h.setSpacing(10)

        text_v = QVBoxLayout()
        text_v.setSpacing(2)

        self._live_name = QLabel("Analyzing…")
        self._live_name.setStyleSheet(
            "color: #e0e0e0; font-size: 15px; font-style: italic;"
        )
        text_v.addStretch()
        text_v.addWidget(self._live_name)
        text_v.addStretch()
        h.addLayout(text_v, stretch=1)

        self._photo_count_badge = QLabel("1 image")
        self._photo_count_badge.setAlignment(Qt.AlignCenter)
        self._photo_count_badge.setStyleSheet(
            "background: #1e3a1e; color: #81c784; border-radius: 10px;"
            " padding: 4px 10px; font-size: 11px; font-weight: 700;"
        )
        h.addWidget(self._photo_count_badge)

        return panel

    def _build_session_btns(self) -> QWidget:
        w = QWidget()
        w.setFixedHeight(64)
        w.setStyleSheet("background: #0e0e0e;")
        w.hide()

        h = QHBoxLayout(w)
        h.setContentsMargins(8, 6, 8, 6)
        h.setSpacing(8)

        self._cancel_btn = QPushButton("✕ Cancel")
        self._cancel_btn.setFixedHeight(52)
        self._cancel_btn.setStyleSheet(
            "QPushButton { background: #1e1010; color: #ef9a9a;"
            " border: 1px solid #3a1c1c; border-radius: 4px;"
            " font-size: 13px; font-weight: 600; }"
            "QPushButton:pressed { background: #2e1515; }"
        )
        self._cancel_btn.clicked.connect(self._on_cancel_session)

        self._add_photo_btn = QPushButton("+ Add Photo")
        self._add_photo_btn.setFixedHeight(52)
        self._add_photo_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " border: none; border-radius: 4px;"
            " font-size: 14px; font-weight: 600; }"
            "QPushButton:pressed  { background: #0D47A1; }"
            "QPushButton:disabled { background: #1a2030; color: #555; }"
        )
        self._add_photo_btn.clicked.connect(self._on_add_photo)

        self._view_results_btn = QPushButton("✓ View Results")
        self._view_results_btn.setFixedHeight(52)
        self._view_results_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            " border: none; border-radius: 4px;"
            " font-size: 14px; font-weight: 700; }"
            "QPushButton:pressed  { background: #1b5e20; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
        )
        self._view_results_btn.clicked.connect(self._on_view_results)

        h.addWidget(self._cancel_btn,      stretch=2)
        h.addWidget(self._add_photo_btn,   stretch=3)
        h.addWidget(self._view_results_btn, stretch=3)

        return w

    def _build_thumb_strip(self) -> QWidget:
        outer = QWidget()
        outer.setFixedHeight(96)
        outer.setStyleSheet(
            "background: #0a0a0a; border-top: 1px solid #1e1e1e;"
        )
        outer.hide()

        v = QVBoxLayout(outer)
        v.setContentsMargins(8, 8, 8, 8)
        v.setSpacing(0)

        scroll = QScrollArea()
        scroll.setFixedHeight(80)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("background: transparent; border: none;")

        container = QWidget()
        container.setStyleSheet("background: transparent;")
        self._thumb_strip_layout = QHBoxLayout(container)
        self._thumb_strip_layout.setContentsMargins(0, 0, 0, 0)
        self._thumb_strip_layout.setSpacing(6)
        self._thumb_strip_layout.setSizeConstraint(QHBoxLayout.SetFixedSize)

        scroll.setWidget(container)
        scroll.setWidgetResizable(False)
        QScroller.grabGesture(scroll.viewport(), QScroller.TouchGesture)
        self._thumb_scroll = scroll

        v.addWidget(scroll)
        return outer

    def _add_session_thumbnail(self, path: str, index: int):
        THUMB_W, THUMB_H = 60, 80

        lbl = _ThumbLabel(index)
        lbl.setFixedSize(THUMB_W, THUMB_H)
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet(
            "border: 1px solid #2a2a2a; border-radius: 4px; background: #111;"
        )
        lbl.tapped.connect(self._on_thumb_tapped)

        px = QPixmap(path)
        if not px.isNull():
            lbl.setPixmap(
                px.scaled(THUMB_W, THUMB_H,
                          Qt.KeepAspectRatio, Qt.SmoothTransformation)
            )
        else:
            lbl.setText("?")

        self._thumb_strip_layout.addWidget(lbl)

        # Scroll to show the newly added (rightmost) thumbnail
        QTimer.singleShot(
            50,
            lambda: self._thumb_scroll.horizontalScrollBar().setValue(
                self._thumb_scroll.horizontalScrollBar().maximum()
            ),
        )

    def _clear_thumb_strip(self):
        while self._thumb_strip_layout.count():
            item = self._thumb_strip_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _on_thumb_tapped(self, index: int):
        self._preview_overlay.setGeometry(self.rect())
        self._preview_overlay.show_images(self._query_paths, index)

    def on_camera_ready(self):
        self._af_combo.setEnabled(True)
        self._res_combo.setEnabled(True)
        self._ev_slider.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._controller.apply_af_mode(DEFAULT_AF)

    def insert_viewfinder(self, picam2):
        if self._vf_placeholder is not None:
            self._vf_placeholder.deleteLater()
            self._vf_placeholder = None

        self._preview = RotatedPreview(picam2, self._controller.get_rotation)
        self._vf_layout.addWidget(self._preview)

    def shutdown(self):
        self._meta_timer.stop()
        if getattr(self, "_preview", None) is not None:
            self._preview.stop()
        for attr in ("_cap_thread", "_id_thread", "_rot_thread"):
            t = getattr(self, attr, None)
            if t and t.isRunning():
                t.quit()
                t.wait(2000)

    def _on_res_changed(self, label: str):
        self._controller._current_resolution = BAMBOO_RESOLUTIONS[label]

    def _on_ev_changed(self, value: int):
        self._ev_lbl.setText(f"{value / 2.0:+.1f}")
        self._controller.apply_ev(value)

    def _on_rotate_clicked(self):
        if self._busy or self._controller.is_busy:
            return
        new_deg = self._controller.next_rotation()
        self._rotate_btn.setText(f"⟳  {ROTATION_LABELS[new_deg]}")
        self._identify_btn.setEnabled(False)
        self._rotate_btn.setEnabled(False)
        self._status.setText(f"Rotating to {new_deg}°…")

        self._rot_worker = RotateWorker(self._controller.get_picamera2(), new_deg)
        self._rot_thread = QThread()
        self._rot_worker.moveToThread(self._rot_thread)
        self._rot_thread.started.connect(self._rot_worker.run)
        self._rot_worker.finished.connect(lambda: self._on_rotate_done(new_deg))
        self._rot_worker.finished.connect(self._rot_thread.quit)
        self._rot_worker.error.connect(self._on_rotate_error)
        self._rot_worker.error.connect(self._rot_thread.quit)
        self._rot_thread.finished.connect(self._rot_thread.deleteLater)
        self._rot_thread.start()

    def _on_rotate_done(self, degrees: int):
        self._identify_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._controller.apply_af_mode(self._af_combo.currentText())
        self._status.setText(f"Rotated to {degrees}° — Ready")

    def _on_rotate_error(self, msg: str):
        self._identify_btn.setEnabled(True)
        self._rotate_btn.setEnabled(True)
        self._status.setText(f"Rotation error: {msg}")

    def _on_identify(self):
        if self._busy or self._controller.is_busy:
            return
        # Reset any leftover state before starting fresh.
        self._query_paths      = []
        self._query_embeddings = []
        self._current_results  = []
        self._capture()

    def _on_add_photo(self):
        if self._busy or self._controller.is_busy:
            return
        self._add_photo_btn.setEnabled(False)
        self._view_results_btn.setEnabled(False)
        self._capture()

    def _capture(self):
        self._busy = True
        self._identify_btn.setEnabled(False)
        self._status.setText("Capturing image…")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath  = CAPTURE_DIR / f"identify_{timestamp}.jpg"

        from camera_app import PhotoCaptureWorker
        self._cap_worker = PhotoCaptureWorker(
            self._controller.get_picamera2(),
            filepath,
            self._controller.get_resolution(),
            self._controller.get_rotation(),
        )
        self._cap_thread = QThread()
        self._cap_worker.moveToThread(self._cap_thread)
        self._cap_thread.started.connect(self._cap_worker.run)
        self._cap_worker.finished.connect(self._on_captured)
        self._cap_worker.finished.connect(self._cap_thread.quit)
        self._cap_worker.error.connect(self._on_capture_error)
        self._cap_worker.error.connect(self._cap_thread.quit)
        self._cap_thread.finished.connect(self._cap_thread.deleteLater)
        self._cap_thread.start()

    def _on_captured(self, filepath: str):
        self._controller.is_busy = False
        self._status.setText("Analyzing…")

        all_paths  = self._query_paths + [filepath]
        prototypes = self._db.get_all_prototypes()

        self._id_worker = _MultiIdentifyWorker(
            new_path    = filepath,
            cached_embs = self._query_embeddings,
            all_paths   = all_paths,
            model       = self._model,
            prototypes  = prototypes,
        )
        self._id_thread = QThread()
        self._id_worker.moveToThread(self._id_thread)
        self._id_thread.started.connect(self._id_worker.run)
        self._id_worker.finished.connect(self._on_identified)
        self._id_worker.finished.connect(self._id_thread.quit)
        self._id_worker.error.connect(self._on_id_error)
        self._id_worker.error.connect(self._id_thread.quit)
        self._id_thread.finished.connect(self._id_thread.deleteLater)
        self._id_thread.start()

    def _on_identified(self, all_paths: list, new_emb, results: list):
        self._busy            = False
        self._query_paths     = all_paths
        self._query_embeddings.append(new_emb)
        self._current_results = results

        self._identify_btn.setEnabled(True)
        self._status.setText("Ready")

        # Generate a session ID on the very first capture of a new session.
        if not self._session_active:
            self._session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Log after every capture so confidence evolution is recorded.
        log_session(
            image_paths=self._query_paths,
            results=self._current_results,
            db=self._db,
            session_id=self._session_id,
            capture_index=len(self._query_paths),
        )

        if not self._session_active:
            self._start_session()
        else:
            self._refresh_session()

    def _on_capture_error(self, msg: str):
        self._busy = False
        self._controller.is_busy = False
        self._identify_btn.setEnabled(True)
        if self._session_active:
            self._add_photo_btn.setEnabled(True)
            self._view_results_btn.setEnabled(True)
        self._status.setText(f"Capture error: {msg}")

    def _on_id_error(self, msg: str):
        self._busy = False
        self._identify_btn.setEnabled(True)
        if self._session_active:
            self._add_photo_btn.setEnabled(True)
            self._view_results_btn.setEnabled(True)
        self._status.setText(f"ID error: {msg}")

    def _start_session(self):
        self._session_active = True
        self._clear_thumb_strip()
        self._add_session_thumbnail(self._query_paths[0], 0)
        self._identify_btn.hide()
        self._result_panel.show()
        self._thumb_strip_widget.show()
        self._session_btns.show()
        self._update_live_result()
        self._add_photo_btn.setEnabled(True)
        self._view_results_btn.setEnabled(True)

    def _refresh_session(self):
        n = len(self._query_paths)
        self._add_session_thumbnail(self._query_paths[-1], n - 1)
        self._update_live_result()
        self._add_photo_btn.setEnabled(True)
        self._view_results_btn.setEnabled(True)

    def _end_session(self):
        self._session_active   = False
        self._session_id       = ""
        self._query_paths      = []
        self._query_embeddings = []
        self._current_results  = []
        self._preview_overlay.hide()
        self._clear_thumb_strip()
        self._result_panel.hide()
        self._thumb_strip_widget.hide()
        self._session_btns.hide()
        self._identify_btn.show()
        self._identify_btn.setEnabled(True)
        self._status.setText("Ready")

    def _on_cancel_session(self):
        self._end_session()

    def _on_view_results(self):
        paths   = list(self._query_paths)
        results = list(self._current_results)
        self._end_session()
        self.identify_done.emit(paths, results)

    _MIN_QUERY_FOR_RESULT = 3

    def _update_live_result(self):
        n     = len(self._query_paths)
        n_str = f"{n} image" if n == 1 else f"{n} images"
        results = self._current_results

        if not results:
            self._live_name.setText("No species registered")
            self._live_name.setStyleSheet("color: #888; font-size: 15px;")
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #252525; color: #666; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            return

        if n < self._MIN_QUERY_FOR_RESULT:
            self._live_name.setText("Collecting…")
            self._live_name.setStyleSheet(
                "color: #888; font-size: 15px; font-style: italic;"
            )
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #252525; color: #666; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            self._add_photo_btn.setText("Add more photo")
            return

        self._add_photo_btn.setText("+ Add Photo")
        sid, conf = results[0]

        if sid == UNIDENTIFIED_ID:
            self._live_name.setText("Cannot identify")
            self._live_name.setStyleSheet(
                "color: #ef9a9a; font-size: 15px; font-style: normal;"
            )
            self._photo_count_badge.setText(n_str)
            self._photo_count_badge.setStyleSheet(
                "background: #2e1010; color: #ef9a9a; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
            return

        pct     = int(conf * 100)
        species = self._db.get_species_by_id(sid)
        name    = (
            species.get("scientific_name", f"Species #{sid}")
            if species else f"Species #{sid}"
        )

        if pct >= 80:
            conf_color   = "#81c784"
            badge_style  = (
                "background: #1e3a1e; color: #81c784; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        elif pct >= 50:
            conf_color  = "#ffcc02"
            badge_style = (
                "background: #2a2010; color: #ffcc02; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        else:
            conf_color  = "#e57373"
            badge_style = (
                "background: #2a1010; color: #e57373; border-radius: 10px;"
                " padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )

        self._live_name.setText(name)
        self._live_name.setStyleSheet(
            "color: #e0e0e0; font-size: 15px; font-style: italic;"
        )
        self._photo_count_badge.setText(n_str)
        self._photo_count_badge.setStyleSheet(badge_style)

    def _update_status(self):
        if self._busy:
            return
        meta = self._controller.get_metadata()
        if not meta:
            return
        iso        = meta.get("ISO", "--")
        shutter_us = meta.get("ExposureTime", 0)
        shutter    = f"1/{int(1e6 / shutter_us)}" if shutter_us > 0 else "--"
        lux        = meta.get("Lux", None)
        lux_str    = f"   Lux: {lux:.0f}" if lux is not None else ""
        self._status.setText(f"ISO: {iso}   Shutter: {shutter}s{lux_str}")
```

# 

**B.7. Result Screen** (`bamboo/screens/result.py`)

```python
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QScroller,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from bamboo.model import UNIDENTIFIED_ID
from bamboo.widgets.species_card import SpeciesCard

class _ClickableLabel(QLabel):
    clicked = pyqtSignal()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

class _FullImageOverlay(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet("background: #000;")
        self.hide()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._img_label = QLabel()
        self._img_label.setAlignment(Qt.AlignCenter)
        self._img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self._img_label, stretch=1)

        hint = QLabel("Tap anywhere to close")
        hint.setAlignment(Qt.AlignCenter)
        hint.setFixedHeight(32)
        hint.setStyleSheet("color: #555; font-size: 11px; background: #000;")
        layout.addWidget(hint)

    def show_image(self, filepath: str):
        self._filepath = filepath
        self._reload()
        self.show()
        self.raise_()

    def _reload(self):
        pixmap = QPixmap(self._filepath)
        if not pixmap.isNull():
            self._img_label.setPixmap(
                pixmap.scaled(
                    self.width() or 480,
                    (self.height() - 32) or 600,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible():
            self._reload()

    def mousePressEvent(self, event):
        self.hide()

class ResultScreen(QWidget):

    go_back     = pyqtSignal()
    go_register = pyqtSignal()

    def __init__(self, db, parent=None):
        super().__init__(parent)
        self._db = db
        self._build_ui()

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

        back_btn = QPushButton("← Back")
        back_btn.setFixedWidth(80)
        back_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #81c784;"
            " border: none; font-size: 14px; }"
            "QPushButton:pressed { color: #4caf50; }"
        )
        back_btn.clicked.connect(self.go_back)

        self._title = QLabel("Identification Result")
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")
        title = self._title

        top_h.addWidget(back_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addSpacing(80)
        root.addWidget(top)

        # ── Thumbnail strip ───────────────────────────────────────────
        info = QWidget()
        self._info_widget = info
        info.setFixedHeight(110)
        info.setStyleSheet("background: #111;")
        info_v = QVBoxLayout(info)
        info_v.setContentsMargins(12, 10, 12, 8)
        info_v.setSpacing(10)

        # Scrollable horizontal thumbnail strip
        strip_container = QWidget()
        strip_container.setStyleSheet("background: transparent;")
        self._thumb_layout = QHBoxLayout(strip_container)
        self._thumb_layout.setContentsMargins(0, 0, 0, 0)
        self._thumb_layout.setSpacing(6)
        self._thumb_layout.setSizeConstraint(QHBoxLayout.SetFixedSize)

        self._thumb_scroll = QScrollArea()
        self._thumb_scroll.setFixedHeight(88)
        self._thumb_scroll.setWidget(strip_container)
        self._thumb_scroll.setWidgetResizable(False)
        self._thumb_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._thumb_scroll.setFrameShape(QFrame.NoFrame)
        self._thumb_scroll.setStyleSheet("background: transparent; border: none;")
        QScroller.grabGesture(
            self._thumb_scroll.viewport(), QScroller.TouchGesture
        )
        info_v.addWidget(self._thumb_scroll)

        root.addWidget(info)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        root.addWidget(sep)

        # ── Species profile card ──────────────────────────────────────
        self._card = SpeciesCard()
        root.addWidget(self._card, stretch=1)

        # ── Register button ───────────────────────────────────────────
        self._reg_btn = QPushButton("Register as New Species")
        self._reg_btn.setFixedHeight(56)
        self._reg_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 15px; font-weight: 600; border: none; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        self._reg_btn.clicked.connect(self.go_register)
        root.addWidget(self._reg_btn)

        # Full-image overlay — parented to self so it covers the whole screen
        self._overlay = _FullImageOverlay(self)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._overlay.setGeometry(self.rect())

    # ------------------------------------------------------------------

    def load_result(self, image_paths: list, results: list):
        self._title.setText("Identification Result")
        self._show_identify_ui(True)

        while self._thumb_layout.count():
            item = self._thumb_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        THUMB_W, THUMB_H = 62, 82
        image_paths = image_paths if isinstance(image_paths, list) else [image_paths]

        for path in image_paths:
            lbl = _ClickableLabel()
            lbl.setFixedSize(THUMB_W, THUMB_H)
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(
                "border: 1px solid #444; border-radius: 3px; background: #000;"
            )
            lbl.setCursor(Qt.PointingHandCursor)
            px = QPixmap(path)
            if not px.isNull():
                lbl.setPixmap(
                    px.scaled(THUMB_W, THUMB_H, Qt.KeepAspectRatio, Qt.SmoothTransformation)
                )
            else:
                lbl.setText("?")
            # Each thumbnail shows its own image in the overlay
            lbl.clicked.connect(lambda p=path: self._on_thumb_clicked(p))
            self._thumb_layout.addWidget(lbl)

        # Scroll to the rightmost (latest) thumbnail
        QTimer.singleShot(
            50,
            lambda: self._thumb_scroll.horizontalScrollBar().setValue(
                self._thumb_scroll.horizontalScrollBar().maximum()
            ),
        )

        # ── Species card ──────────────────────────────────────────────────
        if not results:
            self._card.clear()
            return

        species_id, _ = results[0]

        if species_id == UNIDENTIFIED_ID:
            self._card.clear()
            return

        species = self._db.get_species_by_id(species_id)
        if species:
            self._card.set_species(species)
        else:
            self._card.clear()

    def _on_thumb_clicked(self, path: str):
        self._overlay.setGeometry(self.rect())
        self._overlay.show_image(path)

    def show_profile(self, species_id: int):
        self._title.setText("Species Profile")
        self._show_identify_ui(False)   # hides _info_widget (thumbnail strip + confidence)
        self._card.clear()

        species = self._db.get_species_by_id(species_id)
        if species:
            self._card.set_species(species)

    def _show_identify_ui(self, visible: bool):
        self._info_widget.setVisible(visible)
        self._reg_btn.setVisible(visible)
```

# 

**B.8. Species List Screen** (`bamboo/screens/species_list.py`)

```python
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
```

# 

**B.9. Register Screen** (`bamboo/screens/register.py`)

```python
import shutil
from datetime import datetime
from pathlib import Path

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from bamboo.widgets.drawer import MODE_BAMBOID, install_drawer, reflow_drawer

CAPTURE_DIR = Path.home() / "Pictures" / "bamboid"
CAPTURE_DIR.mkdir(parents=True, exist_ok=True)

_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "species"

_INPUT_SS = (
    "QLineEdit, QTextEdit {"
    "  background: #1c1c1c; color: #ddd;"
    "  border: 1px solid #333; border-radius: 4px;"
    "  padding: 8px; font-size: 13px;"
    "}"
    "QLineEdit:focus, QTextEdit:focus { border-color: #1976D2; }"
)
_LABEL_SS = "color: #888; font-size: 11px; font-weight: 700; letter-spacing: 1px;"

def _label(text: str) -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(_LABEL_SS)
    return lbl

class _SaveWorker(QObject):
    finished = pyqtSignal(int)   # species_id
    error    = pyqtSignal(str)

    def __init__(self, db, model, fields: tuple, image_paths: list):
        super().__init__()
        self._db     = db
        self._model  = model
        self._fields = fields        # (sci, com, origin, desc, uses, prop)
        self._images = image_paths

    @pyqtSlot()
    def run(self):
        try:
            scientific_name = self._fields[0]
            species_id = self._db.add_species(*self._fields)

            dest_dir = _DATA_DIR / scientific_name.replace(" ", "_")
            dest_dir.mkdir(parents=True, exist_ok=True)

            dest_paths = []
            for i, src in enumerate(self._images):
                ext  = Path(src).suffix or ".jpg"
                dest = dest_dir / f"support_{i + 1:03d}{ext}"
                shutil.copy2(src, dest)
                self._db.add_species_image(species_id, str(dest), is_support=True)
                dest_paths.append(str(dest))

            prototype = self._model.compute_prototype(dest_paths)
            self._db.save_prototype(species_id, prototype)

            self.finished.emit(species_id)
        except Exception as exc:
            self.error.emit(str(exc))

class RegisterScreen(QWidget):

    go_back       = pyqtSignal()
    go_species    = pyqtSignal()   # navigate to species list after successful save
    nav_requested = pyqtSignal(str)
    mode_changed  = pyqtSignal(str)

    def __init__(self, controller, model, db, parent=None):
        super().__init__(parent)
        self._controller  = controller
        self._model       = model
        self._db          = db
        self._captured: list[str] = []
        self._save_worker = None
        self._save_thread = None
        self._cap_worker  = None
        self._cap_thread  = None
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
        outer = QVBoxLayout(self)
        outer.setSpacing(0)
        outer.setContentsMargins(0, 0, 0, 0)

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

        title = QLabel("Register New Species")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet("color: #e8e8e8; font-size: 15px; font-weight: 600;")

        back_btn = QPushButton("← Back")
        back_btn.setFixedWidth(72)
        back_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #81c784;"
            " border: none; font-size: 14px; }"
            "QPushButton:pressed { color: #4caf50; }"
        )
        back_btn.clicked.connect(self.go_back)

        top_h.addWidget(burger_btn)
        top_h.addWidget(title, stretch=1)
        top_h.addWidget(back_btn)
        outer.addWidget(top)

        # ── Scrollable form ───────────────────────────────────────────
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: #111;")
        from PyQt5.QtWidgets import QScroller
        QScroller.grabGesture(scroll.viewport(), QScroller.TouchGesture)

        form_w = QWidget()
        form_w.setStyleSheet("background: #111;")
        form = QVBoxLayout(form_w)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(14)

        def section(lbl_text, widget):
            box = QVBoxLayout()
            box.setSpacing(4)
            box.addWidget(_label(lbl_text))
            box.addWidget(widget)
            return box

        self._sci  = QLineEdit(); self._sci.setPlaceholderText("e.g. Bambusa vulgaris")
        self._com  = QLineEdit(); self._com.setPlaceholderText("e.g. Kawayan tinik")
        self._ori  = QLineEdit(); self._ori.setPlaceholderText("e.g. Southeast Asia, Philippines")
        self._desc = QTextEdit(); self._desc.setFixedHeight(88); self._desc.setPlaceholderText("Brief description…")
        self._uses = QTextEdit(); self._uses.setFixedHeight(88); self._uses.setPlaceholderText("Known / common uses…")
        self._prop = QTextEdit(); self._prop.setFixedHeight(88); self._prop.setPlaceholderText("Propagation methods…")

        for w in (self._sci, self._com, self._ori, self._desc, self._uses, self._prop):
            w.setStyleSheet(_INPUT_SS)
        for w in (self._sci, self._com, self._ori):
            w.textChanged.connect(self._refresh_save_btn)
        for w in (self._desc, self._uses, self._prop):
            w.textChanged.connect(self._refresh_save_btn)

        form.addLayout(section("SCIENTIFIC NAME *", self._sci))
        form.addLayout(section("COMMON NAME", self._com))
        form.addLayout(section("ORIGIN & DISTRIBUTION", self._ori))
        form.addLayout(section("DESCRIPTION", self._desc))
        form.addLayout(section("KNOWN / COMMON USES", self._uses))
        form.addLayout(section("PROPAGATION METHODS", self._prop))

        # Separator
        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setStyleSheet("color:#2a2a2a;")
        form.addWidget(sep)

        # Minimum image spinner
        min_row = QHBoxLayout()
        min_row.addWidget(_label("MINIMUM SUPPORT IMAGES"))
        min_row.addStretch()
        self._min_spin = QSpinBox()
        self._min_spin.setRange(1, 20)
        self._min_spin.setValue(5)
        self._min_spin.setFixedWidth(72)
        self._min_spin.setStyleSheet(
            "QSpinBox { background: #1c1c1c; color: #ddd; border: 1px solid #333;"
            " border-radius: 4px; padding: 4px 8px; font-size: 13px; }"
        )
        self._min_spin.valueChanged.connect(self._refresh_save_btn)
        self._min_spin.valueChanged.connect(self._update_count_label)
        min_row.addWidget(self._min_spin)
        form.addLayout(min_row)

        # Image count label
        self._count_lbl = QLabel("0 / 5 images captured")
        self._count_lbl.setStyleSheet("color: #aaa; font-size: 13px;")
        form.addWidget(self._count_lbl)

        # Capture button
        cap_btn = QPushButton("+ Capture Support Image")
        cap_btn.setFixedHeight(48)
        cap_btn.setStyleSheet(
            "QPushButton { background: #1565C0; color: white;"
            " font-size: 14px; font-weight: 600; border: none; border-radius: 4px; }"
            "QPushButton:pressed { background: #0D47A1; }"
        )
        cap_btn.clicked.connect(self._on_capture)
        form.addWidget(cap_btn)

        # Thumbnail strip
        self._thumb_row = QHBoxLayout()
        self._thumb_row.setSpacing(6)
        self._thumb_row.setAlignment(Qt.AlignLeft)
        form.addLayout(self._thumb_row)
        form.addStretch()

        scroll.setWidget(form_w)
        outer.addWidget(scroll, stretch=1)

        # ── Save button ───────────────────────────────────────────────
        self._save_btn = QPushButton("Save Species")
        self._save_btn.setFixedHeight(64)
        self._save_btn.setEnabled(False)
        self._save_btn.setStyleSheet(
            "QPushButton { background: #2e7d32; color: white;"
            " font-size: 17px; font-weight: 700; border: none; }"
            "QPushButton:disabled { background: #1a2a1a; color: #555; }"
            "QPushButton:pressed  { background: #1b5e20; }"
        )
        self._save_btn.clicked.connect(self._on_save)
        outer.addWidget(self._save_btn)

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
        if key == "register":
            pass                          # already here
        elif key == "species":
            self.go_species.emit()        # reuse existing signal
        else:
            self.nav_requested.emit(key)  # "identify" → MainWindow

    def _on_drawer_mode(self, mode: str):
        self._close_drawer()
        self.mode_changed.emit(mode)

    def sync_mode(self, mode: str):
        self._drawer.set_mode(mode)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        reflow_drawer(self, self._drawer, self._backdrop)

    def reset(self):
        for w in (self._sci, self._com, self._ori):
            w.clear()
        for w in (self._desc, self._uses, self._prop):
            w.clear()
        self._min_spin.setValue(5)
        self._captured.clear()
        while self._thumb_row.count():
            item = self._thumb_row.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self._update_count_label()
        self._refresh_save_btn()

    def _on_capture(self):
        if self._controller.is_busy:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        filepath  = CAPTURE_DIR / f"support_{timestamp}.jpg"

        self._controller.is_busy = True
        from camera_app import PhotoCaptureWorker
        self._cap_worker = PhotoCaptureWorker(
            self._controller.get_picamera2(),
            filepath,
            self._controller.get_resolution(),
            self._controller.get_rotation(),
        )
        self._cap_thread = QThread()
        self._cap_worker.moveToThread(self._cap_thread)
        self._cap_thread.started.connect(self._cap_worker.run)
        self._cap_worker.finished.connect(self._on_image_captured)
        self._cap_worker.finished.connect(self._cap_thread.quit)
        self._cap_worker.error.connect(self._on_cap_error)
        self._cap_worker.error.connect(self._cap_thread.quit)
        self._cap_thread.finished.connect(self._cap_thread.deleteLater)
        self._cap_thread.start()

    def _on_image_captured(self, filepath: str):
        self._controller.is_busy = False
        self._captured.append(filepath)
        self._add_thumbnail(filepath)
        self._update_count_label()
        self._refresh_save_btn()

    def _on_cap_error(self, msg: str):
        self._controller.is_busy = False
        QMessageBox.warning(self, "Capture Error", msg)

    def _add_thumbnail(self, filepath: str):
        pixmap = QPixmap(filepath)
        if pixmap.isNull():
            return
        pixmap = pixmap.scaled(80, 60, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        lbl = QLabel()
        lbl.setPixmap(pixmap)
        lbl.setFixedSize(80, 60)
        lbl.setStyleSheet("border: 1px solid #333; border-radius: 3px;")
        self._thumb_row.addWidget(lbl)

    def _on_save(self):
        fields = (
            self._sci.text().strip(),
            self._com.text().strip(),
            self._ori.text().strip(),
            self._desc.toPlainText().strip(),
            self._uses.toPlainText().strip(),
            self._prop.toPlainText().strip(),
        )
        self._save_btn.setEnabled(False)
        self._save_btn.setText("Saving…")

        self._save_worker = _SaveWorker(
            self._db, self._model, fields, list(self._captured)
        )
        self._save_thread = QThread()
        self._save_worker.moveToThread(self._save_thread)
        self._save_thread.started.connect(self._save_worker.run)
        self._save_worker.finished.connect(self._on_saved)
        self._save_worker.finished.connect(self._save_thread.quit)
        self._save_worker.error.connect(self._on_save_error)
        self._save_worker.error.connect(self._save_thread.quit)
        self._save_thread.finished.connect(self._save_thread.deleteLater)
        self._save_thread.start()

    def _on_saved(self, _species_id: int):
        self._save_btn.setText("Save Species")
        QMessageBox.information(self, "Saved", "Species registered successfully.")
        self.reset()
        self.go_species.emit()

    def _on_save_error(self, msg: str):
        self._save_btn.setText("Save Species")
        self._save_btn.setEnabled(True)
        QMessageBox.critical(self, "Save Error", msg)

    def _update_count_label(self):
        required = self._min_spin.value()
        captured = len(self._captured)
        self._count_lbl.setText(f"{captured} / {required} images captured")
        color = "#81c784" if captured >= required else "#aaa"
        self._count_lbl.setStyleSheet(f"color: {color}; font-size: 13px;")

    def _refresh_save_btn(self):
        has_name   = bool(self._sci.text().strip())
        has_images = len(self._captured) >= self._min_spin.value()
        self._save_btn.setEnabled(has_name and has_images)
```

# 

**B.10. Sync Screen** (`bamboo/screens/sync.py`)

```python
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
```

# 

**B.11. Navigation Bar Widget** (`bamboo/widgets/nav_bar.py`)

```python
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
```

# 

**B.12. Species Card Widget** (`bamboo/widgets/species_card.py`)

```python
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
```

# 

**B.13. Side Drawer Widget** (`bamboo/widgets/drawer.py`)

```python
from PyQt5.QtCore import (
    QEasingCurve, QPropertyAnimation, QRect, Qt, pyqtSignal,
)
from PyQt5.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
    QWidget,
)

DRAWER_WIDTH = 260
DRAWER_ANIM_MS = 220

MODE_BAMBOID = "bamboid"
MODE_COLLECT = "collect"

_MODES = [
    (MODE_BAMBOID, "BamboID"),
    (MODE_COLLECT, "Data Collection"),
]

class _Backdrop(QWidget):
    clicked = pyqtSignal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setStyleSheet("background: rgba(0, 0, 0, 140);")
        self.hide()

    def mousePressEvent(self, _event):
        self.clicked.emit()

class Drawer(QFrame):
    item_clicked  = pyqtSignal(str)
    mode_changed  = pyqtSignal(str)

    def __init__(self, parent, current_mode: str = MODE_BAMBOID):
        super().__init__(parent)
        self.setStyleSheet(
            "Drawer { background: #1a1a1a; border-right: 1px solid #2a2a2a; }"
        )
        self.setFixedWidth(DRAWER_WIDTH)
        self.hide()

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Header
        header = QWidget()
        header.setFixedHeight(64)
        header.setStyleSheet("background: #141414;")
        h = QHBoxLayout(header)
        h.setContentsMargins(16, 0, 16, 0)
        title = QLabel("BamboID")
        title.setStyleSheet("color: #81c784; font-size: 16px; font-weight: 700;")
        h.addWidget(title)
        h.addStretch(1)
        outer.addWidget(header)

        # Mode selector
        mode_wrap = QWidget()
        mw = QVBoxLayout(mode_wrap)
        mw.setContentsMargins(16, 12, 16, 12)
        mw.setSpacing(4)
        mode_lbl = QLabel("Mode")
        mode_lbl.setStyleSheet("color: #888; font-size: 11px;")
        self._mode_combo = QComboBox()
        self._mode_combo.setStyleSheet(
            "QComboBox { background:#252525; color:#e0e0e0;"
            " border:1px solid #383838; border-radius:4px;"
            " padding:6px 8px; font-size:14px; }"
            "QComboBox::drop-down { border:none; }"
            "QComboBox QAbstractItemView { background:#252525; color:#e0e0e0;"
            " selection-background-color:#2e7d32; }"
        )
        for key, label in _MODES:
            self._mode_combo.addItem(label, key)
        # Set current without firing the signal yet
        idx = next((i for i, (k, _) in enumerate(_MODES) if k == current_mode), 0)
        self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_index)
        mw.addWidget(mode_lbl)
        mw.addWidget(self._mode_combo)
        outer.addWidget(mode_wrap)

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a;")
        outer.addWidget(sep)

        # Content area (callers populate this)
        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 8, 0, 8)
        self.content_layout.setSpacing(0)
        outer.addLayout(self.content_layout)
        outer.addStretch(1)

        self._anim = QPropertyAnimation(self, b"geometry")
        self._anim.setDuration(DRAWER_ANIM_MS)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

    # ----- public API ---------------------------------------------------

    def add_nav_item(self, key: str, label: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setFixedHeight(52)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background: transparent; color: #e0e0e0;"
            " border: none; text-align: left; padding-left: 22px;"
            " font-size: 15px; }"
            "QPushButton:hover  { background: #232323; }"
            "QPushButton:pressed { background: #2e7d32; color: white; }"
        )
        btn.clicked.connect(lambda _=False, k=key: self.item_clicked.emit(k))
        self.content_layout.addWidget(btn)
        return btn

    def add_separator(self):
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #2a2a2a; margin: 8px 16px;")
        self.content_layout.addWidget(sep)

    def set_mode(self, mode: str):
        idx = next((i for i, (k, _) in enumerate(_MODES) if k == mode), 0)
        self._mode_combo.blockSignals(True)
        self._mode_combo.setCurrentIndex(idx)
        self._mode_combo.blockSignals(False)

    # ----- animation ----------------------------------------------------

    def slide_in(self):
        h = self.parent().height()
        self.setGeometry(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h)
        self.show()
        self.raise_()
        self._anim.stop()
        try:
            self._anim.finished.disconnect()
        except TypeError:
            pass
        self._anim.setStartValue(QRect(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h))
        self._anim.setEndValue(QRect(0, 0, DRAWER_WIDTH, h))
        self._anim.start()

    def slide_out(self):
        h = self.parent().height()
        self._anim.stop()
        try:
            self._anim.finished.disconnect()
        except TypeError:
            pass
        self._anim.setStartValue(self.geometry())
        self._anim.setEndValue(QRect(-DRAWER_WIDTH, 0, DRAWER_WIDTH, h))
        self._anim.finished.connect(self.hide)
        self._anim.start()

    def _on_mode_index(self, idx: int):
        key = self._mode_combo.itemData(idx)
        self.mode_changed.emit(key)

def install_drawer(screen: QWidget, current_mode: str = MODE_BAMBOID):
    backdrop = _Backdrop(screen)
    drawer = Drawer(screen, current_mode=current_mode)
    backdrop.clicked.connect(lambda: (backdrop.hide(), drawer.slide_out()))
    return drawer, backdrop

def reflow_drawer(screen: QWidget, drawer: Drawer, backdrop: _Backdrop):
    if backdrop.isVisible():
        backdrop.setGeometry(0, 0, screen.width(), screen.height())
    if drawer.isVisible():
        drawer.setGeometry(0, 0, DRAWER_WIDTH, screen.height())
```

# 

