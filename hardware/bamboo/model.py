"""
DINOv3 ViT-S+/16 + per-query Linear Probe classifier for BamboID.

Backbone : DINOv3 ViT-S+/16 (Facebook Research, self-supervised, pretrained)
             • 384-dim CLS-token output, 4 register tokens
             • Loaded from HuggingFace: facebook/dinov3-vits16-pretrain-lvd1689m
             • Fully frozen during all inference; never fine-tuned in the field
Classifier: Per-query Linear Probe  (Tian et al., ECCV 2020)
             • A fresh linear head is trained from scratch on every identify()
               call, using all stored support embeddings as the support set.
             • Hyper-params match the canonical research config (Phase 1 Step D):
               n_steps=100, lr=0.01, wd=1e-3, Adam.

Public API:
    encode(image_path)                          → np.ndarray  (384,)   unit-norm
    compute_prototype(support_paths)            → np.ndarray  (n, 384) unit-norm rows
    identify(query_path, prototypes)            → list[(species_id, confidence)] desc
    identify_from_embeddings(q_embs, prototypes) → list[(species_id, confidence)] desc

``identify_from_embeddings`` is the research-faithful multi-image flow: it averages
the per-image embeddings (mirrors ``bamboo-fsl/src/models/linear_probe.py``'s
``predict_aggregated``), L2-renormalises, then runs ONE linear-probe forward +
softmax — instead of classifying each query and averaging the softmax outputs.
HomeScreen feeds cached per-image embeddings so the DINO backbone is invoked
exactly once per "Add Photo" tap.

Open-set reject gate (FSOSR)
----------------------------
Both identify methods return ``(UNIDENTIFIED_ID, top_confidence)`` as the first
result when the top match is too uncertain to trust — so an unregistered species
is reported as "Cannot identify" rather than forced into the nearest class. The
decision uses MSP (``1 - max softmax``) against a threshold ``tau`` calibrated to
a configurable false-reject budget (default 5%) on the device's own support
images, recalibrated whenever a species is registered/removed. See
``_compute_ood_tau``; toggle/tune via ``set_ood_enabled`` / ``set_ood_budget``.

DB compatibility
-----------------
compute_prototype() stores an (n_support × 384) matrix so the LP head gets
proper k-shot training data.  Legacy 1-D entries are handled gracefully as
1-shot support examples, but a dimension mismatch will raise RuntimeError with
a clear message — just clear the DB and re-register species to fix it.

Offline deployment on Raspberry Pi
------------------------------------
DINOv3 weights are fetched from HuggingFace on first run and cached at
~/.cache/huggingface/.  All subsequent runs are fully offline.

Pre-cache once (on Pi with internet, or rsync the HF cache from a dev machine):
    python -c "
    from transformers import AutoModel
    AutoModel.from_pretrained('facebook/dinov3-vits16-pretrain-lvd1689m')
    print('Done')
    "

For a fully hub-free deployment, save the model to a local directory:
    # On any machine with internet:
    from transformers import AutoModel
    m = AutoModel.from_pretrained('facebook/dinov3-vits16-pretrain-lvd1689m')
    m.save_pretrained('/path/to/dinov3_vits16_local')

    # Then pass that directory to DinoLinearProbeModel(model_path=...).

Dependencies
-------------
    pip install torch torchvision pillow transformers
    (torch / torchvision / transformers must be available in the app's venv)
"""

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

# ── Open-set reject gate (FSOSR) ─────────────────────────────────────────────
# A query whose top match is too uncertain is reported as UNIDENTIFIED_ID
# ("Cannot identify") instead of forced into the nearest registered species.
# Score: MSP = 1 - max(softmax)  (higher == more out-of-distribution).
# Threshold tau is calibrated to a target false-reject budget on the device's
# own registered support images, recomputed whenever the registered set changes
# (see _compute_ood_tau).  Research basis: bamboo-fsl/scripts/eval_ood_threshold.py
# (MSP on aggregated multi-shot queries; tau tracks the registered-species count).
#
# Scale caveat: MSP separation was validated up to 13 species. If the registered
# catalog ever exceeds ~20-25 species, re-run eval_ood_threshold.py and reconsider
# a count-invariant kNN backstop — the scoring is pluggable (_compute_ood_tau +
# _apply_ood_gate share the MSP definition; swap both to change the score).
_OOD_BUDGET         = 0.03   # target false-reject rate used to calibrate tau
_OOD_GATE           = True   # enable the reject gate by default
_OOD_CAL_FOLDS      = 5      # K for cross-fit threshold calibration
_OOD_CAL_SEED       = 42     # deterministic calibration
_OOD_CAL_QUERY_SIZE = 3      # query group size for tau calibration (matches UI min)


# ── Helpers ────────────────────────────────────────────────────────────────

def _build_eval_transform():
    """256→224 center-crop + ImageNet norm (identical to research eval pipeline)."""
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
    """Thin wrapper so a HuggingFace ViT model accepts a plain (B,C,H,W) tensor."""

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
    """DINOv3 ViT-S+/16 encoder + per-query Linear Probe classifier.

    The DINOv3 backbone is loaded once in __init__ and kept frozen throughout.
    For every identify() call a fresh linear head is trained on the full set
    of stored support embeddings; the query is then classified by softmax.

    Args:
        model_path: Optional path to a local HuggingFace snapshot directory
                    (saved via ``model.save_pretrained(path)``).  If not
                    provided or not found, weights are downloaded from
                    HuggingFace and cached at ~/.cache/huggingface/.
        device:     PyTorch device string ('cpu', 'cuda', 'mps').
        lp_steps:   Gradient steps to train the per-query LP head.
        lp_lr:      Adam learning rate for the LP head.
        lp_wd:      Adam weight-decay for the LP head.
    """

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

        # ── LP-head cache ──────────────────────────────────────────────
        # The support set doesn't change between captures in a session, so the
        # per-call 100-step Adam training in _train_lp() is pure waste after the
        # first identify.  We hash the sorted prototype bytes and reuse the
        # trained head until the hash changes (i.e. a species is registered).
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
        """Pre-compile PyTorch ops and pre-train the LP/OOD cache.

        Call once at app startup (in a background thread) so the first real
        capture does not pay the cold-start penalty:

          1. Dummy DINO forward  — triggers JIT kernel compilation (~1–3 s on Pi 5).
          2. LP + OOD tau train  — populates the prototype-hash cache so the first
             identify_from_embeddings() call is a cache hit rather than 6× LP trains.
             Skipped if fewer than 2 species are registered (calibration impossible).
        """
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
        """Encode one image to a unit-norm DINOv3 embedding.

        Args:
            image_path: Path to an RGB image (JPEG / PNG / etc.).

        Returns:
            Float32 numpy array of shape ``(384,)``, L2-normalized.
        """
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
        """Encode all support images and return an embedding matrix.

        Each image is encoded independently with the frozen DINOv3 backbone.
        The returned matrix ``(n_support × 384)`` is stored as-is in the DB
        so that ``identify()`` can train the LP head on all individual shots
        rather than only on a mean prototype.

        Args:
            support_paths: Non-empty list of paths to support images.

        Returns:
            Float32 numpy array of shape ``(n_support, 384)``, rows unit-norm.

        Raises:
            ValueError: If ``support_paths`` is empty.
        """
        if not support_paths:
            raise ValueError("support_paths must contain at least one image.")
        embs = [self.encode(p) for p in support_paths]
        return np.stack(embs)   # (n_support, 384), each row L2-normalized

    # ── Private helpers ───────────────────────────────────────────────────

    def _build_support(self, prototypes: dict):
        """Assemble the support matrix and label tensor from a prototypes dict.

        Returns:
            (ids, sup_emb, sup_label, n_way, feat_dim)

        Raises:
            RuntimeError: on prototype dimension mismatch.
        """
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
        """Train a fresh linear head on the support set.

        Returns the head in eval mode.
        """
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
        """SHA1 over sorted species IDs and their raw embedding bytes.

        Cheap (~1-2 ms on Pi 5 for a 100-species DB) and bit-exact: any change
        to the registered species or their prototypes invalidates the cache.
        """
        h = hashlib.sha1()
        for sid in sorted(prototypes.keys()):
            h.update(int(sid).to_bytes(8, "little", signed=True))
            h.update(np.ascontiguousarray(prototypes[sid]).tobytes())
        return h.hexdigest()

    def _get_or_train_lp(self, prototypes: dict):
        """Return ``(ids, head, n_way, tau)`` — trained head reused across calls.

        Re-uses the cached head if the support hash is unchanged.  On a cache
        miss the head is trained from scratch with a fixed RNG seed so the
        result is deterministic, and the open-set reject threshold ``tau`` is
        recalibrated for the (changed) registered set.  ``tau`` is ``None`` when
        the gate is disabled or calibration is impossible.
        """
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
        """Cross-fit calibration of the MSP reject threshold.

        MSP = 1 - max(softmax); higher == more out-of-distribution.  ``tau`` is
        the ``(1 - budget)`` quantile of held-out in-distribution MSP scores, so
        roughly ``budget`` of genuine plants fall above it (the false-reject
        budget); the resulting rejection power is whatever the separation gives.

        Estimated by K-fold cross-fit so ``tau`` is NEVER computed from images
        the scoring head trained on — scoring an image through a head that
        memorised it yields ~100% confidence and would collapse ``tau`` toward
        rejecting real plants.  For each fold a throwaway head is trained on the
        other folds and used to score that fold's held-out images (aggregated
        per species: mean -> L2 renorm, the deployment path).  The deployed head
        (trained on ALL images) is unaffected; throwaway heads see less data, so
        their held-out confidence is slightly lower -> ``tau`` slightly more
        lenient -> the bias is in the safe (won't-over-reject) direction.

        Returns ``None`` (gate disabled) when calibration is impossible: fewer
        than 2 species, or no species has >= 2 support images.

        Pluggable seam: this and ``_apply_ood_gate`` are the only places the OOD
        score (MSP) is defined.  Swap both to change/add a score (e.g. a
        count-invariant kNN backstop for large catalogs) without touching the
        identify flow.
        """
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
                # Simulate q=_OOD_CAL_QUERY_SIZE queries — create non-overlapping
                # groups of that size from the held-out rows, matching the deployed
                # minimum before a result is shown.  Groups smaller than
                # _OOD_CAL_QUERY_SIZE (tail remainder or insufficient held images)
                # are still scored so every held image contributes calibration data.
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
        """Prepend the UNIDENTIFIED sentinel when the top match is too uncertain.

        Reject (return ``UNIDENTIFIED_ID`` first) when ``MSP = 1 - top_conf >= tau``.
        ``tau is None`` -> gate disabled (off, or calibration impossible).  The
        original ranked list is preserved after the sentinel, and consumers read
        ``results[0]``, so the existing "Cannot identify" UI fires unchanged.
        """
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
        """Identify a query image against all registered species.

        Algorithm
        ---------
        1. Encode the query with the frozen DINO backbone.
        2. Assemble a support matrix from ``prototypes``:
             • 2-D value ``(n_support, 384)`` → k-shot LP (preferred).
             • 1-D value ``(384,)``           → 1-shot LP (legacy / fallback).
        3. Train a fresh linear head on the support matrix (cross-entropy, Adam).
        4. Apply softmax to the query logits and return per-species confidences.

        Args:
            query_path: Path to the query image.
            prototypes: ``dict[species_id → np.ndarray]`` from BambooDatabase.
                        Values may be 1-D (old stub) or 2-D (new multi-shot).

        Returns:
            ``[(species_id, confidence), …]`` sorted by confidence descending.
            Returns ``[]`` if ``prototypes`` is empty.
        """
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
        """Identify a specimen from one or more pre-computed query embeddings.

        Research-faithful aggregated-query pipeline (mirrors
        ``bamboo-fsl/src/models/linear_probe.py:predict_aggregated``):

        1. Stack the query embeddings and average them → one 384-D vector.
        2. L2-renormalise — the centroid of unit vectors is not itself unit.
        3. Run ONE forward pass through the trained linear-probe head.
        4. Softmax → per-species confidences.

        HomeScreen caches per-image embeddings across a session so this method
        is called once per "Add Photo" tap with all embeddings accumulated so
        far; the DINO backbone runs exactly once (on the new capture only).

        Args:
            query_embs: Non-empty list of 384-D unit-norm embeddings, one per
                        captured query image of the same specimen.
            prototypes: ``dict[species_id → np.ndarray]`` from BambooDatabase.

        Returns:
            ``[(species_id, confidence), …]`` sorted by confidence descending.
            Returns ``[]`` if either argument is empty.
        """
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
        """Lock identify() to always return this species at 100% confidence.

        Useful for demos and UI testing — the DINO backbone is completely
        skipped, so results are instant.  Call ``clear_mock()`` to resume
        real inference.
        """
        self._mock_id = species_id
        logger.info("Mock override SET — species_id=%d", species_id)

    def clear_mock(self) -> None:
        """Remove the mock override and restore real DINO + LP inference."""
        self._mock_id = None
        logger.info("Mock override CLEARED — real inference restored")

    def get_mock(self) -> "int | None":
        """Return the active mock species_id, or None if real inference is active."""
        return self._mock_id

    # ── Open-set reject gate control ────────────────────────────────────────

    def set_ood_budget(self, budget: float) -> None:
        """Set the target false-reject budget and force tau recalibration.

        Invalidates the LP-head cache so the next identify() recomputes both the
        head and the threshold for the new budget.
        """
        self._ood_budget = float(budget)
        self._lp_cache_key = None
        logger.info("OOD reject budget set to %.4f (tau will recalibrate)", self._ood_budget)

    def get_ood_budget(self) -> float:
        """Return the current false-reject budget used to calibrate tau."""
        return self._ood_budget

    def set_ood_enabled(self, enabled: bool) -> None:
        """Enable/disable the open-set reject gate; forces tau recalibration."""
        self._ood_enabled = bool(enabled)
        self._lp_cache_key = None
        logger.info("OOD reject gate %s", "ENABLED" if self._ood_enabled else "DISABLED")

    def is_ood_enabled(self) -> bool:
        """Return whether the open-set reject gate is active."""
        return self._ood_enabled

    def __repr__(self) -> str:
        return (
            f"DinoLinearProbeModel(backbone=dinov3_vits16, "
            f"device={self._device}, "
            f"lp_steps={self._lp_steps}, "
            f"lp_lr={self._lp_lr}, "
            f"lp_wd={self._lp_wd})"
        )


# ── Backward-compatible alias ──────────────────────────────────────────────
# bamboo_app.py and other files import ``ProtoNetModel`` by name.
# Keep this alias so no UI code needs to change.
ProtoNetModel = DinoLinearProbeModel
