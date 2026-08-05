"""Leave-Out-Species OOD detection benchmark for the frozen bamboo FSL backbone.

This is a Few-Shot Open-Set Recognition (FSOSR) benchmark. The deployed device's
real job includes rejecting *unregistered bamboo species* a user encounters in
the field. We have no separate non-bamboo dataset, so we simulate OOD with our
own species:

  Protocol (leave-out-species):
    * Partition the dataset's species into KNOWN (in-distribution) and HELD-OUT
      (OOD). Train the linear classifier + fit Mahalanobis/kNN statistics ONLY
      on the KNOWN species' *fit* split.
    * At test time: KNOWN test images are ID, HELD-OUT species images are OOD.
    * Each OOD detector scores every test sample; a good detector scores
      HELD-OUT samples as more OOD than KNOWN samples.

The backbone is FROZEN — never fine-tuned. All four OOD methods are post-hoc
scoring functions on top of the frozen embeddings and/or the linear-probe logits.

Four methods (UNIFORM CONVENTION: higher score == more OOD):
  1. MSP          (Hendrycks & Gimpel 2017): 1 - max(softmax(logits))
  2. Energy       (Liu et al. 2020):         -T * logsumexp(logits / T)
  3. Mahalanobis  (Lee et al. 2018): min over KNOWN classes of the Mahalanobis
                  distance to the class mean, shared covariance fit on KNOWN fit
                  embeddings only.
  4. kNN          (Sun et al. 2022): distance to the k-th nearest neighbor in the
                  L2-normalized KNOWN fit embedding bank.

Speed: the frozen backbone + deterministic eval transform mean each image has a
single embedding. We extract embeddings for every image ONCE, cache them to disk
(keyed by backbone + transform version + dataset hash), and reuse them across all
folds and all four methods. Reruns skip the backbone entirely.

Results saved to results/<experiment_name>/ood_results.json with per-fold and
aggregated (mean +/- std across folds) metrics.

Usage (from bamboo-fsl project root)::

    # Default: off-the-shelf DINO ViT-S/16 LP, 4 held out, 5 folds
    python scripts/eval_ood.py

    # Force a specific held-out set (single fold)
    python scripts/eval_ood.py ood.holdout_species=bolo,tinik,budha,bagacay

    # Knobs
    python scripts/eval_ood.py ood.knn_metric=euclidean ood.energy_T=2.0 \\
        ood.n_holdout=3 ood.n_folds=3
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.transforms import EVAL_TRANSFORM_VERSION, get_eval_transform
from src.models.backbone import EmbeddingNet
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed

# Cache schema version — bump when the cache payload format changes.
OOD_EMB_CACHE_VERSION = "v1"


# ---------------------------------------------------------------------------
# Species-label flags from annotated.json (mirrors eval_lolo_part_balanced.py)
# ---------------------------------------------------------------------------

def _composite_key(location: str, species: str, filename: str) -> str:
    """Collision-proof join key ``location/species/filename``.

    Bare filenames are not unique across the dataset, so the key includes
    location + species to match the on-disk layout exactly. Identical to the
    key used by eval_lolo_part_balanced.py so the join is consistent.
    """
    return f"{location}/{species}/{filename}"


def _load_species_flags(annotated_json_path: Path) -> Dict[str, str]:
    """Parse the Label Studio export → ``{composite_key: species_flag}``.

    Only the species_flag field is needed here (we don't use part labels), so
    this is the flag-map half of eval_lolo_part_balanced.py's _load_annotations.
    Values are ``"possibly_wrong"`` or ``"definitely_wrong"``.
    """
    flag_map: Dict[str, str] = {}
    with open(annotated_json_path) as f:
        records = json.load(f)
    for item in records:
        ann = next(
            (a for a in item.get("annotations", []) if not a.get("was_cancelled")),
            None,
        )
        if ann is None:
            continue
        species_flag: Optional[str] = None
        for result_entry in ann.get("result", []):
            if result_entry.get("from_name") == "species_flag":
                choices = result_entry.get("value", {}).get("choices", [])
                if choices:
                    species_flag = choices[0]
        d = item.get("data", {})
        location, species, filename = d.get("location"), d.get("species"), d.get("filename")
        if not (location and species and filename):
            continue
        if species_flag:
            flag_map[_composite_key(location, species, filename)] = species_flag
    return flag_map


# ---------------------------------------------------------------------------
# Backbone loading + feature extraction (mirrors scripts/eval_lolo.py)
# ---------------------------------------------------------------------------

def _load_backbone(cfg: DictConfig, device: torch.device) -> EmbeddingNet:
    mcfg = cfg.model
    embedding_net = EmbeddingNet(
        backbone_name=mcfg.backbone,
        pretrained=mcfg.pretrained,
        dropout=0.0,
        freeze_backbone=True,
        use_projection_head=mcfg.get("use_projection_head", False),
        embedding_dim=mcfg.get("embedding_dim", 256),
    )
    checkpoint_path = cfg.get("backbone_checkpoint", None)
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Backbone checkpoint not found: {path}")
        state = torch.load(path, map_location=device, weights_only=False)
        embedding_net.load_state_dict(state["backbone_state_dict"], strict=True)
        logging.getLogger(__name__).info(f"Loaded fine-tuned backbone from {path}")
    else:
        logging.getLogger(__name__).info(
            f"Using off-the-shelf pretrained backbone ({mcfg.backbone})"
        )
    embedding_net.to(device).eval()
    for p in embedding_net.parameters():
        p.requires_grad_(False)
    return embedding_net


@torch.no_grad()
def _extract_raw_features(
    dataset: FewShotDataset,
    raw_backbone: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
) -> torch.Tensor:
    """Extract raw (pre-normalisation) backbone features for every sample.

    Returns an (N, D) CPU tensor parallel to ``dataset.samples``.
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    chunks: List[torch.Tensor] = []
    for images, _ in loader:
        chunks.append(raw_backbone(images.to(device)).cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Embedding cache (the key speed optimization)
# ---------------------------------------------------------------------------

def _hash_paths(paths: List[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _emb_cache_path(root: Path, backbone: str, image_size: int) -> Path:
    safe = backbone.replace("/", "-")
    return root / ".cache" / f"ood_embeddings_{safe}_{image_size}_{OOD_EMB_CACHE_VERSION}.pt"


def _get_embeddings(
    cfg: DictConfig,
    dataset: FewShotDataset,
    device: torch.device,
    logger: logging.Logger,
) -> Tuple[torch.Tensor, List[str], List[str], List[str]]:
    """Return (raw_embeddings (N,D), paths, species, locations) for every image.

    Loads a disk cache when current (frozen backbone + deterministic transform =>
    embeddings never change). Otherwise extracts once and writes the cache.
    """
    paths = [str(Path(p).resolve()) for p, _, _, _ in dataset.samples]
    species = [sp for _, _, sp, _ in dataset.samples]
    locations = [loc for _, _, _, loc in dataset.samples]
    dataset_hash = _hash_paths(paths)
    n = len(paths)

    backbone = cfg.model.backbone
    image_size = int(cfg.dataset.image_size)
    ckpt = cfg.get("backbone_checkpoint", None)
    # A fine-tuned checkpoint changes the embeddings; fold it into the key.
    ckpt_tag = "ots" if ckpt is None else _hash_paths([str(ckpt)])[:12]
    root = Path(cfg.dataset.root).resolve()
    cache_path = _emb_cache_path(root, f"{backbone}_{ckpt_tag}", image_size)
    rebuild = bool(cfg.get("rebuild", False))

    if cache_path.exists() and not rebuild:
        try:
            cache = torch.load(cache_path, map_location="cpu", weights_only=False)
            ok = (
                cache.get("cache_version") == OOD_EMB_CACHE_VERSION
                and cache.get("transform_version") == EVAL_TRANSFORM_VERSION
                and cache.get("dataset_hash") == dataset_hash
                and cache.get("backbone") == backbone
                and cache.get("backbone_ckpt") == ckpt_tag
                and cache.get("image_size") == image_size
                and cache["embeddings"].shape[0] == n
            )
            if ok:
                logger.info(f"Embedding cache HIT: {cache_path} (no backbone rerun)")
                return cache["embeddings"], cache["paths"], cache["species"], cache["locations"]
            logger.info("Embedding cache stale; re-extracting.")
        except Exception as e:  # noqa: BLE001
            logger.warning(f"Could not read embedding cache ({e}); re-extracting.")

    logger.info("Extracting embeddings for all images (one-time)...")
    embedding_net = _load_backbone(cfg, device)
    raw_backbone = embedding_net.backbone  # pre-normalisation features
    t0 = time.time()
    emb = _extract_raw_features(
        dataset,
        raw_backbone,
        device,
        batch_size=int(cfg.dataset.get("batch_size", 64)),
        num_workers=int(cfg.dataset.get("num_workers", 0)),
    )
    logger.info(f"Extracted {emb.shape} in {time.time() - t0:.1f}s")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "embeddings": emb,
        "paths": paths,
        "species": species,
        "locations": locations,
        "backbone": backbone,
        "backbone_ckpt": ckpt_tag,
        "image_size": image_size,
        "transform_version": EVAL_TRANSFORM_VERSION,
        "cache_version": OOD_EMB_CACHE_VERSION,
        "dataset_hash": dataset_hash,
    }
    tmp = cache_path.with_suffix(cache_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(cache_path)
    logger.info(f"Wrote embedding cache: {cache_path}")
    return emb, paths, species, locations


# ---------------------------------------------------------------------------
# Fold construction + KNOWN-species train/test split
# ---------------------------------------------------------------------------

def _is_valid_fold(
    known: List[str],
    species_counts: Dict[str, int],
    min_images: int,
) -> bool:
    """A fold is usable only if >=2 KNOWN classes remain and each KNOWN species
    has enough images to leave both a non-empty fit and a non-empty test split."""
    if len(known) < 2:
        return False
    return all(species_counts[s] >= min_images for s in known)


def _build_folds(
    all_species: List[str],
    n_holdout: int,
    n_folds: int,
    seed: int,
    species_counts: Dict[str, int],
    min_images: int,
    redraw_attempts: int,
    holdout_species: Optional[List[str]],
    logger: logging.Logger,
) -> List[List[str]]:
    """Return a list of held-out species sets (one per fold).

    Explicit ``holdout_species`` => a single fold. Otherwise draw ``n_folds``
    random held-out sets, re-drawing any fold that fails the degeneracy guard.
    """
    if holdout_species:
        unknown = [s for s in holdout_species if s not in all_species]
        if unknown:
            raise ValueError(f"holdout_species not in dataset: {unknown}")
        known = [s for s in all_species if s not in holdout_species]
        if not _is_valid_fold(known, species_counts, min_images):
            raise ValueError(
                "Explicit holdout leaves a degenerate KNOWN set "
                f"(known={known}); need >=2 classes each with >={min_images} images."
            )
        logger.info(f"Explicit single fold; held out: {sorted(holdout_species)}")
        return [sorted(holdout_species)]

    if n_holdout >= len(all_species) - 1:
        raise ValueError(
            f"n_holdout={n_holdout} leaves <2 KNOWN species out of "
            f"{len(all_species)} — reduce n_holdout."
        )

    folds: List[List[str]] = []
    rng = random.Random(seed)
    for f in range(n_folds):
        chosen: Optional[List[str]] = None
        for attempt in range(redraw_attempts):
            cand = rng.sample(all_species, n_holdout)
            known = [s for s in all_species if s not in cand]
            if _is_valid_fold(known, species_counts, min_images):
                chosen = sorted(cand)
                if attempt > 0:
                    logger.info(f"Fold {f}: accepted after {attempt} re-draw(s).")
                break
        if chosen is None:
            logger.warning(
                f"Fold {f}: could not satisfy guard after {redraw_attempts} "
                "attempts — skipping."
            )
            continue
        folds.append(chosen)
    if not folds:
        raise RuntimeError("No valid folds could be constructed.")
    return folds


def _split_known(
    species_to_indices: Dict[str, List[int]],
    known_species: List[str],
    id_train_frac: float,
    seed: int,
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Stratified per-species split of KNOWN images into (fit, id_test).

    Mirrors the per-class stratified pattern of ``build_instance_split``
    (src/data/sampler.py). Each list holds (global_sample_index, species).
    Every species keeps >=1 image in both fit and test.
    """
    rng = random.Random(seed)
    fit: List[Tuple[int, str]] = []
    id_test: List[Tuple[int, str]] = []
    for sp in known_species:
        idxs = list(species_to_indices[sp])
        rng.shuffle(idxs)
        n = len(idxs)
        n_fit = max(1, round(n * id_train_frac))
        n_fit = min(n_fit, n - 1)  # leave >=1 for test
        fit.extend((i, sp) for i in idxs[:n_fit])
        id_test.extend((i, sp) for i in idxs[n_fit:])
    return fit, id_test


# ---------------------------------------------------------------------------
# Linear-probe head (mirrors _train_linear_head in scripts/eval_lolo.py)
# ---------------------------------------------------------------------------

def _train_linear_head(
    fit_emb: torch.Tensor,
    fit_labels: torch.Tensor,
    n_classes: int,
    device: torch.device,
    n_steps: int,
    lr: float,
    weight_decay: float,
) -> Tuple[nn.Linear, float, float]:
    """Train a fresh linear head on KNOWN fit embeddings (per fold).

    Returns (head, final_train_loss, final_train_acc).
    """
    D = fit_emb.shape[1]
    head = nn.Linear(D, n_classes).to(device)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    g = fit_emb.to(device)
    lbl = fit_labels.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    head.train()
    loss_val = float("nan")
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        logits = head(g)
        loss = F.cross_entropy(logits, lbl)
        loss.backward()
        opt.step()
        loss_val = float(loss.detach().cpu())
    head.eval()
    with torch.no_grad():
        acc = float((head(g).argmax(1) == lbl).float().mean().cpu())
    return head, loss_val, acc


# ---------------------------------------------------------------------------
# OOD scorers — UNIFORM CONVENTION: higher score == more OOD
# ---------------------------------------------------------------------------

def _l2(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, p=2, dim=1)


def _logits(head: nn.Linear, emb_norm: torch.Tensor, device: torch.device) -> torch.Tensor:
    with torch.no_grad():
        return head(emb_norm.to(device)).cpu()


def score_msp(logits: torch.Tensor) -> np.ndarray:
    """MSP: 1 - max softmax probability. Higher => more OOD."""
    probs = F.softmax(logits, dim=1)
    return (1.0 - probs.max(dim=1).values).numpy()


def score_energy(logits: torch.Tensor, T: float) -> np.ndarray:
    """Energy: -T * logsumexp(logits / T). Higher => more OOD.

    ID samples produce a confident (large-margin) logit vector => large
    logsumexp => very negative energy; OOD => flatter logits => larger score.
    """
    energy = -T * torch.logsumexp(logits / T, dim=1)
    return energy.numpy()


def score_entropy(logits: torch.Tensor) -> np.ndarray:
    """Predictive entropy of the softmax distribution. Higher => more OOD.

    Captures the full shape of the output distribution, not just the peak.
    Unlike MSP, it is not dominated by a single class and is more sensitive
    when probability mass is spread evenly across several classes (a common
    failure mode for near-OOD samples in fine-grained recognition).
    """
    probs = F.softmax(logits, dim=1)
    return -(probs * torch.log(probs + 1e-8)).sum(dim=1).numpy()


class MahalanobisScorer:
    """Class-conditional means + a single SHARED (tied) covariance, fit on KNOWN
    fit embeddings only. Score = min Mahalanobis distance over KNOWN classes."""

    def __init__(self, eps: float):
        self.eps = eps
        self.used_pinv = False
        self.cond_number = float("nan")

    def fit(self, emb_norm: torch.Tensor, labels: torch.Tensor, n_classes: int) -> None:
        # Center on the global fit mean (consistent ID/OOD centering at score time).
        self.center = emb_norm.mean(dim=0, keepdim=True)
        x = emb_norm - self.center
        D = x.shape[1]
        means = torch.zeros(n_classes, D)
        cov = torch.zeros(D, D)
        n_total = 0
        for c in range(n_classes):
            xc = x[labels == c]
            mu = xc.mean(dim=0)
            means[c] = mu
            diff = xc - mu
            cov += diff.t() @ diff  # tied within-class scatter
            n_total += xc.shape[0]
        cov /= max(n_total, 1)
        cov += self.eps * torch.eye(D)  # diagonal jitter for stability
        self.cond_number = float(torch.linalg.cond(cov).cpu())
        try:
            self.precision = torch.linalg.inv(cov)
            # Reject silently-bad inverses.
            if not torch.isfinite(self.precision).all():
                raise RuntimeError("non-finite inverse")
        except Exception:  # noqa: BLE001
            self.precision = torch.linalg.pinv(cov)
            self.used_pinv = True
        self.means = means

    def score(self, emb_norm: torch.Tensor) -> np.ndarray:
        x = emb_norm - self.center            # (N, D)
        diff = x.unsqueeze(1) - self.means.unsqueeze(0)   # (N, C, D)
        # Mahalanobis^2 per class: diff @ P @ diff
        tmp = diff @ self.precision           # (N, C, D)
        d2 = (tmp * diff).sum(dim=2)          # (N, C)
        return d2.min(dim=1).values.numpy()   # min distance; higher => more OOD


class KNNScorer:
    """Distance to the k-th nearest neighbor in the L2-normalized KNOWN fit bank."""

    def __init__(self, k: int, metric: str):
        self.k = k
        self.metric = metric

    def fit(self, emb_norm: torch.Tensor) -> None:
        self.bank = emb_norm  # already L2-normalized
        self.k_eff = min(self.k, self.bank.shape[0])

    def score(self, emb_norm: torch.Tensor) -> np.ndarray:
        if self.metric == "cosine":
            sims = emb_norm @ self.bank.t()                 # (N, B); in [-1, 1]
            topk = sims.topk(self.k_eff, dim=1).values      # k largest sims
            kth_sim = topk[:, -1]
            return (1.0 - kth_sim).numpy()                  # cosine distance to k-th NN
        # euclidean on L2-normalized vectors
        dists = torch.cdist(emb_norm, self.bank)            # (N, B)
        kth = dists.topk(self.k_eff, dim=1, largest=False).values[:, -1]
        return kth.numpy()


class NCMScorer:
    """Nearest Class Mean: cosine distance to the closest L2-normalised class mean.

    Works entirely in embedding space — no logit head needed — so it is unaffected
    by softmax dilution as n_way grows. Complementary to KNNScorer: NCM uses one
    mean prototype per class while kNN uses all individual support shots.

    Score = 1 - max_c cos_sim(x, mu_c).  Higher => more OOD.
    """

    def fit(self, emb_norm: torch.Tensor, labels: torch.Tensor, n_classes: int) -> None:
        D = emb_norm.shape[1]
        means = torch.zeros(n_classes, D)
        for c in range(n_classes):
            mu = emb_norm[labels == c].mean(dim=0)
            nrm = mu.norm(p=2)
            means[c] = mu / nrm if nrm > 0 else mu
        self.means = means  # (n_classes, D), each row L2-normalised

    def score(self, emb_norm: torch.Tensor) -> np.ndarray:
        sims = emb_norm @ self.means.t()               # (N, C) cosine similarities
        return (1.0 - sims.max(dim=1).values).numpy()  # higher => more OOD


class RelativeMahalanobisScorer:
    """Relative Mahalanobis Distance (Ren et al. 2021).

    Score = min_c Maha(x, class_c) - Maha(x, global)

    Subtracting the global-distribution distance corrects for background structure
    in the feature space: OOD samples that happen to fall inside the global
    training manifold but outside all class clusters are correctly flagged;
    standard Mahalanobis can miss these because they have a moderate class distance.
    Shares MahalanobisScorer's tied within-class precision for the class term; the
    global term uses a separate full-scatter covariance over all fit embeddings.

    Higher score => more OOD.
    """

    def __init__(self, eps: float):
        self.eps = eps
        self._class_scorer = MahalanobisScorer(eps=eps)

    def fit(self, emb_norm: torch.Tensor, labels: torch.Tensor, n_classes: int) -> None:
        self._class_scorer.fit(emb_norm, labels, n_classes)

        # Global Gaussian: after the shared global centering (same center as
        # _class_scorer), the global mean is 0, so d_global = x_c^T P_g x_c.
        center = self._class_scorer.center
        x = emb_norm - center
        D = x.shape[1]
        cov_g = (x.t() @ x) / max(x.shape[0], 1)
        cov_g += self.eps * torch.eye(D)
        try:
            prec = torch.linalg.inv(cov_g)
            if not torch.isfinite(prec).all():
                raise RuntimeError("non-finite")
        except Exception:  # noqa: BLE001
            prec = torch.linalg.pinv(cov_g)
        self._global_prec = prec
        self._center = center

    def score(self, emb_norm: torch.Tensor) -> np.ndarray:
        class_d = torch.tensor(self._class_scorer.score(emb_norm), dtype=torch.float32)
        xc = emb_norm - self._center
        global_d = (xc @ self._global_prec * xc).sum(dim=1)
        return (class_d - global_d).numpy()


# ---------------------------------------------------------------------------
# Metrics — OOD treated as the positive class (label 1)
# ---------------------------------------------------------------------------

def _fpr_at_tpr(id_scores: np.ndarray, ood_scores: np.ndarray, tpr: float = 0.95) -> float:
    """FPR (fraction of ID flagged OOD) at the threshold catching ``tpr`` of OOD."""
    # Threshold so that `tpr` of OOD scores are >= threshold.
    thresh = np.quantile(ood_scores, 1.0 - tpr)
    return float(np.mean(id_scores >= thresh))


def _score_stats(scores: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "median": float(np.median(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
    }


def _ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, float]:
    """All metrics assume higher score == more OOD (enforced upstream)."""
    labels = np.concatenate([np.zeros(len(id_scores)), np.ones(len(ood_scores))])
    scores = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(labels, scores))
    aupr_ood = float(average_precision_score(labels, scores))         # OOD positive
    aupr_id = float(average_precision_score(1 - labels, -scores))     # ID positive
    fpr95 = _fpr_at_tpr(id_scores, ood_scores, 0.95)
    return {
        "auroc": auroc,
        "fpr95": fpr95,
        "aupr_ood": aupr_ood,
        "aupr_id": aupr_id,
        "id_score_stats": _score_stats(id_scores),
        "ood_score_stats": _score_stats(ood_scores),
    }


def _agg(values: List[float]) -> Dict[str, float]:
    arr = np.array([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(arr.mean()), "std": float(arr.std()), "n": int(arr.size)}


METHODS = ["msp", "energy", "entropy", "mahalanobis", "knn", "ncm", "rmd"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_ood")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_ood",
        log_file=log_dir / "eval_ood.log",
        level=logging.INFO,
    )
    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg, resolve=True))
    set_seed(cfg.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Device: {device}")

    # ── Dataset: ALL species (split=all) ─────────────────────────────────
    manifest = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}

    # Resolve the precomputed tensor cache robustly. The configured path
    # (dataset.precomputed_cache) is hardcoded to data/bamboo and does NOT
    # follow an overridden dataset.root, so build_image_cache.py — which writes
    # to <dataset.root>/.cache/eval_tensors_<size>_v1.pt — and the eval can
    # disagree. Prefer the configured path if it exists; otherwise fall back to
    # the builder's location derived from dataset.root (matches _cache_path).
    image_size = int(cfg.dataset.image_size)
    configured_cache = cfg.dataset.get("precomputed_cache", None)
    derived_cache = (
        Path(cfg.dataset.root).resolve() / ".cache" / f"eval_tensors_{image_size}_v1.pt"
    )
    precomputed_cache = None
    if configured_cache is not None and Path(configured_cache).exists():
        precomputed_cache = configured_cache
    elif derived_cache.exists():
        precomputed_cache = str(derived_cache)
        logger.info(f"Using tensor cache derived from dataset.root: {derived_cache}")
    else:
        logger.info(
            "No precomputed tensor cache found (looked at configured="
            f"{configured_cache} and derived={derived_cache}). Falling back to PIL "
            "decode for the one-time embedding extraction; run build_image_cache.py "
            "with the SAME dataset.root to speed it up."
        )

    dataset = FewShotDataset(
        root=cfg.dataset.root,
        transform=get_eval_transform(image_size),
        manifest_path=manifest,
        split="all",
        class_split=class_split,
        cache_in_memory=cfg.dataset.get("cache_in_memory", False),
        cache_resize=cfg.dataset.get("cache_resize", 256),
        num_workers=cfg.dataset.get("num_workers", 0),
        precomputed_cache=precomputed_cache,
    )
    logger.info(f"Dataset: {dataset}")

    # ── Embeddings for every image (cached) ──────────────────────────────
    embeddings, paths, sample_species, sample_locs = _get_embeddings(cfg, dataset, device, logger)
    embeddings = embeddings.float()

    # ── Drop species-flagged (mislabelled) images ────────────────────────
    # Applied AFTER loading embeddings (in memory), so the embedding cache stays
    # keyed to the full manifest-filtered set and is reused even if
    # exclude_species_flags changes. Mirrors eval_lolo_part_balanced.py: a
    # suspect/incorrect species label would corrupt class stats (fit) or give an
    # unreliable ground truth (test), so flagged images are dropped everywhere.
    n_flagged_excluded = 0
    exclude_flags = set(cfg.ood.get("exclude_species_flags", []) or [])
    if exclude_flags:
        ann_path = Path(cfg.ood.annotated_json)
        if not ann_path.exists():
            ann_path = Path(__file__).resolve().parent.parent / cfg.ood.annotated_json
        if not ann_path.exists():
            logger.warning(
                f"annotated.json not found ('{cfg.ood.annotated_json}', also tried "
                f"{ann_path}); NO species-flag exclusion applied. Set ood.annotated_json "
                "or ood.exclude_species_flags=[] to silence."
            )
        else:
            flag_map = _load_species_flags(ann_path)
            flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
            logger.info(
                f"Loaded {len(flag_map)} species_flag annotation(s); "
                f"excluding {len(flagged_keys)} flagged {sorted(exclude_flags)}."
            )
            keep = [
                i for i, (p, sp, loc) in enumerate(zip(paths, sample_species, sample_locs))
                if _composite_key(loc, sp, Path(p).name) not in flagged_keys
            ]
            n_flagged_excluded = len(sample_species) - len(keep)
            if flagged_keys and n_flagged_excluded == 0:
                logger.warning(
                    "annotated.json has flagged images but NONE matched the dataset — "
                    "the annotated↔disk join may have broken (stale export / renamed paths)."
                )
            embeddings = embeddings[keep]
            sample_species = [sample_species[i] for i in keep]
            sample_locs = [sample_locs[i] for i in keep]
            logger.info(
                f"Dropped {n_flagged_excluded} species-flagged image(s); "
                f"{embeddings.shape[0]} images remain."
            )

    N, D = embeddings.shape

    all_species = sorted(set(sample_species))
    species_to_indices: Dict[str, List[int]] = defaultdict(list)
    for i, sp in enumerate(sample_species):
        species_to_indices[sp].append(i)
    species_counts = {sp: len(ix) for sp, ix in species_to_indices.items()}
    logger.info(f"Species ({len(all_species)}): {species_counts}")

    ocfg = cfg.ood
    n_holdout = int(ocfg.n_holdout)
    n_folds = int(ocfg.n_folds)
    fold_seed = int(ocfg.get("seed", cfg.seed))
    id_train_frac = float(ocfg.id_train_frac)
    min_images = int(ocfg.min_images_per_known)
    knn_k = int(ocfg.knn_k)
    knn_metric = str(ocfg.knn_metric)
    energy_T = float(ocfg.energy_T)
    maha_eps = float(ocfg.mahalanobis_eps)
    probe_n_steps = int(ocfg.probe_n_steps)
    probe_lr = float(ocfg.probe_lr)
    probe_wd = float(ocfg.probe_weight_decay)
    redraw_attempts = int(ocfg.get("redraw_attempts", 50))

    raw_holdout = ocfg.get("holdout_species", None)
    holdout_species: Optional[List[str]] = None
    if raw_holdout:
        if isinstance(raw_holdout, str):
            holdout_species = [s.strip() for s in raw_holdout.split(",") if s.strip()]
        else:
            holdout_species = [str(s) for s in raw_holdout]

    folds = _build_folds(
        all_species, n_holdout, n_folds, fold_seed, species_counts,
        min_images, redraw_attempts, holdout_species, logger,
    )
    logger.info(f"Running {len(folds)} fold(s).")

    if knn_metric not in ("cosine", "euclidean"):
        raise ValueError(f"knn_metric must be cosine|euclidean, got {knn_metric}")

    # ── Per-fold evaluation ───────────────────────────────────────────────
    fold_results: List[dict] = []
    for f, held_out in enumerate(folds):
        known_species = [s for s in all_species if s not in held_out]
        known_to_label = {sp: i for i, sp in enumerate(known_species)}
        n_known = len(known_species)

        # Reproducible per-fold split seed.
        split_seed = fold_seed + 1000 * (f + 1)
        fit, id_test = _split_known(species_to_indices, known_species, id_train_frac, split_seed)

        fit_idx = [i for i, _ in fit]
        fit_emb_raw = embeddings[fit_idx]
        fit_labels = torch.tensor([known_to_label[sp] for _, sp in fit], dtype=torch.long)

        id_idx = [i for i, _ in id_test]
        id_emb_raw = embeddings[id_idx]
        id_true_labels = torch.tensor([known_to_label[sp] for _, sp in id_test], dtype=torch.long)
        id_species = [sp for _, sp in id_test]

        ood_idx: List[int] = []
        ood_species: List[str] = []
        for sp in held_out:
            for i in species_to_indices[sp]:
                ood_idx.append(i)
                ood_species.append(sp)
        ood_emb_raw = embeddings[ood_idx]
        ood_species_arr = np.array(ood_species)

        logger.info(
            f"[Fold {f}] held_out={held_out} | known={n_known} | "
            f"n_fit={len(fit_idx)} n_id_test={len(id_idx)} n_ood_test={len(ood_idx)}"
        )

        # L2-normalize everything consistently (DINOv2 cosine geometry).
        fit_norm = _l2(fit_emb_raw)
        id_norm = _l2(id_emb_raw)
        ood_norm = _l2(ood_emb_raw)

        t_fit = time.time()
        head, lp_loss, lp_train_acc = _train_linear_head(
            fit_norm, fit_labels, n_known, device, probe_n_steps, probe_lr, probe_wd
        )
        maha = MahalanobisScorer(eps=maha_eps)
        maha.fit(fit_norm, fit_labels, n_known)
        knn = KNNScorer(k=knn_k, metric=knn_metric)
        knn.fit(fit_norm)
        ncm = NCMScorer()
        ncm.fit(fit_norm, fit_labels, n_known)
        rmd = RelativeMahalanobisScorer(eps=maha_eps)
        rmd.fit(fit_norm, fit_labels, n_known)
        fit_secs = time.time() - t_fit

        # ID closed-set accuracy (sanity: should track Phase 1 ~0.9+).
        id_logits = _logits(head, id_norm, device)
        id_closed_set_acc = float((id_logits.argmax(1) == id_true_labels).float().mean())

        ood_logits = _logits(head, ood_norm, device)

        # Compute per-method scores (higher == more OOD).
        method_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        timings: Dict[str, float] = {}

        t = time.time(); method_scores["msp"]       = (score_msp(id_logits),            score_msp(ood_logits));            timings["msp"]       = time.time() - t
        t = time.time(); method_scores["energy"]    = (score_energy(id_logits, energy_T), score_energy(ood_logits, energy_T)); timings["energy"]    = time.time() - t
        t = time.time(); method_scores["entropy"]   = (score_entropy(id_logits),          score_entropy(ood_logits));          timings["entropy"]   = time.time() - t
        t = time.time(); method_scores["mahalanobis"] = (maha.score(id_norm),             maha.score(ood_norm));               timings["mahalanobis"] = time.time() - t
        t = time.time(); method_scores["knn"]       = (knn.score(id_norm),                knn.score(ood_norm));                timings["knn"]       = time.time() - t
        t = time.time(); method_scores["ncm"]       = (ncm.score(id_norm),                ncm.score(ood_norm));                timings["ncm"]       = time.time() - t
        t = time.time(); method_scores["rmd"]       = (rmd.score(id_norm),                rmd.score(ood_norm));                timings["rmd"]       = time.time() - t

        methods_out: Dict[str, dict] = {}
        for m in METHODS:
            id_s, ood_s = method_scores[m]
            # Direction sanity: higher == more OOD. Warn (don't crash) on inversion,
            # since a method genuinely failing to separate is itself a finding.
            assert np.isfinite(id_s).all() and np.isfinite(ood_s).all(), f"{m}: non-finite scores"
            assert id_s.shape == (len(id_idx),) and ood_s.shape == (len(ood_idx),), f"{m}: bad score shape"
            if np.median(ood_s) <= np.median(id_s):
                logger.warning(
                    f"[Fold {f}] {m}: OOD median ({np.median(ood_s):.4f}) <= ID median "
                    f"({np.median(id_s):.4f}) — method separates poorly on this fold."
                )

            mres = _ood_metrics(id_s, ood_s)

            # Per-held-out-species difficulty: each species vs the full ID pool.
            per_species: Dict[str, dict] = {}
            for sp in held_out:
                mask = ood_species_arr == sp
                sp_scores = ood_s[mask]
                labels = np.concatenate([np.zeros(len(id_s)), np.ones(len(sp_scores))])
                scores = np.concatenate([id_s, sp_scores])
                per_species[sp] = {
                    "auroc": float(roc_auc_score(labels, scores)),
                    "mean_ood_score": float(np.mean(sp_scores)),
                    "n": int(mask.sum()),
                }
            mres["per_holdout_species"] = per_species
            mres["score_time_s"] = timings[m]
            methods_out[m] = mres

        fold_results.append({
            "fold": f,
            "holdout_species": held_out,
            "known_species": known_species,
            "n_known": n_known,
            "n_fit": len(fit_idx),
            "n_id_test": len(id_idx),
            "n_ood_test": len(ood_idx),
            "id_closed_set_acc": id_closed_set_acc,
            "fit_time_s": fit_secs,
            "diagnostics": {
                "lp_final_train_loss": lp_loss,
                "lp_final_train_acc": lp_train_acc,
                "mahalanobis_used_pinv": maha.used_pinv,
                "mahalanobis_cond_number": maha.cond_number,
                "knn_bank_size": int(fit_norm.shape[0]),
                "knn_k_effective": knn.k_eff,
                "embedding_dim": int(D),
            },
            "methods": methods_out,
        })

        for m in METHODS:
            r = methods_out[m]
            logger.info(
                f"[Fold {f}] {m:<12} AUROC={r['auroc']:.4f}  FPR95={r['fpr95']:.4f}  "
                f"AUPR_ood={r['aupr_ood']:.4f}"
            )
        logger.info(f"[Fold {f}] id_closed_set_acc={id_closed_set_acc:.4f}")

    # ── Aggregate across folds (mean +/- std) ─────────────────────────────
    summary: Dict[str, dict] = {}
    for m in METHODS:
        summary[m] = {
            "auroc": _agg([fr["methods"][m]["auroc"] for fr in fold_results]),
            "fpr95": _agg([fr["methods"][m]["fpr95"] for fr in fold_results]),
            "aupr_ood": _agg([fr["methods"][m]["aupr_ood"] for fr in fold_results]),
            "aupr_id": _agg([fr["methods"][m]["aupr_id"] for fr in fold_results]),
        }
    summary["id_closed_set_acc"] = _agg([fr["id_closed_set_acc"] for fr in fold_results])

    ranking = sorted(
        ((m, summary[m]["auroc"]["mean"]) for m in METHODS),
        key=lambda kv: (kv[1] is not None, kv[1]),
        reverse=True,
    )
    summary["ranking_by_auroc"] = [[m, v] for m, v in ranking]

    # Per-species difficulty aggregated across folds (mean AUROC when held out).
    per_species_auroc: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for fr in fold_results:
        for m in METHODS:
            for sp, d in fr["methods"][m]["per_holdout_species"].items():
                per_species_auroc[sp][m].append(d["auroc"])
    per_species_difficulty: Dict[str, dict] = {}
    for sp, by_method in per_species_auroc.items():
        # Mean across methods AND folds gives an overall "hardness to reject".
        all_aurocs = [v for vals in by_method.values() for v in vals]
        per_species_difficulty[sp] = {
            "mean_auroc_overall": float(np.mean(all_aurocs)),
            "n_times_held_out": max(len(v) for v in by_method.values()),
            "mean_auroc_by_method": {m: _agg(by_method[m])["mean"] for m in by_method},
        }
    summary["per_species_difficulty"] = dict(
        sorted(per_species_difficulty.items(), key=lambda kv: kv[1]["mean_auroc_overall"])
    )

    results = {
        "experiment_name": cfg.experiment_name,
        "backbone": cfg.model.backbone,
        "backbone_checkpoint": str(cfg.get("backbone_checkpoint", None)),
        "config": {
            "n_holdout": n_holdout,
            "n_folds": n_folds,
            "n_folds_run": len(folds),
            "holdout_species": holdout_species,
            "seed": fold_seed,
            "id_train_frac": id_train_frac,
            "min_images_per_known": min_images,
            "knn_k": knn_k,
            "knn_metric": knn_metric,
            "energy_T": energy_T,
            "mahalanobis_eps": maha_eps,
            "probe_n_steps": probe_n_steps,
            "probe_lr": probe_lr,
            "probe_weight_decay": probe_wd,
            "exclude_species_flags": sorted(exclude_flags),
            "n_flagged_excluded": n_flagged_excluded,
        },
        "all_species": all_species,
        "species_counts": species_counts,
        "summary": summary,
        "folds": fold_results,
    }

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ood_results.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    logger.info(f"Wrote results: {out_path}")

    # ── Console summary table ─────────────────────────────────────────────
    logger.info("=" * 64)
    logger.info(f"OOD detection summary ({len(folds)} folds, mean +/- std):")
    logger.info(f"{'method':<14}{'AUROC':>16}{'FPR@95':>16}{'AUPR_ood':>16}")
    for m, _ in ranking:
        a, fp, ap = summary[m]["auroc"], summary[m]["fpr95"], summary[m]["aupr_ood"]
        logger.info(
            f"{m:<14}"
            f"{a['mean']:.4f}+/-{a['std']:.4f}   "
            f"{fp['mean']:.4f}+/-{fp['std']:.4f}   "
            f"{ap['mean']:.4f}+/-{ap['std']:.4f}"
        )
    sacc = summary["id_closed_set_acc"]
    logger.info(f"ID closed-set acc: {sacc['mean']:.4f} +/- {sacc['std']:.4f}")
    logger.info(f"Best by AUROC: {ranking[0][0]}")
    logger.info("=" * 64)


if __name__ == "__main__":
    main()
