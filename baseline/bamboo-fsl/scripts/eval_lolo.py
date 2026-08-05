"""Location Leave-One-Out (LOLO) evaluation for bamboo FSL.

For each of the dataset's locations, hold it out as the query set and build
a gallery of k images per species from all other locations. Tests whether
the model generalises to unseen collection sites.

Gallery strategy (option A):
  Per species, sample k images from locations OTHER than the held-out one.
  Fallback: if a species has fewer than k images outside the held-out
  location (including single-location species), sample from its full pool
  so the gallery always has all 13 classes represented.

Query aggregation:
  For each species at the held-out location, query images are split into
  non-overlapping groups of n_query. Embeddings within each group are
  averaged before classification — one prediction per group. If a species
  has fewer images than n_query, all its images form a single group.

  n_query=1 → no aggregation (per-image accuracy).
  n_query=10 → canonical Phase 1 setting (aggregated, mirrors deployment).

Mislabelled-image exclusion:
  Images whose species_flag annotation (in annotated.json) is in
  lolo.exclude_species_flags are dropped from the WHOLE dataset before feature
  extraction — they would corrupt the prototype they join AND carry an
  unreliable ground-truth label as a query. This mirrors
  eval_lolo_part_balanced.py. Set lolo.exclude_species_flags=[] to reproduce
  the original pre-exclusion runs.

Debugging instrumentation:
  Beyond accuracy, the results JSON records (per camera profile):
    - confusion_matrix         — global true->predicted counts (and per fold)
    - confidence_diagnostics   — mean confidence / true-class prob, split by
                                 correct vs incorrect prediction
    - confident_wrong          — the most confident wrong predictions
  and per fold a gallery_audit (which species hit the <k fallback, how many
  gallery locations they drew from). A self-contained dataset block is embedded
  so a downstream visualisation script never needs to re-open annotated.json or
  the image directory. All log output is ASCII (Windows cp1252 console safe).

All embeddings are extracted once before the location loop; per-fold work
is pure tensor arithmetic (no GPU work inside the fold loop for SS;
one tiny linear-probe training per fold for LP).

Results saved to results/<experiment_name>/lolo_results.json with
per-location and per-species accuracy breakdowns.

Usage (from bamboo-fsl project root)::

    # Default: DINO ViT-S/16 LP, k=10, n_query=10 (Phase 1 canonical)
    python scripts/eval_lolo.py

    # Override gallery size or query group size
    python scripts/eval_lolo.py lolo.k_shot=5 lolo.n_query=5 \\
        experiment_name=eval_lolo_dino_lp_5shot
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.transforms import get_camera_augmented_eval_transform, get_eval_transform
from src.models.backbone import EmbeddingNet
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


# ---------------------------------------------------------------------------
# Annotation join helpers (species_flag exclusion) — mirrors part-balanced
# ---------------------------------------------------------------------------

# Morphological part labels (mirrors eval_lolo_part_balanced.py). Only used here
# to describe the query shot-type mix per cell in the results JSON — plain LOLO
# does not part-balance the gallery.
PARTS = ("leaf", "internode_cluster", "node", "whole")


def _composite_key(location: str, species: str, filename: str) -> str:
    """Collision-proof join key: ``location/species/filename``.

    Bare filenames are NOT unique across the dataset (the same IMG_*.jpg can
    appear under two locations), so we key on the full on-disk path triple,
    matching ``root/location/species/filename`` exactly.
    """
    return f"{location}/{species}/{filename}"


def _split_composite_key(key: str) -> Tuple[str, str, str]:
    """Inverse of :func:`_composite_key` → (location, species, filename)."""
    location, species, filename = key.split("/", 2)
    return location, species, filename


def _load_flag_map(annotated_json_path: str | Path) -> Dict[str, str]:
    """Parse the Label Studio export → ``{composite_key: species_flag}``.

    Only images carrying a non-empty ``species_flag`` choice appear in the map.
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
        location = d.get("location")
        species = d.get("species")
        filename = d.get("filename")
        if not (location and species and filename):
            continue
        if species_flag:
            flag_map[_composite_key(location, species, filename)] = species_flag

    return flag_map


def _load_part_map(annotated_json_path: str | Path) -> Dict[str, str]:
    """Parse the Label Studio export → ``{composite_key: primary_part}``.

    Only images whose ``primary_part`` choice is one of PARTS appear in the map
    (``unclear`` / unannotated images are omitted — callers treat them as
    "unlabelled"). Mirrors the part half of eval_lolo_part_balanced.py's
    ``_load_annotations``; used here purely to describe the query shot-type mix
    per cell, never to alter gallery/query membership.
    """
    valid = set(PARTS)
    part_map: Dict[str, str] = {}
    with open(annotated_json_path) as f:
        records = json.load(f)

    for item in records:
        ann = next(
            (a for a in item.get("annotations", []) if not a.get("was_cancelled")),
            None,
        )
        if ann is None:
            continue
        primary_part: Optional[str] = None
        for result_entry in ann.get("result", []):
            if result_entry.get("from_name") == "primary_part":
                choices = result_entry.get("value", {}).get("choices", [])
                if choices:
                    primary_part = choices[0]
        d = item.get("data", {})
        location = d.get("location")
        species = d.get("species")
        filename = d.get("filename")
        if not (location and species and filename):
            continue
        if primary_part in valid:
            part_map[_composite_key(location, species, filename)] = primary_part

    return part_map


def _resolve_annotated_json(cfg: DictConfig) -> Path:
    """Resolve the annotated.json path: as configured, then project-root-relative."""
    configured = cfg.lolo.get("annotated_json", "results/annotated.json")
    path = Path(configured)
    if not path.exists():
        path = Path(__file__).resolve().parent.parent / configured
    if not path.exists():
        raise FileNotFoundError(
            f"annotated.json not found at '{configured}' (also tried {path}). "
            "Set lolo.annotated_json to the Label Studio export path, or set "
            "lolo.exclude_species_flags=[] to skip species-flag exclusion."
        )
    return path


def _flag_keep_indices(dataset: FewShotDataset, flagged_keys: set) -> List[int]:
    """Indices of ``dataset.samples`` whose composite key is NOT flagged."""
    return [
        i
        for i, (path_str, _, species, location) in enumerate(dataset.samples)
        if _composite_key(location, species, Path(path_str).name) not in flagged_keys
    ]


# ---------------------------------------------------------------------------
# Per-cell (species x location) exclusion
# ---------------------------------------------------------------------------

_VALID_CELL_MODES = ("both", "gallery", "query")


def _parse_exclude_cells(cfg: DictConfig) -> List[Dict[str, str]]:
    """Normalise ``lolo.exclude_cells`` into a list of {species, location, mode}.

    Each config entry needs a ``species`` and ``location`` (matched against the
    on-disk folder names exactly). ``mode`` is optional, defaulting to ``both``:
      both    - drop the cell's images from the dataset entirely: never enters
                the gallery pool AND never scored as a query.
      gallery - keep the images as query candidates, but never sample them into
                the gallery / prototype for any fold.
      query   - keep the images as gallery candidates, but never score them as a
                query when their location is held out.
    The species still appears at its OTHER locations regardless of mode.
    """
    raw = cfg.lolo.get("exclude_cells", None)
    if not raw:
        return []
    cells: List[Dict[str, str]] = []
    for i, entry in enumerate(raw):
        d = dict(entry)
        species  = d.get("species")
        location = d.get("location")
        mode     = str(d.get("mode", "both")).lower()
        if not species or not location:
            raise ValueError(
                f"lolo.exclude_cells[{i}] = {dict(entry)} is missing 'species' or "
                "'location'."
            )
        if mode not in _VALID_CELL_MODES:
            raise ValueError(
                f"lolo.exclude_cells[{i}] has mode='{mode}'; must be one of "
                f"{_VALID_CELL_MODES}."
            )
        cells.append({"species": str(species), "location": str(location), "mode": mode})
    return cells


def _cell_keys_by_mode(cells: List[Dict[str, str]]) -> Tuple[set, set, set]:
    """Split parsed cells into (both, gallery, query) sets of (location, species)."""
    both_cells:    set = set()
    gallery_cells: set = set()
    query_cells:   set = set()
    for c in cells:
        key = (c["location"], c["species"])
        if c["mode"] == "both":
            both_cells.add(key)
        elif c["mode"] == "gallery":
            gallery_cells.add(key)
        else:
            query_cells.add(key)
    return both_cells, gallery_cells, query_cells


# ---------------------------------------------------------------------------
# Backbone loading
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
        attention_pooling=mcfg.get("attention_pooling", False),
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


# ---------------------------------------------------------------------------
# Batch feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_raw_features(
    dataset: FewShotDataset,
    raw_backbone: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
) -> torch.Tensor:
    """Extract raw (pre-normalisation) backbone features for every sample.

    Returns (N, D) CPU tensor.
    """
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    chunks: List[torch.Tensor] = []
    for images, _ in loader:
        chunks.append(raw_backbone(images.to(device)).cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Camera classification helpers
# ---------------------------------------------------------------------------

def _build_camera_map(
    locations: List[str],
    rpi_prefixes: List[str],
) -> Dict[str, str]:
    """Return a dict mapping location name → 'rpi' | 'phone'.

    A location is 'rpi' if its name starts with any prefix in rpi_prefixes
    (exact match counts as a length-matched prefix).  All others are 'phone'.
    """
    result: Dict[str, str] = {}
    for loc in locations:
        camera = "phone"
        for prefix in rpi_prefixes:
            if loc.startswith(prefix):
                camera = "rpi"
                break
        result[loc] = camera
    return result


def _fold_camera_type(
    held_out_loc: str,
    gallery_indices: List[int],
    sample_locations: List[str],
    camera_map: Dict[str, str],
) -> str:
    """Classify a fold by its camera transition.

    Returns one of:
      'cross_camera_phone_gallery' — held-out is RPi, gallery is all phone
      'cross_camera_rpi_gallery'   — held-out is phone, gallery is all RPi
      'same_camera'                — held-out and gallery share the same camera
      'mixed_gallery'              — gallery contains both camera types
    """
    held_camera = camera_map.get(held_out_loc, "unknown")
    gallery_cameras = {camera_map.get(sample_locations[i], "unknown") for i in gallery_indices}

    if len(gallery_cameras) > 1:
        return "mixed_gallery"
    gallery_camera = next(iter(gallery_cameras))
    if held_camera == "rpi" and gallery_camera == "phone":
        return "cross_camera_phone_gallery"
    if held_camera == "phone" and gallery_camera == "rpi":
        return "cross_camera_rpi_gallery"
    return "same_camera"


# ---------------------------------------------------------------------------
# Gallery sampling
# ---------------------------------------------------------------------------

def _sample_gallery(
    class_to_sample_indices: Dict[int, List[int]],
    sample_locations: List[str],
    held_out_loc: str,
    k: int,
    rng: random.Random,
    gallery_excluded_idx: frozenset = frozenset(),
) -> Tuple[List[int], List[int]]:
    """Sample k gallery images per class, excluding held-out location.

    Falls back to the full class image pool when fewer than k images exist
    outside the held-out location (option A: always include all 13 classes).

    ``gallery_excluded_idx`` holds sample indices barred from the gallery by a
    ``mode: gallery`` (or ``both``) cell exclusion; they are removed from the
    pool entirely (including the fallback pool) so they never train a prototype.

    Returns:
        (gallery_sample_indices, gallery_labels) — parallel lists.
    """
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    for cls_i, idxs in sorted(class_to_sample_indices.items()):
        pool_full = [i for i in idxs if i not in gallery_excluded_idx]
        outside   = [i for i in pool_full if sample_locations[i] != held_out_loc]
        pool = outside if len(outside) >= k else pool_full
        if not pool:
            continue   # no gallery-eligible images (fully excluded class)
        chosen = rng.sample(pool, min(k, len(pool)))
        gal_idx.extend(chosen)
        gal_lbl.extend([cls_i] * len(chosen))
    return gal_idx, gal_lbl


def _gallery_audit(
    class_to_sample_indices: Dict[int, List[int]],
    sample_locations: List[str],
    held_out_loc: str,
    k: int,
    class_names: List[str],
    gallery_excluded_idx: frozenset = frozenset(),
) -> Dict[str, Dict]:
    """Seed-independent description of each class's gallery pool for this fold.

    A narrow gallery (few images / few locations outside the held-out site, or
    a fallback that has to reuse the held-out location) is a prime suspect when
    a species generalises poorly, so we record it per fold for debugging.

    ``gallery_excluded_idx`` (cells excluded from the gallery) is filtered out
    first, so the audit reflects the pool actually available to the sampler.
    """
    audit: Dict[str, Dict] = {}
    for cls_i, idxs in class_to_sample_indices.items():
        idxs = [i for i in idxs if i not in gallery_excluded_idx]
        outside = [i for i in idxs if sample_locations[i] != held_out_loc]
        locs_outside = sorted({sample_locations[i] for i in outside})
        audit[class_names[cls_i]] = {
            "n_total": len(idxs),
            "n_outside_heldout": len(outside),
            "used_fallback": len(outside) < k,   # had to dip into held-out pool
            "n_gallery_locations": len(locs_outside),
            "gallery_locations": locs_outside,
        }
    return audit


# ---------------------------------------------------------------------------
# Per-fold classifier setup (operates on pre-extracted embeddings)
# ---------------------------------------------------------------------------

def _compute_ss_prototypes(
    gallery_emb: torch.Tensor,
    gallery_labels: torch.Tensor,
    n_classes: int,
) -> torch.Tensor:
    """Compute L2-normalised class centroids from gallery embeddings."""
    D = gallery_emb.shape[1]
    prototypes = torch.zeros(n_classes, D)
    for c in range(n_classes):
        mask = gallery_labels == c
        if mask.any():
            prototypes[c] = gallery_emb[mask].mean(dim=0)
    return F.normalize(prototypes, p=2, dim=1)  # (n_classes, D)


def _train_linear_head(
    gallery_emb: torch.Tensor,
    gallery_labels: torch.Tensor,
    n_classes: int,
    device: torch.device,
    n_steps: int,
    lr: float,
    weight_decay: float,
) -> nn.Linear:
    """Train a fresh linear head on gallery embeddings."""
    D = gallery_emb.shape[1]
    head = nn.Linear(D, n_classes).to(device)
    nn.init.xavier_uniform_(head.weight)
    nn.init.zeros_(head.bias)
    g   = gallery_emb.to(device)
    lbl = gallery_labels.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=weight_decay)
    head.train()
    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(head(g), lbl).backward()
        opt.step()
    head.eval()
    return head


# ---------------------------------------------------------------------------
# Aggregated group prediction
# ---------------------------------------------------------------------------

def _sample_query_groups(
    indices: List[int],
    n_query: int,
    min_image_draws: int,
    rng: random.Random,
) -> List[List[int]]:
    """Generate query groups so every image appears in at least min_image_draws groups.

    Strategy for n_images >= n_query:
      Concatenate min_image_draws independent random permutations of the index
      pool into one schedule (each image appears exactly min_image_draws times),
      then partition the schedule into groups of n_query. The last group is
      padded with random samples if the schedule length is not divisible by
      n_query. Result: ceil(n_images * min_image_draws / n_query) groups, each
      of size n_query, with every image guaranteed to appear in at least
      min_image_draws groups (possibly one more due to padding).

    Strategy for n_images < n_query:
      A single group cannot be filled without reuse. Draw min_image_draws
      groups, each sampling n_query images with replacement from the pool.
    """
    n_images = len(indices)

    if n_images < n_query:
        return [rng.choices(indices, k=n_query) for _ in range(min_image_draws)]

    # Build schedule: min_image_draws independent permutations concatenated.
    schedule: List[int] = []
    for _ in range(min_image_draws):
        perm = list(indices)
        rng.shuffle(perm)
        schedule.extend(perm)

    # Partition into groups of n_query, padding the last group if needed.
    groups: List[List[int]] = []
    for i in range(0, len(schedule), n_query):
        group = schedule[i : i + n_query]
        if len(group) < n_query:
            group = group + rng.choices(indices, k=n_query - len(group))
        groups.append(group)
    return groups


def _predict_group(
    group_sample_indices: List[int],
    all_emb: torch.Tensor,
    classifier_type: str,
    prototypes: Optional[torch.Tensor],
    head: Optional[nn.Linear],
    device: torch.device,
) -> Tuple[int, np.ndarray]:
    """Average group embeddings, classify, return (predicted_class, probs).

    ``probs`` is a (n_classes,) numpy array of softmax probabilities. For LP it
    is softmax over the linear logits; for SimpleShot it is softmax over cosine
    similarities to each prototype (flatter than LP — treat SS "confidence" as a
    relative, not absolute, measure). Predicted class = argmax(probs).
    """
    group_emb = all_emb[group_sample_indices]                          # (g, D)
    avg_emb   = F.normalize(group_emb.mean(dim=0, keepdim=True), p=2, dim=1)  # (1, D)
    if classifier_type == "simpleshot":
        logits = avg_emb @ prototypes.t()                              # type: ignore[union-attr]
    else:
        with torch.no_grad():
            logits = head(avg_emb.to(device)).cpu()                    # type: ignore[misc]
    probs = F.softmax(logits, dim=1).squeeze(0).numpy()
    pred  = int(probs.argmax())
    return pred, probs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_lolo")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_lolo",
        log_file=log_dir / "eval_lolo.log",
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

    # ── Species-flag exclusion set (loaded from annotated.json) ───────────
    # A wrong species label corrupts the prototype it joins AND makes the query
    # ground-truth unreliable, so flagged images are dropped from the WHOLE
    # dataset before feature extraction. Empty exclude list => keep everything
    # (reproduces the original pre-exclusion runs) and we never touch the export.
    exclude_flags = set(cfg.lolo.get("exclude_species_flags", []))
    flag_map: Dict[str, str] = {}
    flagged_keys: set = set()
    flag_breakdown: Dict[str, int] = {}
    if exclude_flags:
        annotated_json = _resolve_annotated_json(cfg)
        flag_map = _load_flag_map(annotated_json)
        flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
        flag_breakdown = {
            f: sum(1 for v in flag_map.values() if v == f)
            for f in sorted(set(flag_map.values()))
        }
        logger.info(
            f"Species flags in export ({annotated_json}): {flag_breakdown}; "
            f"excluding {len(flagged_keys)} image(s) flagged {sorted(exclude_flags)}."
        )
    else:
        logger.info("exclude_species_flags is empty -- keeping all images (no flag exclusion).")

    # ── Query shot-type (part) labels — descriptive only ─────────────────
    # Load primary_part annotations so each cell can report the morphological
    # mix of its query images. Best-effort and independent of flag exclusion:
    # this only adds a descriptive field, it never changes which images are
    # dropped. If the export is missing, the field is simply omitted.
    part_map: Dict[str, str] = {}
    try:
        part_map = _load_part_map(_resolve_annotated_json(cfg))
        logger.info(f"Part labels for query composition: {len(part_map)} images.")
    except FileNotFoundError:
        logger.warning(
            "annotated.json not found -- query part composition will be omitted."
        )

    # ── Per-cell (species x location) exclusion ──────────────────────────
    # mode=both cells are dropped from the dataset alongside the flagged images
    # (below). mode=gallery / mode=query cells stay in the dataset but are
    # filtered out of the gallery pool / query set respectively (built after the
    # restriction, once sample indices are final).
    exclude_cells = _parse_exclude_cells(cfg)
    both_cells, gallery_cells, query_cells = _cell_keys_by_mode(exclude_cells)
    if exclude_cells:
        logger.info(
            f"Per-cell exclusions ({len(exclude_cells)}): "
            f"{len(both_cells)} drop(both), {len(gallery_cells)} gallery-only, "
            f"{len(query_cells)} query-only."
        )

    # ── Dataset (all 13 classes) ─────────────────────────────────────────
    manifest    = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}
    # Dataset-level per-cell exclusion (configs/dataset/bamboo.yaml `exclude_cells`).
    # Dropped ENTIRELY at discovery — before any cache mapping — so the cell's
    # images never enter the gallery, the query set, or the centering stats. This
    # is independent of (and complementary to) lolo.exclude_cells, which supports
    # gallery-only / query-only roles post-discovery.
    dataset_exclude_cells = cfg.dataset.get("exclude_cells", None)
    dataset_exclude_cells = (
        OmegaConf.to_container(dataset_exclude_cells, resolve=True)
        if dataset_exclude_cells is not None else []
    ) or []
    if dataset_exclude_cells:
        logger.info(
            f"Dataset-level exclude_cells ({len(dataset_exclude_cells)}): "
            f"{dataset_exclude_cells} — dropped at discovery."
        )
    dataset = FewShotDataset(
        root=cfg.dataset.root,
        transform=get_eval_transform(cfg.dataset.image_size),
        manifest_path=manifest,
        split="all",
        class_split=class_split,
        cache_in_memory=cfg.dataset.get("cache_in_memory", False),
        cache_resize=cfg.dataset.get("cache_resize", 256),
        num_workers=cfg.dataset.get("num_workers", 0),
        precomputed_cache=cfg.dataset.get("precomputed_cache", None),
        exclude_cells=dataset_exclude_cells,
    )
    logger.info(f"Dataset (pre-exclusion): {dataset}")

    # ── Audit excluded cells against the full (pre-restriction) image set ──
    # Records how many images each referenced cell holds (for the result file)
    # and flags typo'd cells that match nothing, before any images are dropped.
    all_present_cells = {(loc, sp) for _, _, sp, loc in dataset.samples}
    cell_image_counts: Dict[str, int] = {}
    for _, _, sp, loc in dataset.samples:
        if (loc, sp) in both_cells or (loc, sp) in gallery_cells or (loc, sp) in query_cells:
            cell_image_counts[f"{loc}/{sp}"] = cell_image_counts.get(f"{loc}/{sp}", 0) + 1
    referenced_cells = {(c["location"], c["species"]) for c in exclude_cells}
    unknown_cells = sorted(referenced_cells - all_present_cells)
    if unknown_cells:
        logger.warning(
            f"exclude_cells references {len(unknown_cells)} cell(s) not present in "
            f"the dataset (check spelling): {unknown_cells}"
        )

    # ── Drop species-flagged (mislabelled) images + mode=both cells ───────
    # Before feature extraction so dropped images never enter the gallery, the
    # query set, or the SimpleShot centering statistics.
    n_flagged_excluded = 0
    n_cell_dropped = 0
    if flagged_keys or both_cells:
        keep = [
            i
            for i, (path_str, _, species, location) in enumerate(dataset.samples)
            if _composite_key(location, species, Path(path_str).name) not in flagged_keys
            and (location, species) not in both_cells
        ]
        n_flagged_excluded = sum(
            1 for (path_str, _, species, location) in dataset.samples
            if _composite_key(location, species, Path(path_str).name) in flagged_keys
        )
        n_cell_dropped = sum(
            1 for (_, _, species, location) in dataset.samples
            if (location, species) in both_cells
        )
        dataset.restrict_to_indices(keep)
        logger.info(
            f"Removed {n_flagged_excluded} species-flagged + {n_cell_dropped} "
            f"mode=both cell image(s) (overlap counted in both); dataset now "
            f"{len(dataset.samples)} images, {len(dataset.classes)} classes."
        )
        if len(dataset.classes) != len(class_split["all"]):
            logger.warning(
                f"Exclusion changed the class set! classes now: {dataset.classes}"
            )

    n_classes  = len(dataset.classes)
    class_names: List[str] = dataset.classes  # index == label

    sample_locations = [loc for _, _, _, loc in dataset.samples]
    sample_labels    = [lbl for _, lbl, _, _ in dataset.samples]

    # Per-sample morphological part (or None when unlabelled / no export),
    # aligned row-for-row with dataset.samples. Used to report the query
    # shot-type mix per cell; None when part labels were unavailable.
    sample_parts: Optional[List[Optional[str]]] = (
        [
            part_map.get(_composite_key(loc, sp, Path(p).name))
            for p, _, sp, loc in dataset.samples
        ]
        if part_map else None
    )

    # ── Resolve mode=gallery / mode=query cells to sample-index sets ──────
    # Indices are positions in the (post-restriction) dataset, so they align
    # row-for-row with the embedding tensor extracted below.
    gallery_excluded_idx: frozenset = frozenset(
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in gallery_cells
    )
    query_excluded_idx: frozenset = frozenset(
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in query_cells
    )
    if gallery_excluded_idx or query_excluded_idx:
        logger.info(
            f"Cell exclusion (kept in dataset): {len(gallery_excluded_idx)} image(s) "
            f"barred from gallery, {len(query_excluded_idx)} image(s) barred from query."
        )

    class_to_sample_indices: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(sample_labels):
        class_to_sample_indices[lbl].append(i)

    location_to_sample_indices: Dict[str, List[int]] = defaultdict(list)
    for i, loc in enumerate(sample_locations):
        location_to_sample_indices[loc].append(i)

    all_locations = sorted(location_to_sample_indices.keys())
    logger.info(f"Locations ({len(all_locations)}): {all_locations}")

    rpi_prefixes: List[str] = list(cfg.lolo.get("rpi_location_prefixes", []))
    camera_map   = _build_camera_map(all_locations, rpi_prefixes)
    rpi_locs     = [l for l, c in camera_map.items() if c == "rpi"]
    phone_locs   = [l for l, c in camera_map.items() if c == "phone"]
    logger.info(f"Camera map: {len(rpi_locs)} RPi locations, {len(phone_locs)} phone locations")

    # ── Self-contained dataset metadata (embedded in results JSON) ─────────
    # Computed from the EXACT image set this run used (post flag-exclusion) so a
    # downstream visualisation script never needs annotated.json or the dataset.
    species_locations: Dict[str, set] = {c: set() for c in class_names}
    per_location_species: Dict[str, Dict[str, int]] = {loc: {} for loc in all_locations}
    for _, _lbl, species, location in dataset.samples:
        species_locations[species].add(location)
        per_location_species[location][species] = per_location_species[location].get(species, 0) + 1
    single_location_species = sorted(s for s, locs in species_locations.items() if len(locs) == 1)

    dataset_metadata = {
        "root": str(cfg.dataset.root),
        "image_size": int(cfg.dataset.get("image_size", 224)),
        "n_samples_used": len(dataset.samples),
        "n_classes": n_classes,
        "n_locations": len(all_locations),
        "class_names": class_names,
        "locations": all_locations,
        "per_species_total": {
            class_names[c]: len(class_to_sample_indices[c]) for c in range(n_classes)
        },
        "per_location_count": {
            loc: len(location_to_sample_indices[loc]) for loc in all_locations
        },
        "per_location_species": per_location_species,
        "species_location_count": {s: len(locs) for s, locs in species_locations.items()},
        "single_location_species": single_location_species,
        "location_camera_type": camera_map,
    }
    excluded_images = [
        {
            "location":     _split_composite_key(k)[0],
            "species":      _split_composite_key(k)[1],
            "filename":     _split_composite_key(k)[2],
            "species_flag": flag_map[k],
        }
        for k in sorted(flagged_keys)
    ]

    # ── Config ───────────────────────────────────────────────────────────
    classifier_type  = cfg.evaluation.classifier
    ecfg             = cfg.evaluation
    lolo_cfg         = cfg.lolo
    k_shot           = int(lolo_cfg.k_shot)
    gallery_seed     = int(lolo_cfg.get("gallery_seed", cfg.seed))
    # gallery_seeds: list of RNG seeds for gallery sampling.  Each seed
    # produces an independent gallery draw per fold; results are averaged.
    # Falls back to [gallery_seed] for a single-draw run (original behaviour).
    _raw_seeds = lolo_cfg.get("gallery_seeds", None)
    gallery_seeds: List[int] = (
        [int(s) for s in _raw_seeds] if _raw_seeds else [gallery_seed]
    )
    n_gallery_seeds  = len(gallery_seeds)
    n_query          = int(lolo_cfg.get("n_query", 10))
    min_image_draws  = int(lolo_cfg.get("min_image_draws", 3))

    # ── Backbone ─────────────────────────────────────────────────────────
    embedding_net = _load_backbone(cfg, device)

    # ── Camera profiles ───────────────────────────────────────────────────
    raw_profiles = list(cfg.get("camera_profiles", [{"name": "clean"}]))
    profile_names: List[str] = [p["name"] for p in raw_profiles]
    if "clean" not in profile_names:
        raw_profiles.insert(0, {"name": "clean"})
        profile_names.insert(0, "clean")
    logger.info(f"Camera profiles ({len(profile_names)}): {profile_names}")

    # ── Extract features for every profile ───────────────────────────────
    # Gallery always uses clean embeddings.
    # Query uses per-profile embeddings — one extraction pass per profile.
    profile_emb: Dict[str, torch.Tensor] = {}

    def _normalise(raw: torch.Tensor) -> torch.Tensor:
        if classifier_type == "simpleshot" and ecfg.get("use_centering", True):
            return F.normalize(raw - raw.mean(dim=0), p=2, dim=1)
        return F.normalize(raw, p=2, dim=1)

    num_workers = int(cfg.dataset.get("num_workers", 0))

    for profile_cfg in raw_profiles:
        pname = profile_cfg["name"]
        if pname == "clean":
            logger.info("Extracting clean features...")
            t0  = time.time()
            raw = _extract_raw_features(
                dataset, embedding_net.backbone, device,
                batch_size=64, num_workers=num_workers,
            )
            logger.info(f"  done in {time.time()-t0:.1f}s  shape={tuple(raw.shape)}")
        else:
            logger.info(f"Extracting features for profile '{pname}'...")
            aug_dataset = FewShotDataset(
                root=cfg.dataset.root,
                transform=get_camera_augmented_eval_transform(
                    dict(profile_cfg), cfg.dataset.image_size
                ),
                manifest_path=cfg.dataset.validation.get("manifest_path", None),
                split="all",
                class_split={k: list(v) for k, v in cfg.dataset.class_split.items()},
                cache_in_memory=False,
                precomputed_cache=None,
                # Same discovery-time cell drop as the clean dataset, so the
                # augmented embeddings stay row-for-row aligned (guard below).
                exclude_cells=dataset_exclude_cells,
            )
            # Apply the SAME species-flag exclusion so augmented embeddings stay
            # row-for-row aligned with the clean (gallery) embeddings.
            if flagged_keys:
                aug_dataset.restrict_to_indices(_flag_keep_indices(aug_dataset, flagged_keys))
            if len(aug_dataset.samples) != len(sample_labels):
                raise RuntimeError(
                    f"Profile '{pname}' dataset has {len(aug_dataset.samples)} samples "
                    f"but clean has {len(sample_labels)} -- embeddings would misalign. "
                    "Check that the augmented dataset discovers the same images."
                )
            t0  = time.time()
            raw = _extract_raw_features(
                aug_dataset, embedding_net.backbone, device,
                batch_size=64, num_workers=num_workers,
            )
            logger.info(f"  done in {time.time()-t0:.1f}s")
        profile_emb[pname] = _normalise(raw)

    all_emb_clean = profile_emb["clean"]   # used for gallery in every fold

    # ── Global debug accumulators (per profile) ───────────────────────────
    # Confusion counts summed over folds x seeds x query groups (true -> pred).
    global_conf: Dict[str, np.ndarray] = {
        pn: np.zeros((n_classes, n_classes), dtype=np.int64) for pn in profile_names
    }
    # Confidence sums split by correctness, for confident-wrong diagnosis.
    conf_stats: Dict[str, Dict[str, float]] = {
        pn: {
            "correct_n": 0.0, "correct_conf": 0.0, "correct_true_prob": 0.0,
            "wrong_n": 0.0,   "wrong_conf": 0.0,   "wrong_true_prob": 0.0,
        }
        for pn in profile_names
    }
    # Most-confident wrong predictions (kept unbounded, trimmed before save).
    confident_wrong: Dict[str, List[Dict]] = {pn: [] for pn in profile_names}
    CONFIDENT_WRONG_KEEP = 50

    # ── LOLO fold loop ───────────────────────────────────────────────────
    logger.info(
        f"\nLOLO: {len(all_locations)} folds  k={k_shot}  "
        f"classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  profiles={profile_names}  "
        f"gallery_seeds={gallery_seeds} (n={n_gallery_seeds})"
    )

    # per_location_results[location]["per_profile"][profile_name] = {accuracy, ...}
    per_location_results: Dict[str, Dict] = {}
    t_start = time.time()

    for fold_idx, held_out_loc in enumerate(all_locations):
        query_idxs = location_to_sample_indices[held_out_loc]
        # Drop mode=query cells from the held-out location's query set.
        if query_excluded_idx:
            query_idxs = [i for i in query_idxs if i not in query_excluded_idx]
        if not query_idxs:
            continue

        # ── Single-location species: skip from query ──────────────────
        single_loc_classes: set = {
            cls_i for cls_i, idxs in class_to_sample_indices.items()
            if not any(sample_locations[i] != held_out_loc for i in idxs)
        }

        # ── Query groups: built ONCE per fold, fixed across all gallery seeds.
        # Seeded by cfg.seed + fold offset (independent of gallery_seed) so
        # that varying gallery_seeds doesn't change which query images are
        # evaluated — only which gallery images are used to build prototypes.
        query_rng = random.Random(cfg.seed + fold_idx * 10_000)
        query_groups_by_cls: Dict[int, List[List[int]]] = {}
        for cls_i, cls_name in enumerate(class_names):
            sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
            if sp_query and cls_i not in single_loc_classes:
                query_groups_by_cls[cls_i] = _sample_query_groups(
                    sp_query, n_query, min_image_draws, query_rng
                )

        # Per-fold confusion (per profile): true -> pred, summed over seeds/groups.
        fold_conf: Dict[str, np.ndarray] = {
            pn: np.zeros((n_classes, n_classes), dtype=np.int64) for pn in profile_names
        }

        # ── Multiple gallery draws ────────────────────────────────────
        # For each gallery seed: sample gallery → fit classifier → predict.
        # Results are averaged across seeds at the end.
        #   seed_results[seed_idx][pname] = {accuracy, n_correct, n_groups, per_species}
        seed_results: List[Dict[str, Dict]] = []
        first_gal_idx: List[int] = []   # used for camera-type annotation (seed 0 only)

        for seed_idx, gseed in enumerate(gallery_seeds):
            gal_rng = random.Random(gseed + fold_idx)
            gal_idx, gal_lbl = _sample_gallery(
                class_to_sample_indices, sample_locations, held_out_loc, k_shot, gal_rng,
                gallery_excluded_idx=gallery_excluded_idx,
            )
            if seed_idx == 0:
                first_gal_idx = gal_idx

            gallery_emb    = all_emb_clean[gal_idx]
            gallery_labels = torch.tensor(gal_lbl, dtype=torch.long)

            # Fit classifier on this gallery draw
            if classifier_type == "simpleshot":
                prototypes: Optional[torch.Tensor] = _compute_ss_prototypes(
                    gallery_emb, gallery_labels, n_classes
                )
                head: Optional[nn.Linear] = None
            else:
                head = _train_linear_head(
                    gallery_emb, gallery_labels, n_classes, device,
                    n_steps=int(ecfg.get("probe_n_steps", 100)),
                    lr=float(ecfg.get("probe_lr", 0.01)),
                    weight_decay=float(ecfg.get("probe_weight_decay", 1e-3)),
                )
                prototypes = None

            this_seed_profiles: Dict[str, Dict] = {}
            for pname in profile_names:
                query_emb = profile_emb[pname]

                n_correct_total = 0
                n_groups_total  = 0
                per_species: Dict[str, Dict] = {}

                for cls_i, cls_name in enumerate(class_names):
                    sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
                    if not sp_query:
                        continue
                    if cls_i in single_loc_classes:
                        per_species[cls_name] = {
                            "skipped": True, "reason": "single_location_species"
                        }
                        continue

                    groups       = query_groups_by_cls[cls_i]
                    n_correct_sp = 0
                    for group in groups:
                        pred, probs = _predict_group(
                            group, query_emb, classifier_type, prototypes, head, device
                        )
                        correct = pred == cls_i
                        n_correct_sp += int(correct)

                        # ── Debug accumulation ───────────────────────
                        global_conf[pname][cls_i, pred] += 1
                        fold_conf[pname][cls_i, pred]   += 1
                        conf      = float(probs[pred])
                        true_prob = float(probs[cls_i])
                        cs = conf_stats[pname]
                        if correct:
                            cs["correct_n"]         += 1
                            cs["correct_conf"]      += conf
                            cs["correct_true_prob"] += true_prob
                        else:
                            cs["wrong_n"]         += 1
                            cs["wrong_conf"]      += conf
                            cs["wrong_true_prob"] += true_prob
                            confident_wrong[pname].append({
                                "location":   held_out_loc,
                                "true":       cls_name,
                                "pred":       class_names[pred],
                                "confidence": round(conf, 4),
                                "true_prob":  round(true_prob, 4),
                                "seed":       gseed,
                            })

                    n_groups = len(groups)
                    per_species[cls_name] = {
                        "n_images":  len(sp_query),
                        "n_groups":  n_groups,
                        "n_correct": n_correct_sp,
                        "accuracy":  n_correct_sp / n_groups,
                    }
                    n_correct_total += n_correct_sp
                    n_groups_total  += n_groups

                this_seed_profiles[pname] = {
                    "accuracy":  n_correct_total / n_groups_total if n_groups_total else 0.0,
                    "n_correct": n_correct_total,
                    "n_groups":  n_groups_total,
                    "per_species": per_species,
                }
            seed_results.append(this_seed_profiles)

        # ── Average across gallery seeds ──────────────────────────────
        per_profile: Dict[str, Dict] = {}
        for pname in profile_names:
            seed_accs = [sr[pname]["accuracy"] for sr in seed_results]
            avg_acc   = float(np.mean(seed_accs))
            std_acc   = float(np.std(seed_accs)) if n_gallery_seeds > 1 else 0.0

            # Average per-species accuracy and n_correct across seeds.
            # n_groups is identical across seeds (query groups are fixed).
            avg_per_species: Dict[str, Dict] = {}
            for cls_name in class_names:
                sp_entries = [
                    sr[pname]["per_species"][cls_name]
                    for sr in seed_results
                    if cls_name in sr[pname]["per_species"]
                ]
                if not sp_entries:
                    continue
                if sp_entries[0].get("skipped"):
                    avg_per_species[cls_name] = sp_entries[0]
                    continue
                sp_accs = [e["accuracy"] for e in sp_entries]
                avg_per_species[cls_name] = {
                    "n_images":    sp_entries[0]["n_images"],
                    "n_groups":    sp_entries[0]["n_groups"],
                    "n_correct":   float(np.mean([e["n_correct"] for e in sp_entries])),
                    "accuracy":    float(np.mean(sp_accs)),
                    "accuracy_std": float(np.std(sp_accs)) if n_gallery_seeds > 1 else 0.0,
                    # Raw per-seed accuracy/n_correct for this species at this fold.
                    # n_groups is fixed across seeds (query groups don't change; only
                    # the gallery draw varies), so storing the raw per-seed values lets
                    # a downstream script recover BOTH the pooled mean (sum correct /
                    # sum groups) and the seed mean +/- std (spread across gallery draws)
                    # at the species and species x location level without a rerun.
                    "per_seed": [
                        {"seed": gseed, "n_correct": e["n_correct"], "accuracy": e["accuracy"]}
                        for gseed, e in zip(gallery_seeds, sp_entries)
                    ] if n_gallery_seeds > 1 else None,
                }

            n_groups_total = int(np.mean([sr[pname]["n_groups"] for sr in seed_results]))
            per_profile[pname] = {
                "accuracy":      avg_acc,
                "accuracy_std":  std_acc,
                "n_seeds":       n_gallery_seeds,
                "n_correct":     float(np.mean([sr[pname]["n_correct"] for sr in seed_results])),
                "n_samples":     n_groups_total,
                "per_species":   avg_per_species,
                # true -> pred counts for this fold (summed over seeds & groups)
                "confusion_matrix": fold_conf[pname].tolist(),
                # Per-seed breakdown for debugging gallery sensitivity
                "per_seed": [
                    {"seed": gseed, "accuracy": sr[pname]["accuracy"]}
                    for gseed, sr in zip(gallery_seeds, seed_results)
                ] if n_gallery_seeds > 1 else None,
            }

        # Query shot-type (part) mix per species at this held-out location.
        # Computed from the post-exclusion query_idxs (exact integer counts —
        # the query images are fixed across gallery seeds). Empty when part
        # labels were unavailable. Images with no part label fall under
        # "unlabelled" (emitted only when present).
        query_composition: Dict[str, Dict[str, int]] = {}
        if sample_parts is not None:
            for cls_i, cls_name in enumerate(class_names):
                sp_q = [i for i in query_idxs if sample_labels[i] == cls_i]
                if not sp_q:
                    continue
                comp = {p: 0 for p in PARTS}
                unlabelled = 0
                for i in sp_q:
                    part = sample_parts[i]
                    if part in comp:
                        comp[part] += 1
                    else:
                        unlabelled += 1
                if unlabelled:
                    comp["unlabelled"] = unlabelled
                query_composition[cls_name] = comp

        fold_camera = _fold_camera_type(held_out_loc, first_gal_idx, sample_locations, camera_map)
        per_location_results[held_out_loc] = {
            "held_out_camera":   camera_map.get(held_out_loc, "unknown"),
            "fold_camera_type":  fold_camera,
            "n_skipped_species": len(single_loc_classes),
            "skipped_species":   sorted(class_names[c] for c in single_loc_classes),
            "gallery_audit":     _gallery_audit(
                class_to_sample_indices, sample_locations, held_out_loc, k_shot, class_names,
                gallery_excluded_idx=gallery_excluded_idx,
            ),
            "query_composition": query_composition,
            "per_profile":       per_profile,
        }

        clean_acc = per_profile["clean"]["accuracy"]
        clean_std = per_profile["clean"]["accuracy_std"]
        seed_note = f" +/-{clean_std:.3f}" if n_gallery_seeds > 1 else ""
        skipped_note = (
            f"  [{len(single_loc_classes)} skipped]" if single_loc_classes else ""
        )
        logger.info(
            f"  [{fold_idx+1:>2}/{len(all_locations)}] {held_out_loc:<35s}  "
            f"clean={clean_acc:.3f}{seed_note}{skipped_note}"
        )

    # ── Aggregate summaries (per profile) ───────────────────────────────
    elapsed = time.time() - t_start

    def _build_summary(pname: str) -> Dict:
        loc_accs = [
            v["per_profile"][pname]["accuracy"]
            for v in per_location_results.values()
            if pname in v["per_profile"]
        ]
        # Pool per-species accuracy across all locations for this profile.
        # n_correct is a float (mean across gallery seeds) — that's fine for
        # the ratio; n_groups is fixed (query groups don't change across seeds).
        sp_correct: Dict[str, float] = {c: 0.0 for c in class_names}
        sp_total:   Dict[str, int]   = {c: 0 for c in class_names}
        for loc_data in per_location_results.values():
            if pname not in loc_data["per_profile"]:
                continue
            for cls_name, sp in loc_data["per_profile"][pname]["per_species"].items():
                if sp.get("skipped"):
                    continue
                sp_correct[cls_name] += sp["n_correct"]
                sp_total[cls_name]   += sp["n_groups"]

        # Confidence diagnostics: confident-wrong (high conf, wrong) points at
        # systematic confusion / label issues; low-conf-wrong points at hard
        # decision boundaries. Means are over (folds x seeds x groups).
        cs = conf_stats[pname]
        def _mean(num: float, den: float) -> Optional[float]:
            return float(num / den) if den else None
        confidence_diagnostics = {
            "correct": {
                "n": int(cs["correct_n"]),
                "mean_confidence": _mean(cs["correct_conf"], cs["correct_n"]),
                "mean_true_prob":  _mean(cs["correct_true_prob"], cs["correct_n"]),
            },
            "incorrect": {
                "n": int(cs["wrong_n"]),
                "mean_confidence": _mean(cs["wrong_conf"], cs["wrong_n"]),
                "mean_true_prob":  _mean(cs["wrong_true_prob"], cs["wrong_n"]),
            },
            "note": (
                "confidence = softmax prob of predicted class; true_prob = "
                "softmax prob of the true class. SimpleShot softmaxes cosine "
                "sims (flatter than LP logits) -- treat SS confidence as relative."
            ),
        }

        # Top confident-wrong records (most confident mistakes first).
        cw = sorted(confident_wrong[pname], key=lambda r: r["confidence"], reverse=True)

        return {
            "mean_accuracy": float(np.mean(loc_accs)),
            "std_accuracy":  float(np.std(loc_accs)),
            "min_accuracy":  float(min(loc_accs)),
            "max_accuracy":  float(max(loc_accs)),
            "n_locations":   len(loc_accs),
            "n_gallery_seeds": n_gallery_seeds,
            "per_species_accuracy": {
                c: (sp_correct[c] / sp_total[c] if sp_total[c] > 0 else None)
                for c in class_names
            },
            # true -> pred counts pooled over all folds x seeds x groups
            "confusion_matrix": global_conf[pname].tolist(),
            "confidence_diagnostics": confidence_diagnostics,
            "confident_wrong": cw[:CONFIDENT_WRONG_KEEP],
        }

    summaries_by_profile: Dict[str, Dict] = {
        pname: _build_summary(pname) for pname in profile_names
    }

    # ── Camera-stratified sub-summaries (clean profile only) ─────────────
    camera_subsets: Dict[str, Dict] = {}
    for fold_type in ("cross_camera_phone_gallery", "same_camera", "mixed_gallery"):
        subset_locs = [
            loc for loc, v in per_location_results.items()
            if v["fold_camera_type"] == fold_type
        ]
        if not subset_locs:
            continue
        cam_accs_by_profile: Dict[str, List[float]] = {pn: [] for pn in profile_names}
        for loc in subset_locs:
            for pn in profile_names:
                if pn in per_location_results[loc]["per_profile"]:
                    cam_accs_by_profile[pn].append(
                        per_location_results[loc]["per_profile"][pn]["accuracy"]
                    )
        camera_subsets[fold_type] = {
            "n_folds":   len(subset_locs),
            "locations": subset_locs,
            "per_profile": {
                pn: {
                    "mean_accuracy": float(np.mean(accs)),
                    "std_accuracy":  float(np.std(accs)),
                    "min_accuracy":  float(min(accs)),
                    "max_accuracy":  float(max(accs)),
                }
                for pn, accs in cam_accs_by_profile.items() if accs
            },
        }

    # ── Log summary table ────────────────────────────────────────────────
    logger.info(
        f"\nLOLO summary  ({len(per_location_results)} locations, "
        f"k={k_shot}, n_query={n_query}, elapsed={elapsed:.1f}s)"
    )
    header = f"  {'profile':<25s}  {'mean':>7}  {'+/-std':>7}  {'min':>7}  {'max':>7}"
    logger.info(header)
    logger.info("  " + "-" * 57)
    for pname in profile_names:
        s = summaries_by_profile[pname]
        logger.info(
            f"  {pname:<25s}  {s['mean_accuracy']:.4f}  "
            f"{s['std_accuracy']:.4f}  {s['min_accuracy']:.4f}  {s['max_accuracy']:.4f}"
        )

    logger.info(f"\nPer-species accuracy (pooled, clean profile):")
    for cls_name in class_names:
        acc = summaries_by_profile["clean"]["per_species_accuracy"][cls_name]
        logger.info(f"  {cls_name:<25s} {f'{acc:.4f}' if acc is not None else 'N/A':>7}")

    # Per-species top confusion (clean) — the single class each true species is
    # most often mistaken for. Fast read on what's driving the errors.
    logger.info(f"\nTop confusion per species (clean, true -> most-frequent-wrong-pred):")
    clean_conf = global_conf["clean"]
    for cls_i, cls_name in enumerate(class_names):
        row = clean_conf[cls_i].copy()
        total = int(row.sum())
        if total == 0:
            continue
        row[cls_i] = 0   # ignore correct predictions
        wrong_total = int(row.sum())
        if wrong_total == 0:
            logger.info(f"  {cls_name:<25s} no errors")
            continue
        top_pred = int(row.argmax())
        logger.info(
            f"  {cls_name:<25s} -> {class_names[top_pred]:<22s} "
            f"({row[top_pred]}/{wrong_total} errors, {row[top_pred]/total:.0%} of all groups)"
        )

    # ── Save results ─────────────────────────────────────────────────────
    results = {
        "experiment_name":      cfg.experiment_name,
        "script":               "eval_lolo.py",
        "timestamp":            datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds":      round(elapsed, 1),
        "backbone":             cfg.model.backbone,
        "backbone_checkpoint":  str(cfg.get("backbone_checkpoint", "off-the-shelf")),
        "classifier":           classifier_type,
        "k_shot":               k_shot,
        "n_query":              n_query,
        "min_image_draws":      min_image_draws,
        "gallery_seeds":        gallery_seeds,
        "n_gallery_seeds":      n_gallery_seeds,
        "n_classes":            n_classes,
        "class_names":          class_names,
        "profile_names":        profile_names,
        # Mislabelled-image exclusion (auditable straight from the result file)
        "exclude_species_flags": sorted(exclude_flags),
        "flag_breakdown":        flag_breakdown,
        "n_flagged_excluded":    n_flagged_excluded,
        "excluded_images":       excluded_images,
        # Per-cell (species x location) exclusion (auditable from the result file)
        "exclude_cells":         exclude_cells,
        # Dataset-level cell exclusion (configs/dataset/bamboo.yaml), dropped at
        # discovery — distinct from the lolo.exclude_cells above.
        "dataset_exclude_cells": dataset_exclude_cells,
        "cell_exclusion_summary": {
            "n_both_dropped_cells": len(both_cells),
            "n_gallery_only_cells": len(gallery_cells),
            "n_query_only_cells":   len(query_cells),
            "n_cell_images_dropped": n_cell_dropped,
            "cell_image_counts":    cell_image_counts,
            "unknown_cells":        [list(c) for c in unknown_cells],
        },
        # Self-contained description of the exact image set used
        "dataset":              dataset_metadata,
        # Scores + debug instrumentation
        "summaries_by_profile": summaries_by_profile,
        "camera_subsets":       camera_subsets,
        "per_location":         per_location_results,
    }

    out_path = Path(cfg.output_dir) / "lolo_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
