"""Part-Balanced LOLO evaluation for bamboo FSL.

Extends the LOLO spirit by building the gallery with *morphological diversity*:
for each species prototype, exactly J images are drawn from each of the four
annotated bamboo parts — leaf, internode_cluster, node, whole — giving a
gallery of J × 4 shots per species.

Motivation
----------
Standard random-k sampling ignores which part of the plant an image shows.
A prototype built from 10 internode shots will miss the discriminative
signal carried by leaves or nodes.  Part-balanced sampling forces the
prototype to represent the full plant morphology.

Gallery construction
--------------------
For each species in each LOLO fold:
  1. Gather all images *outside* the held-out location, indexed by part.
  2. Sample J images per part (without replacement when possible).
  3. Fallback hierarchy when a part has < J images outside the held-out loc:
       a. Use all available images for that part from outside (partial balance).
       b. If a part has **no** images at all for that species, skip it and log
          a ``missing_part`` warning — the gallery is still built from the
          remaining 3 parts.
  4. Total gallery size per species: (number of parts with ≥1 image) × J shots
     (≤ J×4 in degenerate cases).

Part labels are read from the annotated Label Studio export (annotated.json).
Any image not found in the export is treated as having part "unknown" and is
excluded from the part-balanced pool.

Mislabelled-image exclusion
---------------------------
The same export carries a ``species_flag`` field marking images whose species
label is suspect (``possibly_wrong``) or incorrect (``definitely_wrong``).
Those images are dropped from the entire dataset before evaluation — they
would corrupt the prototype they join AND carry an unreliable ground-truth
label as a query. Controlled by ``lolo.exclude_species_flags`` (default: both).

Query side
----------
Identical to eval_lolo.py — all images from the held-out location (minus any
species-flagged ones), grouped into non-overlapping windows of n_query.
n_query defaults to 5 (command-line override: ``lolo.n_query=5``).

Comparison baseline
-------------------
By default a *random-k* baseline gallery (same total k = J×4 shots, drawn
without part constraint) is run in parallel within each fold so the part-
balanced vs. random gap is measured under identical conditions.

Results
-------
Saved to ``results/<experiment_name>/lolo_pb_results.json`` with:
  - overall accuracy (part-balanced and random-k baseline)
  - per-location / per-species breakdowns
  - gallery composition report (actual counts per part per species per fold)

Usage (from bamboo-fsl project root)::

    # Default: J=3 (k=12), n_query=5, DINO ViT-S/16 LP
    python scripts/eval_lolo_part_balanced.py

    # Sweep J values
    python scripts/eval_lolo_part_balanced.py lolo.j_per_part=1
    python scripts/eval_lolo_part_balanced.py lolo.j_per_part=2
    python scripts/eval_lolo_part_balanced.py lolo.j_per_part=5 \\
        experiment_name=eval_lolo_pb_J5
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
from src.data.transforms import get_eval_transform
from src.models.backbone import EmbeddingNet
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


# ---------------------------------------------------------------------------
# Part label constants
# ---------------------------------------------------------------------------

PARTS = ("leaf", "internode_cluster", "node", "whole")


# ---------------------------------------------------------------------------
# Part-map loading from annotated.json
# ---------------------------------------------------------------------------

def _composite_key(location: str, species: str, filename: str) -> str:
    """Collision-proof join key: ``location/species/filename``.

    Bare filenames are NOT unique across the dataset — e.g.
    ``IMG_20251213_105807.jpg`` appears under two different locations for the
    same species. Keying on filename alone would let one annotation overwrite
    the other, mis-attributing the part label of one physical image. Including
    location + species disambiguates every image, matching the on-disk layout
    ``root/location/species/filename`` exactly.
    """
    return f"{location}/{species}/{filename}"


def _split_composite_key(key: str) -> Tuple[str, str, str]:
    """Inverse of :func:`_composite_key` → (location, species, filename)."""
    location, species, filename = key.split("/", 2)
    return location, species, filename


def _build_camera_map(locations: List[str], rpi_prefixes: List[str]) -> Dict[str, str]:
    """Map each location → 'rpi' | 'phone' by name prefix.

    Pure metadata (NOT an image augmentation): lets downstream analysis stratify
    fold accuracy by the held-out site's capture device without re-reading the
    dataset. A location is 'rpi' if its name starts with any rpi prefix.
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


def _load_annotations(
    annotated_json_path: str | Path,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Parse the Label Studio export once → ``(part_map, flag_map)``.

    part_map: ``{composite_key: primary_part}`` for parts in PARTS. Images
        annotated ``unclear`` or with no primary_part are omitted (callers treat
        them as "unknown" and drop them from the part-indexed gallery pool).

    flag_map: ``{composite_key: species_flag}`` for every image whose species
        label was flagged via the ``species_flag`` field — values are
        ``"possibly_wrong"`` or ``"definitely_wrong"``. These images have a
        suspect/incorrect species label, so callers drop them from BOTH the
        gallery (they would corrupt the class prototype) and the query set
        (their ground-truth label is unreliable).

    Both dicts use the collision-proof composite key (see :func:`_composite_key`).
    """
    VALID_PARTS = set(PARTS)
    part_map: Dict[str, str] = {}
    flag_map: Dict[str, str] = {}

    with open(annotated_json_path) as f:
        records = json.load(f)

    for item in records:
        # Use the first non-cancelled annotation
        ann = next(
            (a for a in item.get("annotations", []) if not a.get("was_cancelled")),
            None,
        )
        if ann is None:
            continue

        primary_part: Optional[str] = None
        species_flag: Optional[str] = None
        for result_entry in ann.get("result", []):
            name = result_entry.get("from_name")
            if name == "primary_part":
                choices = result_entry.get("value", {}).get("choices", [])
                if choices:
                    primary_part = choices[0]
            elif name == "species_flag":
                choices = result_entry.get("value", {}).get("choices", [])
                if choices:
                    species_flag = choices[0]

        d = item.get("data", {})
        location = d.get("location")
        species  = d.get("species")
        filename = d.get("filename")
        if not (location and species and filename):
            continue
        key = _composite_key(location, species, filename)
        if primary_part in VALID_PARTS:
            part_map[key] = primary_part
        if species_flag:
            flag_map[key] = species_flag

    return part_map, flag_map


# ---------------------------------------------------------------------------
# Per-cell (species x location) exclusion (identical to eval_lolo.py)
# ---------------------------------------------------------------------------

_VALID_CELL_MODES = ("both", "gallery", "query")


def _parse_exclude_cells(cfg: DictConfig) -> List[Dict[str, str]]:
    """Normalise ``lolo.exclude_cells`` into a list of {species, location, mode}.

    Each config entry needs a ``species`` and ``location`` (matched against the
    on-disk folder names exactly). ``mode`` is optional, defaulting to ``both``:
      both    - drop the cell's images from the dataset entirely: never enters
                the gallery pool AND never scored as a query.
      gallery - keep the images as query candidates, but never sample them into
                the gallery / prototype (this also removes them from the
                random-k baseline, which draws from the same part-labelled pool).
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
# Backbone loading (identical to eval_lolo.py)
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


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_raw_features(
    dataset: FewShotDataset,
    raw_backbone: nn.Module,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
) -> torch.Tensor:
    """Extract raw (pre-normalisation) backbone features for every sample."""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    chunks: List[torch.Tensor] = []
    for images, _ in loader:
        chunks.append(raw_backbone(images.to(device)).cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Gallery sampling — part-balanced
# ---------------------------------------------------------------------------

def _sample_part_balanced_gallery(
    class_to_part_to_indices: Dict[int, Dict[str, List[int]]],
    sample_locations: List[str],
    held_out_loc: str,
    j_per_part: int,
    rng: random.Random,
) -> Tuple[List[int], List[int], Dict[int, Dict[str, int]]]:
    """Sample J images per part per species, excluding the held-out location.

    Fallback hierarchy:
      1. Normal case (species has images outside held-out loc): for each part,
         sample J images from that part *outside* the held-out location. If a
         part has fewer than J such images, take all of them (partial balance);
         if it has none, that part contributes 0 (prototype built from the
         remaining parts). No held-out-location leakage.
      2. Single-location species held out (no images anywhere outside the
         held-out loc): fall back to option A — sample J per part from the
         species' *full* pool (including held-out images). This keeps the class
         present in the gallery (matching eval_lolo.py) so all classes have a
         prototype. Such species are skipped from the query set anyway, so this
         does not leak test signal into a scored prediction.

    Returns:
        gal_idx:     flat list of sample indices forming the gallery.
        gal_lbl:     parallel list of integer class labels.
        composition: {cls_i: {part: count_actually_sampled}} for audit/logging.
    """
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    composition: Dict[int, Dict[str, int]] = {}

    for cls_i, part_pools in sorted(class_to_part_to_indices.items()):
        # Does this species have ANY part-labelled image outside held-out loc?
        has_outside = any(
            sample_locations[i] != held_out_loc
            for idxs in part_pools.values() for i in idxs
        )
        comp: Dict[str, int] = {}
        for part in PARTS:
            all_part_idxs = part_pools.get(part, [])
            if has_outside:
                pool = [i for i in all_part_idxs if sample_locations[i] != held_out_loc]
            else:
                pool = all_part_idxs  # option A: single-loc species held out
            if not pool:
                comp[part] = 0
                continue
            chosen = rng.sample(pool, min(j_per_part, len(pool)))
            gal_idx.extend(chosen)
            gal_lbl.extend([cls_i] * len(chosen))
            comp[part] = len(chosen)
        composition[cls_i] = comp

    return gal_idx, gal_lbl, composition


def _sample_random_gallery(
    class_to_labeled_indices: Dict[int, List[int]],
    sample_locations: List[str],
    held_out_loc: str,
    k: int,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Random-k baseline gallery — same pool & fallback policy as part-balanced.

    Draws from ``class_to_labeled_indices`` (the *identical* set of
    part-labelled images the part-balanced sampler can use), so the only
    variable between the two strategies is part-balance vs. random selection.
    Uses the same option-A fallback for single-location-held-out species.
    """
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    for cls_i, idxs in sorted(class_to_labeled_indices.items()):
        outside = [i for i in idxs if sample_locations[i] != held_out_loc]
        pool = outside if outside else idxs   # option A fallback (single-loc held out)
        chosen = rng.sample(pool, min(k, len(pool)))
        gal_idx.extend(chosen)
        gal_lbl.extend([cls_i] * len(chosen))
    return gal_idx, gal_lbl


# ---------------------------------------------------------------------------
# Classifier helpers (identical to eval_lolo.py)
# ---------------------------------------------------------------------------

def _compute_ss_prototypes(
    gallery_emb: torch.Tensor,
    gallery_labels: torch.Tensor,
    n_classes: int,
) -> torch.Tensor:
    D = gallery_emb.shape[1]
    prototypes = torch.zeros(n_classes, D)
    for c in range(n_classes):
        mask = gallery_labels == c
        if mask.any():
            prototypes[c] = gallery_emb[mask].mean(dim=0)
    return F.normalize(prototypes, p=2, dim=1)


def _train_linear_head(
    gallery_emb: torch.Tensor,
    gallery_labels: torch.Tensor,
    n_classes: int,
    device: torch.device,
    n_steps: int,
    lr: float,
    weight_decay: float,
    head_seed: int,
) -> nn.Linear:
    # Seed the head init deterministically so results are reproducible and
    # independent of evaluation order (e.g. whether the random-k baseline runs
    # before/after, which would otherwise advance the global RNG differently).
    torch.manual_seed(head_seed)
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
# Query group sampling (identical to eval_lolo.py)
# ---------------------------------------------------------------------------

def _sample_query_groups(
    indices: List[int],
    n_query: int,
    min_image_draws: int,
    rng: random.Random,
) -> List[List[int]]:
    n_images = len(indices)
    if n_images < n_query:
        return [rng.choices(indices, k=n_query) for _ in range(min_image_draws)]
    schedule: List[int] = []
    for _ in range(min_image_draws):
        perm = list(indices)
        rng.shuffle(perm)
        schedule.extend(perm)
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
) -> int:
    group_emb = all_emb[group_sample_indices]
    avg_emb   = F.normalize(group_emb.mean(dim=0, keepdim=True), p=2, dim=1)
    if classifier_type == "simpleshot":
        return int((avg_emb @ prototypes.t()).argmax(dim=1).item())  # type: ignore[arg-type]
    else:
        with torch.no_grad():
            return int(head(avg_emb.to(device)).argmax(dim=1).cpu().item())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Per-fold evaluation (shared between PB and random-k galleries)
# ---------------------------------------------------------------------------

def _run_fold(
    gal_idx: List[int],
    gal_lbl: List[int],
    query_groups_by_cls: Dict[int, List[List[int]]],
    all_emb: torch.Tensor,
    n_classes: int,
    class_names: List[str],
    query_idxs: List[int],
    sample_labels: List[int],
    single_loc_classes: set,
    classifier_type: str,
    ecfg: DictConfig,
    device: torch.device,
    head_seed: int,
) -> Dict:
    """Train classifier on the gallery and evaluate query groups.

    Returns accuracy dict with per_species breakdown.
    """
    gallery_emb    = all_emb[gal_idx]
    gallery_labels = torch.tensor(gal_lbl, dtype=torch.long)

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
            head_seed=head_seed,
        )
        prototypes = None

    n_correct_total = 0
    n_groups_total  = 0
    per_species: Dict[str, Dict] = {}
    fold_cm = np.zeros((n_classes, n_classes), dtype=float)  # rows=true, cols=pred

    for cls_i, cls_name in enumerate(class_names):
        sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
        if not sp_query:
            continue
        if cls_i in single_loc_classes:
            per_species[cls_name] = {"skipped": True, "reason": "single_location_species"}
            continue

        groups       = query_groups_by_cls[cls_i]
        n_correct_sp = 0
        for g in groups:
            pred = _predict_group(g, all_emb, classifier_type, prototypes, head, device)
            n_correct_sp += int(pred == cls_i)
            fold_cm[cls_i, pred] += 1
        n_groups = len(groups)
        per_species[cls_name] = {
            "n_images":  len(sp_query),
            "n_groups":  n_groups,
            "n_correct": n_correct_sp,
            "accuracy":  n_correct_sp / n_groups,
        }
        n_correct_total += n_correct_sp
        n_groups_total  += n_groups

    return {
        "accuracy":    n_correct_total / n_groups_total if n_groups_total else 0.0,
        "n_correct":   n_correct_total,
        "n_groups":    n_groups_total,
        "per_species": per_species,
        "confusion_matrix": fold_cm,  # numpy; summed across seeds in _avg_seed_results
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_lolo_part_balanced")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_lolo_pb",
        log_file=log_dir / "eval_lolo_pb.log",
        level=logging.INFO,
    )
    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg, resolve=True))
    set_seed(cfg.seed)

    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        )
        else torch.device("cpu")
    )
    logger.info(f"Device: {device}")

    # ── Annotations from annotated.json (part labels + species flags) ────
    # Resolve the path robustly: try as configured (absolute, or relative to
    # the invocation cwd — Hydra runs with chdir=False under version_base=None,
    # matching how dataset.root is handled). Fall back to project-root-relative
    # so the script works regardless of where it is launched from.
    annotated_json = Path(cfg.lolo.annotated_json)
    if not annotated_json.exists():
        annotated_json = Path(__file__).resolve().parent.parent / cfg.lolo.annotated_json
    if not annotated_json.exists():
        raise FileNotFoundError(
            f"annotated.json not found at '{cfg.lolo.annotated_json}' "
            f"(also tried {annotated_json}). Set lolo.annotated_json to the "
            "Label Studio export path."
        )
    part_map, flag_map = _load_annotations(annotated_json)
    logger.info(
        f"Part map loaded: {len(part_map)} annotated images  "
        f"({sum(1 for p in part_map.values() if p=='leaf')} leaf, "
        f"{sum(1 for p in part_map.values() if p=='internode_cluster')} internode_cluster, "
        f"{sum(1 for p in part_map.values() if p=='node')} node, "
        f"{sum(1 for p in part_map.values() if p=='whole')} whole)"
    )

    # Which species_flag values to drop. Default: both suspect tiers, since a
    # wrong species label corrupts the prototype it joins AND any query it
    # scores. Configurable via lolo.exclude_species_flags (e.g. set to just
    # [definitely_wrong] to keep the borderline ones).
    exclude_flags = set(
        cfg.lolo.get("exclude_species_flags", ["possibly_wrong", "definitely_wrong"])
    )
    flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
    flag_breakdown = {
        f: sum(1 for v in flag_map.values() if v == f) for f in sorted(set(flag_map.values()))
    }
    logger.info(
        f"Species flags in export: {flag_breakdown}; "
        f"excluding {len(flagged_keys)} image(s) flagged {sorted(exclude_flags)}."
    )

    # ── Per-cell (species x location) exclusion ──────────────────────────
    # mode=both cells are dropped from the dataset alongside the flagged images
    # (below). mode=gallery cells stay in the dataset but are removed from the
    # part-indexed gallery pool; mode=query cells stay but are filtered out of
    # the held-out query set. Both are resolved to sample-index sets after the
    # dataset restriction, once indices are final.
    exclude_cells = _parse_exclude_cells(cfg)
    both_cells, gallery_cells, query_cells = _cell_keys_by_mode(exclude_cells)
    if exclude_cells:
        logger.info(
            f"Per-cell exclusions ({len(exclude_cells)}): "
            f"{len(both_cells)} drop(both), {len(gallery_cells)} gallery-only, "
            f"{len(query_cells)} query-only."
        )

    # ── Dataset ──────────────────────────────────────────────────────────
    manifest    = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}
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
        exclude_cells=cfg.dataset.get("exclude_cells", None),
    )
    logger.info(f"Dataset: {dataset}")

    # ── Audit excluded cells against the full (pre-restriction) image set ──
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

    # ── Drop species-flagged images + mode=both cells from the dataset ────
    # Done before feature extraction so dropped images never enter the gallery,
    # the query set, or the SimpleShot centering statistics.
    n_flagged_excluded = 0
    n_cell_dropped = 0
    if flagged_keys or both_cells:
        keep_indices = [
            i for i, (path_str, _, species, location) in enumerate(dataset.samples)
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
        dataset.restrict_to_indices(keep_indices)
        logger.info(
            f"Removed {n_flagged_excluded} species-flagged + {n_cell_dropped} "
            f"mode=both cell image(s) (overlap counted in both); dataset now "
            f"{len(dataset.samples)} images, {len(dataset.classes)} classes."
        )
        if len(dataset.classes) != len(class_split["all"]):
            logger.warning(
                "Exclusion removed an entire class! "
                f"classes now: {dataset.classes}"
            )

    n_classes   = len(dataset.classes)
    class_names: List[str] = dataset.classes

    sample_locations = [loc for _, _, _, loc in dataset.samples]
    sample_labels    = [lbl for _, lbl, _, _ in dataset.samples]

    # Per-sample morphological part (or None when unlabelled), aligned row-for-row
    # with dataset.samples / the embedding tensor. Used to report the query
    # shot-type (part) mix per cell in the results JSON.
    sample_parts = [
        part_map.get(_composite_key(loc, sp, Path(p).name))
        for p, _, sp, loc in dataset.samples
    ]

    # ── Resolve mode=gallery / mode=query cells to sample-index sets ──────
    # Indices are positions in the (post-restriction) dataset, so they align
    # row-for-row with the embedding tensor extracted below.
    gallery_excluded_idx: set = {
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in gallery_cells
    }
    query_excluded_idx: set = {
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in query_cells
    }
    if gallery_excluded_idx or query_excluded_idx:
        logger.info(
            f"Cell exclusion (kept in dataset): {len(gallery_excluded_idx)} image(s) "
            f"barred from gallery, {len(query_excluded_idx)} image(s) barred from query."
        )

    # ── Index structures ─────────────────────────────────────────────────
    class_to_sample_indices: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(sample_labels):
        class_to_sample_indices[lbl].append(i)

    location_to_sample_indices: Dict[str, List[int]] = defaultdict(list)
    for i, loc in enumerate(sample_locations):
        location_to_sample_indices[loc].append(i)

    all_locations = sorted(location_to_sample_indices.keys())

    # Build part-indexed pool: class → part → [sample_indices].
    # Join key is the collision-proof composite (location/species/filename),
    # since bare filenames are NOT unique across locations (see _composite_key).
    class_to_part_to_indices: Dict[int, Dict[str, List[int]]] = {
        c: {p: [] for p in PARTS} for c in range(n_classes)
    }
    n_annotated = 0
    n_missing_part = 0
    for i, (path_str, lbl, species, location) in enumerate(dataset.samples):
        key  = _composite_key(location, species, Path(path_str).name)
        part = part_map.get(key)
        if part is None:
            n_missing_part += 1
            continue
        class_to_part_to_indices[lbl][part].append(i)
        n_annotated += 1

    # Apply mode=gallery (and mode=both, already dropped above) cell exclusions:
    # remove these sample indices from the part-indexed gallery pool. Done AFTER
    # counting annotations so match_rate still reflects true part-label coverage.
    # Both the part-balanced sampler and the random-k baseline draw from this
    # pool, so the exclusion applies to both gallery strategies identically.
    n_gallery_excluded_pool = 0
    if gallery_excluded_idx:
        for c in range(n_classes):
            for p in PARTS:
                before = len(class_to_part_to_indices[c][p])
                class_to_part_to_indices[c][p] = [
                    i for i in class_to_part_to_indices[c][p] if i not in gallery_excluded_idx
                ]
                n_gallery_excluded_pool += before - len(class_to_part_to_indices[c][p])
        logger.info(
            f"Removed {n_gallery_excluded_pool} image(s) from the part-indexed "
            f"gallery pool via mode=gallery cell exclusion."
        )

    # Flattened part-labelled pool per class — the random-k baseline draws from
    # this *identical* set so the only variable vs. part-balanced is selection.
    class_to_labeled_indices: Dict[int, List[int]] = {
        c: [i for p in PARTS for i in class_to_part_to_indices[c][p]]
        for c in range(n_classes)
    }

    # Hard guard: a low match rate means the annotated↔disk join silently broke
    # (e.g. stale export, renamed locations). Empty galleries would otherwise
    # produce meaningless accuracy without erroring. Fail loud instead.
    match_rate = n_annotated / max(1, len(dataset.samples))
    logger.info(
        f"Part-indexed: {n_annotated}/{len(dataset.samples)} images "
        f"({match_rate:.1%}) have valid part labels; "
        f"{n_missing_part} excluded from PB gallery (unclear / unlabelled)."
    )
    if match_rate < 0.80:
        raise RuntimeError(
            f"Only {match_rate:.1%} of dataset images matched a part label in "
            f"{annotated_json}. The annotated↔disk join likely broke (stale "
            "export, renamed locations/species, or wrong dataset.root). "
            "Expected >= 80%. Aborting rather than producing empty galleries."
        )
    # Guard: every class must have at least one part-labelled image, else its
    # prototype is undefined (SS) or its head neuron untrained (LP).
    empty_classes = [class_names[c] for c in range(n_classes) if not class_to_labeled_indices[c]]
    if empty_classes:
        raise RuntimeError(
            f"Classes with zero part-labelled images: {empty_classes}. "
            "Cannot build a gallery prototype for them. "
            "(If you used mode=gallery / mode=both cell exclusions, they may have "
            "removed every gallery-eligible image for one of these species.)"
        )

    for cls_i, cls_name in enumerate(class_names):
        pool_str = "  ".join(
            f"{p}={len(class_to_part_to_indices[cls_i][p])}" for p in PARTS
        )
        logger.info(f"  {cls_name:<25s}  {pool_str}  (total={len(class_to_labeled_indices[cls_i])})")

    # ── Dataset metadata (embedded in results for self-contained analysis) ──
    # Everything below is computed from the *exact* set of images this run used
    # (post flag-exclusion). It is written verbatim into the results JSON so
    # later visualisation/analysis never needs to re-open annotated.json or the
    # image directory — the result file alone describes what was run on.
    rpi_prefixes = list(cfg.lolo.get("rpi_location_prefixes", []))
    location_camera_type = _build_camera_map(all_locations, rpi_prefixes)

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
        "per_species_part_pool": {
            class_names[c]: {p: len(class_to_part_to_indices[c][p]) for p in PARTS}
            for c in range(n_classes)
        },
        "per_location_count": {
            loc: len(location_to_sample_indices[loc]) for loc in all_locations
        },
        "per_location_species": per_location_species,
        "species_location_count": {s: len(locs) for s, locs in species_locations.items()},
        "single_location_species": single_location_species,
        "location_camera_type": location_camera_type,
        "n_part_unlabelled": n_missing_part,
        "part_match_rate": round(match_rate, 4),
    }

    # The mislabelled images this run dropped (location/species/filename + flag),
    # so the exclusion is auditable straight from the result file.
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
    classifier_type = cfg.evaluation.classifier
    ecfg            = cfg.evaluation
    lolo_cfg        = cfg.lolo
    j_per_part      = int(lolo_cfg.j_per_part)
    k_equivalent    = j_per_part * len(PARTS)   # for the random-k baseline
    n_query         = int(lolo_cfg.get("n_query", 5))
    min_image_draws = int(lolo_cfg.get("min_image_draws", 3))
    run_baseline    = bool(lolo_cfg.get("run_random_baseline", True))

    _raw_seeds = lolo_cfg.get("gallery_seeds", None)
    gallery_seed = int(lolo_cfg.get("gallery_seed", cfg.seed))
    gallery_seeds: List[int] = (
        [int(s) for s in _raw_seeds] if _raw_seeds else [gallery_seed]
    )
    n_gallery_seeds = len(gallery_seeds)

    logger.info(
        f"\nConfig: J={j_per_part}  k_equivalent={k_equivalent}  "
        f"classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  gallery_seeds={gallery_seeds}  "
        f"run_random_baseline={run_baseline}"
    )

    # ── Backbone + features ───────────────────────────────────────────────
    embedding_net = _load_backbone(cfg, device)

    def _normalise(raw: torch.Tensor) -> torch.Tensor:
        if classifier_type == "simpleshot" and ecfg.get("use_centering", True):
            return F.normalize(raw - raw.mean(dim=0), p=2, dim=1)
        return F.normalize(raw, p=2, dim=1)

    logger.info("Extracting clean features...")
    t0  = time.time()
    raw = _extract_raw_features(
        dataset, embedding_net.backbone, device,
        batch_size=64, num_workers=int(cfg.dataset.get("num_workers", 0)),
    )
    logger.info(f"  done in {time.time()-t0:.1f}s  shape={tuple(raw.shape)}")
    all_emb = _normalise(raw)

    # ── LOLO fold loop ────────────────────────────────────────────────────
    logger.info(
        f"\nLOLO Part-Balanced: {len(all_locations)} folds  "
        f"J={j_per_part} per part  k_eq={k_equivalent}"
    )
    per_location_results: Dict[str, Dict] = {}
    t_start = time.time()

    for fold_idx, held_out_loc in enumerate(all_locations):
        query_idxs = location_to_sample_indices[held_out_loc]
        # Drop mode=query cells from the held-out location's query set.
        if query_excluded_idx:
            query_idxs = [i for i in query_idxs if i not in query_excluded_idx]
        if not query_idxs:
            continue

        # Single-location species (same logic as eval_lolo.py)
        single_loc_classes: set = {
            cls_i for cls_i, idxs in class_to_sample_indices.items()
            if not any(sample_locations[i] != held_out_loc for i in idxs)
        }

        # Query groups: seeded independently of gallery seeds
        query_rng = random.Random(cfg.seed + fold_idx * 10_000)
        query_groups_by_cls: Dict[int, List[List[int]]] = {}
        for cls_i in range(n_classes):
            if cls_i in single_loc_classes:
                continue
            sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
            if sp_query:
                query_groups_by_cls[cls_i] = _sample_query_groups(
                    sp_query, n_query, min_image_draws, query_rng
                )

        # ── Multiple gallery seeds ────────────────────────────────────
        # Each seed: part-balanced gallery + (optionally) random-k gallery
        pb_seed_results: List[Dict]   = []
        rnd_seed_results: List[Dict]  = []
        pb_compositions: List[Dict]   = []

        for seed_idx, gseed in enumerate(gallery_seeds):
            gal_rng     = random.Random(gseed + fold_idx)
            rnd_rng_pb  = random.Random(gseed + fold_idx + 999_999)  # separate RNG for baseline

            # Part-balanced gallery. head_seed is deterministic per (seed, fold)
            # so the linear-probe init does not depend on evaluation order.
            pb_idx, pb_lbl, comp = _sample_part_balanced_gallery(
                class_to_part_to_indices, sample_locations, held_out_loc,
                j_per_part, gal_rng,
            )
            pb_compositions.append(comp)
            pb_seed_results.append(_run_fold(
                pb_idx, pb_lbl, query_groups_by_cls, all_emb,
                n_classes, class_names, query_idxs, sample_labels,
                single_loc_classes, classifier_type, ecfg, device,
                head_seed=gseed + fold_idx,
            ))

            # Random-k baseline (same labelled pool, same fallback)
            if run_baseline:
                rnd_idx, rnd_lbl = _sample_random_gallery(
                    class_to_labeled_indices, sample_locations, held_out_loc,
                    k_equivalent, rnd_rng_pb,
                )
                rnd_seed_results.append(_run_fold(
                    rnd_idx, rnd_lbl, query_groups_by_cls, all_emb,
                    n_classes, class_names, query_idxs, sample_labels,
                    single_loc_classes, classifier_type, ecfg, device,
                    head_seed=gseed + fold_idx + 999_999,
                ))

        # ── Average across gallery seeds ──────────────────────────────
        def _avg_seed_results(seed_results: List[Dict]) -> Dict:
            accs    = [r["accuracy"] for r in seed_results]
            avg_acc = float(np.mean(accs))
            std_acc = float(np.std(accs)) if n_gallery_seeds > 1 else 0.0

            avg_per_species: Dict[str, Dict] = {}
            for cls_name in class_names:
                sp_entries = [
                    r["per_species"][cls_name]
                    for r in seed_results
                    if cls_name in r["per_species"]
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
                    # Raw per-seed values (n_groups fixed across seeds; only the
                    # gallery draw varies) so a downstream script can recover both
                    # the pooled mean and the seed mean +/- std at the species and
                    # species x location level without a rerun.
                    "per_seed": [
                        {"seed": gseed, "n_correct": e["n_correct"], "accuracy": e["accuracy"]}
                        for gseed, e in zip(gallery_seeds, sp_entries)
                    ] if n_gallery_seeds > 1 else None,
                }

            # Confusion matrix summed across gallery seeds (rows=true, cols=pred)
            cm_sum = np.sum([r["confusion_matrix"] for r in seed_results], axis=0)

            return {
                "accuracy":     avg_acc,
                "accuracy_std": std_acc,
                "n_seeds":      n_gallery_seeds,
                "n_correct":    float(np.mean([r["n_correct"] for r in seed_results])),
                "n_samples":    int(np.mean([r["n_groups"] for r in seed_results])),
                "per_species":  avg_per_species,
                "confusion_matrix": cm_sum.tolist(),
                "per_seed": [
                    {"seed": gseed, "accuracy": r["accuracy"]}
                    for gseed, r in zip(gallery_seeds, seed_results)
                ] if n_gallery_seeds > 1 else None,
            }

        pb_result  = _avg_seed_results(pb_seed_results)

        # Average gallery composition across seeds
        avg_composition: Dict[str, Dict[str, float]] = {}
        for cls_i, cls_name in enumerate(class_names):
            avg_composition[cls_name] = {
                part: float(np.mean([c[cls_i][part] for c in pb_compositions]))
                for part in PARTS
            }

        # Per-fold descriptive metadata (so the fold is interpretable from the
        # result file alone): which device captured the held-out site, how many
        # query images/groups, the per-species query counts, and which species
        # were skipped because they exist only at this held-out location.
        query_species_counts = {}
        for cls_i in range(n_classes):
            cnt = sum(1 for i in query_idxs if sample_labels[i] == cls_i)
            if cnt:
                query_species_counts[class_names[cls_i]] = cnt
        n_query_groups = sum(len(g) for g in query_groups_by_cls.values())

        # Query shot-type (part) mix per species at this held-out location. The
        # query images are fixed across gallery seeds, so these are exact integer
        # counts (no averaging, unlike gallery_composition). Sum to the cell's
        # n_query_images / query_species_counts; images with no part label are
        # tallied under "unlabelled" (emitted only when present).
        query_composition: Dict[str, Dict[str, int]] = {}
        for cls_i in range(n_classes):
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
            query_composition[class_names[cls_i]] = comp

        fold_result: Dict = {
            "held_out_camera_type": location_camera_type[held_out_loc],
            "n_query_images": len(query_idxs),
            "n_query_groups": n_query_groups,
            "query_species_counts": query_species_counts,
            "skipped_species": sorted(class_names[c] for c in single_loc_classes),
            "n_skipped_species": len(single_loc_classes),
            "part_balanced": pb_result,
            "gallery_composition": avg_composition,
            "query_composition": query_composition,
        }
        if run_baseline:
            fold_result["random_k"] = _avg_seed_results(rnd_seed_results)

        per_location_results[held_out_loc] = fold_result

        pb_acc  = pb_result["accuracy"]
        pb_std  = pb_result["accuracy_std"]
        std_note = f" +/-{pb_std:.3f}" if n_gallery_seeds > 1 else ""
        rnd_note = (
            f"  rnd={fold_result['random_k']['accuracy']:.3f}"
            if run_baseline else ""
        )
        logger.info(
            f"  [{fold_idx+1:>2}/{len(all_locations)}] {held_out_loc:<35s}  "
            f"pb={pb_acc:.3f}{std_note}{rnd_note}"
        )

    elapsed = time.time() - t_start

    # ── Aggregate summaries ───────────────────────────────────────────────
    def _build_summary(strategy: str) -> Dict:
        """Build fold-mean summary for 'part_balanced' or 'random_k'."""
        loc_accs = [
            v[strategy]["accuracy"]
            for v in per_location_results.values()
            if strategy in v
        ]
        sp_correct: Dict[str, float] = {c: 0.0 for c in class_names}
        sp_total:   Dict[str, int]   = {c: 0 for c in class_names}
        cm_global = np.zeros((len(class_names), len(class_names)), dtype=float)
        for loc_data in per_location_results.values():
            if strategy not in loc_data:
                continue
            for cls_name, sp in loc_data[strategy]["per_species"].items():
                if sp.get("skipped"):
                    continue
                sp_correct[cls_name] += sp["n_correct"]
                sp_total[cls_name]   += sp["n_groups"]
            cm = loc_data[strategy].get("confusion_matrix")
            if cm is not None:
                cm_global += np.asarray(cm, dtype=float)
        return {
            "mean_accuracy": float(np.mean(loc_accs)),
            "std_accuracy":  float(np.std(loc_accs)),
            "min_accuracy":  float(min(loc_accs)),
            "max_accuracy":  float(max(loc_accs)),
            "n_locations":   len(loc_accs),
            "per_species_accuracy": {
                c: (sp_correct[c] / sp_total[c] if sp_total[c] > 0 else None)
                for c in class_names
            },
            # rows=true, cols=pred, pooled over folds & seeds
            "confusion_matrix": cm_global.tolist(),
        }

    # ── Log summary ───────────────────────────────────────────────────────
    logger.info(
        f"\nSummary  ({len(per_location_results)} locations, "
        f"J={j_per_part}, n_query={n_query}, elapsed={elapsed:.1f}s)"
    )

    pb_summary = _build_summary("part_balanced")
    logger.info(
        f"  Part-balanced (J={j_per_part}, k={k_equivalent}): "
        f"mean={pb_summary['mean_accuracy']:.4f}  +/-{pb_summary['std_accuracy']:.4f}  "
        f"min={pb_summary['min_accuracy']:.4f}  max={pb_summary['max_accuracy']:.4f}"
    )
    if run_baseline:
        rnd_summary = _build_summary("random_k")
        logger.info(
            f"  Random-k (k={k_equivalent}):          "
            f"mean={rnd_summary['mean_accuracy']:.4f}  +/-{rnd_summary['std_accuracy']:.4f}  "
            f"min={rnd_summary['min_accuracy']:.4f}  max={rnd_summary['max_accuracy']:.4f}"
        )
        delta = pb_summary["mean_accuracy"] - rnd_summary["mean_accuracy"]
        logger.info(f"  delta (PB - Random):          {delta:+.4f}")

    logger.info(f"\nPer-species accuracy (pooled, part-balanced):")
    for cls_name in class_names:
        acc = pb_summary["per_species_accuracy"][cls_name]
        logger.info(f"  {cls_name:<25s} {f'{acc:.4f}' if acc is not None else 'N/A':>7}")

    # Gallery composition summary across all folds
    logger.info(f"\nAverage gallery composition (mean shots/part actually sampled):")
    all_comps: Dict[str, Dict[str, List[float]]] = {sp: {p: [] for p in PARTS} for sp in class_names}
    for loc_data in per_location_results.values():
        for cls_name, comp in loc_data["gallery_composition"].items():
            for part in PARTS:
                all_comps[cls_name][part].append(comp[part])
    logger.info(f"  {'species':<25s}  " + "  ".join(f"{p:<18}" for p in PARTS))
    logger.info("  " + "-" * 100)
    for cls_name in class_names:
        row = "  ".join(
            f"{np.mean(all_comps[cls_name][p]):.2f} (+/-{np.std(all_comps[cls_name][p]):.2f})"
            for p in PARTS
        )
        logger.info(f"  {cls_name:<25s}  {row}")

    # ── Save results (self-contained: config + dataset + exclusions + scores) ──
    summaries: Dict = {"part_balanced": pb_summary}
    if run_baseline:
        summaries["random_k"] = rnd_summary

    results = {
        # ── Run identity ──
        "experiment_name":  cfg.experiment_name,
        "script":           "eval_lolo_part_balanced.py",
        "timestamp":        datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds":  round(elapsed, 1),

        # ── Exact settings used (no need to consult the hydra config) ──
        "config": {
            "j_per_part":            j_per_part,
            "k_equivalent":          k_equivalent,
            "parts":                 list(PARTS),
            "n_query":               n_query,
            "min_image_draws":       min_image_draws,
            "gallery_seeds":         gallery_seeds,
            "n_gallery_seeds":       n_gallery_seeds,
            "seed":                  int(cfg.seed),
            "classifier":            classifier_type,
            "backbone":              cfg.model.backbone,
            "backbone_checkpoint":   str(cfg.get("backbone_checkpoint", None) or "off-the-shelf"),
            "probe_n_steps":         int(ecfg.get("probe_n_steps", 100)),
            "probe_lr":              float(ecfg.get("probe_lr", 0.01)),
            "probe_weight_decay":    float(ecfg.get("probe_weight_decay", 1e-3)),
            "run_random_baseline":   run_baseline,
            "exclude_species_flags": sorted(exclude_flags),
            "exclude_cells":         exclude_cells,
        },

        # ── What it ran on (post flag-exclusion); fully describes the data ──
        "dataset":          dataset_metadata,
        "n_flagged_excluded": n_flagged_excluded,
        "excluded_images":  excluded_images,
        # Per-cell (species x location) exclusion (auditable from the result file)
        "cell_exclusion_summary": {
            "n_both_dropped_cells":  len(both_cells),
            "n_gallery_only_cells":  len(gallery_cells),
            "n_query_only_cells":    len(query_cells),
            "n_cell_images_dropped": n_cell_dropped,
            "n_gallery_pool_removed": n_gallery_excluded_pool,
            "cell_image_counts":     cell_image_counts,
            "unknown_cells":         [list(c) for c in unknown_cells],
        },

        # ── Headline scores (fold-mean) ──
        "summaries":        summaries,

        # ── Per-fold detail (held-out site, query counts, gallery composition,
        #     per-species accuracy for both strategies) ──
        "per_location":     per_location_results,
    }

    out_path = Path(cfg.output_dir) / "lolo_pb_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
