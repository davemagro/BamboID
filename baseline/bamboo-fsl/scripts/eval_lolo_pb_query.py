"""LOLO evaluation: part-balanced gallery AND part-balanced query.

Extends eval_lolo_part_balanced.py by also part-balancing the *query* side:
for each held-out (location, species), instead of using all available images
as queries, exactly J_q images are sampled per morphological part
(leaf/internode_cluster/node/whole), giving a query set that represents the
full plant morphology.

Three arms are run in parallel per fold so all comparisons come from one run:

  pb_query      — PB gallery (J per part)  + PB query (J_q per part)   [new]
  part_balanced — PB gallery (J per part)  + all images as query        [same as eval_lolo_part_balanced.py]
  random_k      — random-k gallery (k=J×4) + all images as query        [baseline]

Isolating the effect of query balancing: compare ``pb_query`` vs
``part_balanced`` — the only difference between them is how the query images
are drawn. If the LP genuinely classifies all parts well, accuracy under PB
query should match or exceed all-image query. A large drop would indicate the
model relies on the dominant part (e.g. nodes for tinik) even at test time.

Query seeding
-------------
Query composition is fixed across all gallery seeds (only the gallery changes
between seeds, matching the design of eval_lolo_part_balanced.py). Three
separate per-fold RNGs are used:

  query_rng_all  = seed(cfg.seed + fold_idx * 10_000)     groups for arms 2 & 3
  query_rng_pb   = seed(cfg.seed + fold_idx * 10_000 + 1) which imgs for arm 1
  query_rng_pb_g = seed(cfg.seed + fold_idx * 10_000 + 2) groups for arm 1

Usage (from bamboo-fsl project root)::

    python scripts/eval_lolo_pb_query.py
    python scripts/eval_lolo_pb_query.py lolo.j_per_part=5 lolo.j_per_query=5 \\
        experiment_name=eval_lolo_pbpb_J5
    python scripts/eval_lolo_pb_query.py lolo.j_per_part=5 lolo.j_per_query=2 \\
        experiment_name=eval_lolo_pbpb_J5_q2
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
    return f"{location}/{species}/{filename}"


def _split_composite_key(key: str) -> Tuple[str, str, str]:
    location, species, filename = key.split("/", 2)
    return location, species, filename


def _build_camera_map(locations: List[str], rpi_prefixes: List[str]) -> Dict[str, str]:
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
    VALID_PARTS = set(PARTS)
    part_map: Dict[str, str] = {}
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
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    composition: Dict[int, Dict[str, int]] = {}

    for cls_i, part_pools in sorted(class_to_part_to_indices.items()):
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
                pool = all_part_idxs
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
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    for cls_i, idxs in sorted(class_to_labeled_indices.items()):
        outside = [i for i in idxs if sample_locations[i] != held_out_loc]
        pool = outside if outside else idxs
        chosen = rng.sample(pool, min(k, len(pool)))
        gal_idx.extend(chosen)
        gal_lbl.extend([cls_i] * len(chosen))
    return gal_idx, gal_lbl


# ---------------------------------------------------------------------------
# NEW: Query sampling — part-balanced
# ---------------------------------------------------------------------------

def _sample_part_balanced_query(
    class_to_part_to_indices: Dict[int, Dict[str, List[int]]],
    sample_locations: List[str],
    held_out_loc: str,
    j_per_query: int,
    rng: random.Random,
) -> Dict[int, List[int]]:
    """Sample j_per_query images per part per species from the held-out location.

    Only images AT the held-out location are eligible — no fallback to outside
    locations (queries must come from the truly unseen site). If a part has zero
    images at this location, that part contributes 0 (partial balance, same as
    the gallery fallback policy). Species with no part-labelled images at the
    held-out location are absent from the returned dict.

    Returns {cls_i: [sampled_indices]}.
    """
    result: Dict[int, List[int]] = {}
    for cls_i, part_pools in sorted(class_to_part_to_indices.items()):
        sampled: List[int] = []
        for part in PARTS:
            pool = [
                i for i in part_pools.get(part, [])
                if sample_locations[i] == held_out_loc
            ]
            if not pool:
                continue
            sampled.extend(rng.sample(pool, min(j_per_query, len(pool))))
        if sampled:
            result[cls_i] = sampled
    return result


# ---------------------------------------------------------------------------
# Classifier helpers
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
# Query group sampling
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
# Per-fold evaluation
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
    fold_cm = np.zeros((n_classes, n_classes), dtype=float)

    for cls_i, cls_name in enumerate(class_names):
        sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
        if not sp_query:
            continue
        if cls_i in single_loc_classes:
            per_species[cls_name] = {"skipped": True, "reason": "single_location_species"}
            continue
        if cls_i not in query_groups_by_cls:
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
        "confusion_matrix": fold_cm,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_lolo_pb_query")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_lolo_pbq",
        log_file=log_dir / "eval_lolo_pbq.log",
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

    # ── Annotations ──────────────────────────────────────────────────────
    annotated_json = Path(cfg.lolo.annotated_json)
    if not annotated_json.exists():
        annotated_json = Path(__file__).resolve().parent.parent / cfg.lolo.annotated_json
    if not annotated_json.exists():
        raise FileNotFoundError(
            f"annotated.json not found at '{cfg.lolo.annotated_json}' "
            f"(also tried {annotated_json})."
        )
    part_map, flag_map = _load_annotations(annotated_json)
    logger.info(
        f"Part map loaded: {len(part_map)} annotated images  "
        f"({sum(1 for p in part_map.values() if p=='leaf')} leaf, "
        f"{sum(1 for p in part_map.values() if p=='internode_cluster')} internode_cluster, "
        f"{sum(1 for p in part_map.values() if p=='node')} node, "
        f"{sum(1 for p in part_map.values() if p=='whole')} whole)"
    )

    exclude_flags = set(
        cfg.lolo.get("exclude_species_flags", ["possibly_wrong", "definitely_wrong"])
    )
    flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
    flag_breakdown = {
        f: sum(1 for v in flag_map.values() if v == f) for f in sorted(set(flag_map.values()))
    }
    logger.info(
        f"Species flags: {flag_breakdown}; "
        f"excluding {len(flagged_keys)} image(s) flagged {sorted(exclude_flags)}."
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

    # ── Drop species-flagged images ───────────────────────────────────────
    n_flagged_excluded = 0
    if flagged_keys:
        keep_indices = [
            i for i, (path_str, _, species, location) in enumerate(dataset.samples)
            if _composite_key(location, species, Path(path_str).name) not in flagged_keys
        ]
        n_flagged_excluded = len(dataset.samples) - len(keep_indices)
        dataset.restrict_to_indices(keep_indices)
        logger.info(
            f"Dropped {n_flagged_excluded} species-flagged image(s); "
            f"dataset now {len(dataset.samples)} images."
        )

    n_classes   = len(dataset.classes)
    class_names: List[str] = dataset.classes

    sample_locations = [loc for _, _, _, loc in dataset.samples]
    sample_labels    = [lbl for _, lbl, _, _ in dataset.samples]

    # ── Index structures ─────────────────────────────────────────────────
    class_to_sample_indices: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(sample_labels):
        class_to_sample_indices[lbl].append(i)

    location_to_sample_indices: Dict[str, List[int]] = defaultdict(list)
    for i, loc in enumerate(sample_locations):
        location_to_sample_indices[loc].append(i)

    all_locations = sorted(location_to_sample_indices.keys())

    # Part-indexed pool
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

    class_to_labeled_indices: Dict[int, List[int]] = {
        c: [i for p in PARTS for i in class_to_part_to_indices[c][p]]
        for c in range(n_classes)
    }

    match_rate = n_annotated / max(1, len(dataset.samples))
    logger.info(
        f"Part-indexed: {n_annotated}/{len(dataset.samples)} images "
        f"({match_rate:.1%}) have valid part labels."
    )
    if match_rate < 0.80:
        raise RuntimeError(
            f"Only {match_rate:.1%} of images matched a part label. "
            "Expected >= 80%. Aborting."
        )
    empty_classes = [class_names[c] for c in range(n_classes) if not class_to_labeled_indices[c]]
    if empty_classes:
        raise RuntimeError(f"Classes with zero part-labelled images: {empty_classes}.")

    for cls_i, cls_name in enumerate(class_names):
        pool_str = "  ".join(
            f"{p}={len(class_to_part_to_indices[cls_i][p])}" for p in PARTS
        )
        logger.info(f"  {cls_name:<25s}  {pool_str}  (total={len(class_to_labeled_indices[cls_i])})")

    # ── Dataset metadata ──────────────────────────────────────────────────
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
    k_equivalent    = j_per_part * len(PARTS)
    n_query         = int(lolo_cfg.get("n_query", 5))
    min_image_draws = int(lolo_cfg.get("min_image_draws", 3))

    # j_per_query defaults to j_per_part when not set (or set to null)
    _jq_raw = lolo_cfg.get("j_per_query", None)
    j_per_query = j_per_part if (_jq_raw is None) else int(_jq_raw)

    _raw_seeds = lolo_cfg.get("gallery_seeds", None)
    gallery_seed  = int(lolo_cfg.get("gallery_seed", cfg.seed))
    gallery_seeds: List[int] = (
        [int(s) for s in _raw_seeds] if _raw_seeds else [gallery_seed]
    )
    n_gallery_seeds = len(gallery_seeds)

    logger.info(
        f"\nConfig: J={j_per_part}  J_query={j_per_query}  k_equivalent={k_equivalent}  "
        f"classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  gallery_seeds={gallery_seeds}"
    )
    logger.info(
        "Arms: [pb_query] PB gallery + PB query | "
        "[part_balanced] PB gallery + all query | "
        "[random_k] RND gallery + all query"
    )

    # ── Backbone + features ───────────────────────────────────────────────
    embedding_net = _load_backbone(cfg, device)

    def _normalise(raw: torch.Tensor) -> torch.Tensor:
        if classifier_type == "simpleshot" and ecfg.get("use_centering", True):
            return F.normalize(raw - raw.mean(dim=0), p=2, dim=1)
        return F.normalize(raw, p=2, dim=1)

    logger.info("Extracting features...")
    t0  = time.time()
    raw = _extract_raw_features(
        dataset, embedding_net.backbone, device,
        batch_size=64, num_workers=int(cfg.dataset.get("num_workers", 0)),
    )
    logger.info(f"  done in {time.time()-t0:.1f}s  shape={tuple(raw.shape)}")
    all_emb = _normalise(raw)

    # ── LOLO fold loop ────────────────────────────────────────────────────
    logger.info(f"\nLOLO PB+Query: {len(all_locations)} folds  J={j_per_part}  J_q={j_per_query}")
    per_location_results: Dict[str, Dict] = {}
    t_start = time.time()

    for fold_idx, held_out_loc in enumerate(all_locations):
        query_idxs = location_to_sample_indices[held_out_loc]
        if not query_idxs:
            continue

        single_loc_classes: set = {
            cls_i for cls_i, idxs in class_to_sample_indices.items()
            if not any(sample_locations[i] != held_out_loc for i in idxs)
        }

        # ── Three separate per-fold RNGs (fixed across gallery seeds) ─────
        query_rng_all  = random.Random(cfg.seed + fold_idx * 10_000)        # arms 2 & 3 groups
        query_rng_pb   = random.Random(cfg.seed + fold_idx * 10_000 + 1)    # arm 1 image selection
        query_rng_pb_g = random.Random(cfg.seed + fold_idx * 10_000 + 2)    # arm 1 groups

        # All-image query groups (arms 2 & 3)
        query_groups_all: Dict[int, List[List[int]]] = {}
        for cls_i in range(n_classes):
            if cls_i in single_loc_classes:
                continue
            sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
            if sp_query:
                query_groups_all[cls_i] = _sample_query_groups(
                    sp_query, n_query, min_image_draws, query_rng_all
                )

        # PB query selection (arm 1)
        pb_query_by_cls = _sample_part_balanced_query(
            class_to_part_to_indices, sample_locations, held_out_loc,
            j_per_query, query_rng_pb,
        )
        # Groups from PB query images
        query_groups_pb: Dict[int, List[List[int]]] = {}
        for cls_i, idxs in pb_query_by_cls.items():
            if cls_i in single_loc_classes:
                continue
            query_groups_pb[cls_i] = _sample_query_groups(
                idxs, n_query, min_image_draws, query_rng_pb_g
            )
        pb_query_idxs_flat = [i for idxs in pb_query_by_cls.values() for i in idxs]

        # Query composition (part counts actually sampled per species for arm 1)
        query_composition: Dict[str, Dict[str, int]] = {}
        for cls_i, cls_name in enumerate(class_names):
            if cls_i not in pb_query_by_cls:
                continue
            comp: Dict[str, int] = {}
            sampled_set = set(pb_query_by_cls[cls_i])
            for part in PARTS:
                comp[part] = sum(
                    1 for i in class_to_part_to_indices[cls_i].get(part, [])
                    if i in sampled_set and sample_locations[i] == held_out_loc
                )
            query_composition[cls_name] = comp

        # ── Multiple gallery seeds ────────────────────────────────────────
        pbq_seed_results:  List[Dict] = []   # arm 1: PB gallery + PB query
        pbg_seed_results:  List[Dict] = []   # arm 2: PB gallery + all query
        rnd_seed_results:  List[Dict] = []   # arm 3: RND gallery + all query
        pb_compositions:   List[Dict] = []

        for seed_idx, gseed in enumerate(gallery_seeds):
            gal_rng    = random.Random(gseed + fold_idx)
            rnd_rng    = random.Random(gseed + fold_idx + 999_999)

            pb_idx, pb_lbl, comp = _sample_part_balanced_gallery(
                class_to_part_to_indices, sample_locations, held_out_loc,
                j_per_part, gal_rng,
            )
            pb_compositions.append(comp)

            # Arm 1: PB gallery + PB query
            pbq_seed_results.append(_run_fold(
                pb_idx, pb_lbl, query_groups_pb, all_emb,
                n_classes, class_names, pb_query_idxs_flat, sample_labels,
                single_loc_classes, classifier_type, ecfg, device,
                head_seed=gseed + fold_idx,
            ))

            # Arm 2: PB gallery + all query
            pbg_seed_results.append(_run_fold(
                pb_idx, pb_lbl, query_groups_all, all_emb,
                n_classes, class_names, list(query_idxs), sample_labels,
                single_loc_classes, classifier_type, ecfg, device,
                head_seed=gseed + fold_idx,  # same head as arm 1 (same gallery)
            ))

            # Arm 3: RND gallery + all query
            rnd_idx, rnd_lbl = _sample_random_gallery(
                class_to_labeled_indices, sample_locations, held_out_loc,
                k_equivalent, rnd_rng,
            )
            rnd_seed_results.append(_run_fold(
                rnd_idx, rnd_lbl, query_groups_all, all_emb,
                n_classes, class_names, list(query_idxs), sample_labels,
                single_loc_classes, classifier_type, ecfg, device,
                head_seed=gseed + fold_idx + 999_999,
            ))

        # ── Average across gallery seeds ──────────────────────────────────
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
                    "per_seed": [
                        {"seed": gseed, "n_correct": e["n_correct"], "accuracy": e["accuracy"]}
                        for gseed, e in zip(gallery_seeds, sp_entries)
                    ] if n_gallery_seeds > 1 else None,
                }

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

        pbq_result = _avg_seed_results(pbq_seed_results)
        pbg_result = _avg_seed_results(pbg_seed_results)
        rnd_result = _avg_seed_results(rnd_seed_results)

        avg_composition: Dict[str, Dict[str, float]] = {}
        for cls_i, cls_name in enumerate(class_names):
            avg_composition[cls_name] = {
                part: float(np.mean([c[cls_i][part] for c in pb_compositions]))
                for part in PARTS
            }

        query_species_counts_all = {}
        for cls_i in range(n_classes):
            cnt = sum(1 for i in query_idxs if sample_labels[i] == cls_i)
            if cnt:
                query_species_counts_all[class_names[cls_i]] = cnt

        n_query_groups_all = sum(len(g) for g in query_groups_all.values())
        n_query_groups_pb  = sum(len(g) for g in query_groups_pb.values())

        fold_result: Dict = {
            "held_out_camera_type": location_camera_type[held_out_loc],
            "n_query_images_all": len(query_idxs),
            "n_query_images_pb":  len(pb_query_idxs_flat),
            "n_query_groups_all": n_query_groups_all,
            "n_query_groups_pb":  n_query_groups_pb,
            "query_species_counts": query_species_counts_all,
            "skipped_species": sorted(class_names[c] for c in single_loc_classes),
            "n_skipped_species": len(single_loc_classes),
            "pb_query":      pbq_result,
            "part_balanced": pbg_result,
            "random_k":      rnd_result,
            "gallery_composition": avg_composition,
            "query_composition":   query_composition,
        }

        per_location_results[held_out_loc] = fold_result

        pbq_acc = pbq_result["accuracy"]
        pbg_acc = pbg_result["accuracy"]
        rnd_acc = rnd_result["accuracy"]
        logger.info(
            f"  [{fold_idx+1:>2}/{len(all_locations)}] {held_out_loc:<35s}  "
            f"pbq={pbq_acc:.3f}  pb={pbg_acc:.3f}  rnd={rnd_acc:.3f}  "
            f"dQ={pbq_acc-pbg_acc:+.3f}"
        )

    elapsed = time.time() - t_start

    # ── Aggregate summaries ───────────────────────────────────────────────
    def _build_summary(strategy: str) -> Dict:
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
            "confusion_matrix": cm_global.tolist(),
        }

    pbq_summary = _build_summary("pb_query")
    pbg_summary = _build_summary("part_balanced")
    rnd_summary = _build_summary("random_k")

    # ── Log summary ───────────────────────────────────────────────────────
    logger.info(
        f"\nSummary  ({len(per_location_results)} locations, "
        f"J={j_per_part}, J_q={j_per_query}, elapsed={elapsed:.1f}s)"
    )
    logger.info(
        f"  [pb_query]      PB gal + PB query (J_q={j_per_query}): "
        f"mean={pbq_summary['mean_accuracy']:.4f}  +/-{pbq_summary['std_accuracy']:.4f}"
    )
    logger.info(
        f"  [part_balanced] PB gal + all query (k={k_equivalent}): "
        f"mean={pbg_summary['mean_accuracy']:.4f}  +/-{pbg_summary['std_accuracy']:.4f}"
    )
    logger.info(
        f"  [random_k]      RND gal + all query (k={k_equivalent}): "
        f"mean={rnd_summary['mean_accuracy']:.4f}  +/-{rnd_summary['std_accuracy']:.4f}"
    )
    logger.info(
        f"  delta (pb_query - part_balanced): "
        f"{pbq_summary['mean_accuracy'] - pbg_summary['mean_accuracy']:+.4f}  "
        f"[isolates effect of query balancing]"
    )
    logger.info(
        f"  delta (part_balanced - random_k): "
        f"{pbg_summary['mean_accuracy'] - rnd_summary['mean_accuracy']:+.4f}  "
        f"[isolates effect of gallery balancing]"
    )

    logger.info(f"\nPer-species accuracy (pooled, pb_query arm):")
    for cls_name in class_names:
        acc = pbq_summary["per_species_accuracy"][cls_name]
        acc_pb = pbg_summary["per_species_accuracy"][cls_name]
        delta = (acc - acc_pb) if (acc is not None and acc_pb is not None) else None
        logger.info(
            f"  {cls_name:<25s}  pbq={f'{acc:.4f}' if acc is not None else 'N/A':>7}  "
            f"pb={f'{acc_pb:.4f}' if acc_pb is not None else 'N/A':>7}  "
            f"d={f'{delta:+.4f}' if delta is not None else ' N/A':>7}"
        )

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "experiment_name":  cfg.experiment_name,
        "script":           "eval_lolo_pb_query.py",
        "timestamp":        datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds":  round(elapsed, 1),
        "config": {
            "j_per_part":            j_per_part,
            "j_per_query":           j_per_query,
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
            "exclude_species_flags": sorted(exclude_flags),
        },
        "dataset":            dataset_metadata,
        "n_flagged_excluded": n_flagged_excluded,
        "excluded_images":    excluded_images,
        "summaries": {
            "pb_query":      pbq_summary,
            "part_balanced": pbg_summary,
            "random_k":      rnd_summary,
        },
        "per_location": per_location_results,
    }

    out_path = Path(cfg.output_dir) / "lolo_pbpb_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
