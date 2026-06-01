"""LOLO evaluation: per-part QUERY ablation (which morphological part carries the signal?).

Holds the gallery FIXED (plain random-k, the canonical plain-LOLO prototype) and
varies only *which part the query is built from*. For each held-out
(location, species) it scores five query arms against the identical gallery+head:

  all                 — all images at the held-out site            [= canonical LOLO query]
  leaf                — only leaf images at the held-out site
  internode_cluster   — only internode_cluster images
  node                — only node images
  whole               — only whole-plant images

Each part arm draws ONLY from images at the held-out location (queries must come
from the truly unseen site — no cross-location fallback). A query group is the
aggregated multi-image decision (n_query images averaged in embedding space,
mirroring deployment / predict_aggregated). A cell with fewer than n_query images
of a part samples with replacement, so the arm still measures "a session of only
part-p shots", aggregated.

Why this answers the question
-----------------------------
The yellow-tiring cells, green-tiring's leaf-occluded internodes, and the global
"do leaves hurt?" hunch all reduce to: *which part, queried alone, classifies the
held-out site, and which part drags the mixed (all) query down?* This isolates it.
If leaf-only arms crater while node-only arms hold, the deployable fix is
part-weighted embedding averaging in the identify pipeline.

Comparability
-------------
Different parts have different availability per cell, so each arm's own pooled
accuracy is over a *different* set of cells (apples-to-oranges). The ``matched``
summary fixes this: it pools only over cells where ALL FOUR parts are present, so
every arm scores the identical cells. Treat ``matched`` as the headline; the
per-arm own-scope numbers are context.

The gallery is random-k (k = lolo.k_shot); the same gallery + classifier is shared
by all five arms within a (fold, gallery-seed), so the ONLY thing varying across
arms is the query part. Query group composition is fixed across gallery seeds (only
the gallery draw varies between seeds), matching eval_lolo_pb_query.py.

Usage (from bamboo-fsl project root)::

    python scripts/eval_lolo_per_part_query.py
    python scripts/eval_lolo_per_part_query.py lolo.k_shot=50 lolo.n_query=10 \\
        experiment_name=eval_lolo_perpart_k50_q10
    # purest single-image per-part signal (no aggregation):
    python scripts/eval_lolo_per_part_query.py lolo.n_query=1 lolo.min_image_draws=1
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
# Constants
# ---------------------------------------------------------------------------

PARTS = ("leaf", "internode_cluster", "node", "whole")
ARMS = ("all",) + PARTS
ARM_IDX = {arm: i for i, arm in enumerate(ARMS)}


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
# Gallery sampling — plain random-k (held fixed across arms)
# ---------------------------------------------------------------------------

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
# Query group sampling + prediction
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
    with torch.no_grad():
        return int(head(avg_emb.to(device)).argmax(dim=1).cpu().item())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Scoring one arm against a fixed classifier
# ---------------------------------------------------------------------------

def _score_arm(
    arm_groups: Dict[int, Tuple[List[List[int]], int]],
    all_emb: torch.Tensor,
    n_classes: int,
    class_names: List[str],
    classifier_type: str,
    prototypes: Optional[torch.Tensor],
    head: Optional[nn.Linear],
    device: torch.device,
) -> Dict:
    """Score one query arm (cls_i -> (groups, n_source_images)) against a fixed
    classifier. Returns accuracy / per-species / confusion-matrix for this arm."""
    n_correct_total = 0
    n_groups_total  = 0
    per_species: Dict[str, Dict] = {}
    cm = np.zeros((n_classes, n_classes), dtype=float)

    for cls_i, (groups, n_imgs) in sorted(arm_groups.items()):
        n_correct_sp = 0
        for g in groups:
            pred = _predict_group(g, all_emb, classifier_type, prototypes, head, device)
            n_correct_sp += int(pred == cls_i)
            cm[cls_i, pred] += 1
        n_groups = len(groups)
        per_species[class_names[cls_i]] = {
            "n_images":  n_imgs,
            "n_groups":  n_groups,
            "n_correct": n_correct_sp,
            "accuracy":  n_correct_sp / n_groups if n_groups else 0.0,
        }
        n_correct_total += n_correct_sp
        n_groups_total  += n_groups

    return {
        "accuracy":         n_correct_total / n_groups_total if n_groups_total else 0.0,
        "n_correct":        n_correct_total,
        "n_groups":         n_groups_total,
        "per_species":      per_species,
        "confusion_matrix": cm,
    }


def _avg_seed_results(
    seed_results: List[Dict], gallery_seeds: List[int], class_names: List[str]
) -> Dict:
    """Average an arm's per-seed results across gallery seeds.

    n_groups is fixed across seeds (only the gallery draw varies), so the pooled
    mean and seed mean coincide; the seed dimension's contribution is the ±std,
    which isolates gallery-draw (support-set) stability."""
    n_seeds = len(gallery_seeds)
    accs    = [r["accuracy"] for r in seed_results]
    avg_acc = float(np.mean(accs))
    std_acc = float(np.std(accs)) if n_seeds > 1 else 0.0

    avg_per_species: Dict[str, Dict] = {}
    for cls_name in class_names:
        sp_entries = [r["per_species"][cls_name] for r in seed_results
                      if cls_name in r["per_species"]]
        if not sp_entries:
            continue
        sp_accs = [e["accuracy"] for e in sp_entries]
        avg_per_species[cls_name] = {
            "n_images":     sp_entries[0]["n_images"],
            "n_groups":     sp_entries[0]["n_groups"],
            "n_correct":    float(np.mean([e["n_correct"] for e in sp_entries])),
            "accuracy":     float(np.mean(sp_accs)),
            "accuracy_std": float(np.std(sp_accs)) if n_seeds > 1 else 0.0,
            "per_seed": [
                {"seed": s, "n_correct": e["n_correct"], "accuracy": e["accuracy"]}
                for s, e in zip(gallery_seeds, sp_entries)
            ] if n_seeds > 1 else None,
        }

    cm_sum = np.sum([r["confusion_matrix"] for r in seed_results], axis=0)
    return {
        "accuracy":         avg_acc,
        "accuracy_std":     std_acc,
        "n_seeds":          n_seeds,
        "n_correct":        float(np.mean([r["n_correct"] for r in seed_results])),
        "n_groups":         int(np.mean([r["n_groups"] for r in seed_results])),
        "per_species":      avg_per_species,
        "confusion_matrix": cm_sum.tolist(),
        "per_seed": [
            {"seed": s, "accuracy": r["accuracy"]}
            for s, r in zip(gallery_seeds, seed_results)
        ] if n_seeds > 1 else None,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_lolo_per_part_query")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_lolo_perpart",
        log_file=log_dir / "eval_lolo_per_part_query.log",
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

    # Part-indexed pool (per class, per part) — used for both gallery pool and
    # per-part query selection.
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

    # Gallery pool = all part-labelled images (same universe the part arms draw
    # from, so the comparison is on equal footing).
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

    # ── Dataset metadata ──────────────────────────────────────────────────
    rpi_prefixes = list(cfg.lolo.get("rpi_location_prefixes", []))
    location_camera_type = _build_camera_map(all_locations, rpi_prefixes)

    species_locations: Dict[str, set] = {c: set() for c in class_names}
    for _, _lbl, species, location in dataset.samples:
        species_locations[species].add(location)
    single_location_species = sorted(s for s, locs in species_locations.items() if len(locs) == 1)

    dataset_metadata = {
        "root": str(cfg.dataset.root),
        "image_size": int(cfg.dataset.get("image_size", 224)),
        "n_samples_used": len(dataset.samples),
        "n_classes": n_classes,
        "n_locations": len(all_locations),
        "class_names": class_names,
        "locations": all_locations,
        "single_location_species": single_location_species,
        "location_camera_type": location_camera_type,
        "n_part_unlabelled": n_missing_part,
        "part_match_rate": round(match_rate, 4),
        "excluded_cells": dataset.excluded_cells,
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
    k_shot          = int(lolo_cfg.k_shot)
    n_query         = int(lolo_cfg.get("n_query", 5))
    min_image_draws = int(lolo_cfg.get("min_image_draws", 3))

    _raw_seeds = lolo_cfg.get("gallery_seeds", None)
    gallery_seed  = int(lolo_cfg.get("gallery_seed", cfg.seed))
    gallery_seeds: List[int] = (
        [int(s) for s in _raw_seeds] if _raw_seeds else [gallery_seed]
    )

    logger.info(
        f"\nConfig: k_shot={k_shot}  classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  gallery_seeds={gallery_seeds}"
    )
    logger.info(f"Query arms (shared gallery+head per fold/seed): {list(ARMS)}")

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
    logger.info(f"\nLOLO per-part query: {len(all_locations)} folds  k_shot={k_shot}")
    per_location_results: Dict[str, Dict] = {}
    t_start = time.time()

    for fold_idx, held_out_loc in enumerate(all_locations):
        query_idxs = location_to_sample_indices[held_out_loc]
        if not query_idxs:
            continue

        single_loc_classes = {
            cls_i for cls_i, idxs in class_to_sample_indices.items()
            if not any(sample_locations[i] != held_out_loc for i in idxs)
        }

        # ── Build per-arm query groups (fixed across gallery seeds) ────────
        # Each arm gets its own deterministic RNG so the arms are independent
        # but reproducible.
        arm_groups: Dict[str, Dict[int, Tuple[List[List[int]], int]]] = {a: {} for a in ARMS}
        query_part_availability: Dict[str, Dict[str, int]] = {}

        for cls_i in range(n_classes):
            if cls_i in single_loc_classes:
                continue
            # Part availability at the held-out site for this species.
            avail = {
                p: [i for i in class_to_part_to_indices[cls_i][p]
                    if sample_locations[i] == held_out_loc]
                for p in PARTS
            }
            avail_counts = {p: len(avail[p]) for p in PARTS}
            if any(avail_counts.values()):
                query_part_availability[class_names[cls_i]] = avail_counts

            # arm "all": every part-labelled image at the held-out site.
            all_idxs = [i for p in PARTS for i in avail[p]]
            if all_idxs:
                rng = random.Random(cfg.seed + fold_idx * 10_000 + ARM_IDX["all"])
                arm_groups["all"][cls_i] = (
                    _sample_query_groups(all_idxs, n_query, min_image_draws, rng),
                    len(all_idxs),
                )
            # part arms.
            for p in PARTS:
                if not avail[p]:
                    continue
                rng = random.Random(cfg.seed + fold_idx * 10_000 + ARM_IDX[p])
                arm_groups[p][cls_i] = (
                    _sample_query_groups(avail[p], n_query, min_image_draws, rng),
                    len(avail[p]),
                )

        # ── Multiple gallery seeds (gallery + head shared by all arms) ─────
        arm_seed_results: Dict[str, List[Dict]] = {a: [] for a in ARMS}

        for gseed in gallery_seeds:
            gal_rng = random.Random(gseed + fold_idx)
            gal_idx, gal_lbl = _sample_random_gallery(
                class_to_labeled_indices, sample_locations, held_out_loc, k_shot, gal_rng,
            )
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
                    head_seed=gseed + fold_idx,
                )
                prototypes = None

            for arm in ARMS:
                arm_seed_results[arm].append(_score_arm(
                    arm_groups[arm], all_emb, n_classes, class_names,
                    classifier_type, prototypes, head, device,
                ))

        arm_results = {
            arm: _avg_seed_results(arm_seed_results[arm], gallery_seeds, class_names)
            for arm in ARMS
        }

        # Cells where all four parts are present at this location (common support).
        matched_species = sorted(
            sp for sp, counts in query_part_availability.items()
            if all(counts[p] > 0 for p in PARTS)
        )

        fold_result: Dict = {
            "held_out_camera_type": location_camera_type[held_out_loc],
            "n_query_images_all": len(query_idxs),
            "skipped_species":   sorted(class_names[c] for c in single_loc_classes),
            "n_skipped_species": len(single_loc_classes),
            "query_part_availability": query_part_availability,
            "matched_species":   matched_species,
            "arms": arm_results,
        }
        per_location_results[held_out_loc] = fold_result

        accs = {arm: arm_results[arm]["accuracy"] for arm in ARMS}
        logger.info(
            f"  [{fold_idx+1:>2}/{len(all_locations)}] {held_out_loc:<35s}  "
            f"all={accs['all']:.3f}  leaf={accs['leaf']:.3f}  "
            f"inter={accs['internode_cluster']:.3f}  node={accs['node']:.3f}  "
            f"whole={accs['whole']:.3f}"
        )

    elapsed = time.time() - t_start

    # ── Per-arm summaries (own scope — each arm over its available cells) ──
    def _arm_summary(arm: str) -> Dict:
        loc_accs = [
            v["arms"][arm]["accuracy"]
            for v in per_location_results.values()
            if v["arms"][arm]["n_groups"] > 0
        ]
        sp_correct: Dict[str, float] = {c: 0.0 for c in class_names}
        sp_total:   Dict[str, int]   = {c: 0 for c in class_names}
        cm_global = np.zeros((n_classes, n_classes), dtype=float)
        for loc_data in per_location_results.values():
            ad = loc_data["arms"][arm]
            for cls_name, sp in ad["per_species"].items():
                sp_correct[cls_name] += sp["n_correct"]
                sp_total[cls_name]   += sp["n_groups"]
            cm_global += np.asarray(ad["confusion_matrix"], dtype=float)
        total_correct = sum(sp_correct.values())
        total_groups  = sum(sp_total.values())
        return {
            "mean_accuracy":   float(np.mean(loc_accs)) if loc_accs else None,   # fold-mean
            "std_accuracy":    float(np.std(loc_accs)) if loc_accs else None,
            "min_accuracy":    float(min(loc_accs)) if loc_accs else None,
            "max_accuracy":    float(max(loc_accs)) if loc_accs else None,
            "pooled_accuracy": (total_correct / total_groups) if total_groups else None,
            "n_locations":     len(loc_accs),
            "n_groups":        int(total_groups),
            "per_species_accuracy": {
                c: (sp_correct[c] / sp_total[c] if sp_total[c] > 0 else None)
                for c in class_names
            },
            "confusion_matrix": cm_global.tolist(),
        }

    per_arm_summary = {arm: _arm_summary(arm) for arm in ARMS}

    # ── Matched summary (only cells where ALL four parts are present) ──────
    # Every arm scores the identical (location, species) cells, so per-arm
    # accuracies are directly comparable. Reported both pooled (group-weighted)
    # and cell-macro (each cell equal weight).
    matched_cells: List[Tuple[str, str]] = []
    for loc, loc_data in per_location_results.items():
        for sp in loc_data["matched_species"]:
            matched_cells.append((loc, sp))

    def _matched_arm(arm: str) -> Dict:
        nc_pool = 0.0
        ng_pool = 0
        cell_accs: List[float] = []
        sp_correct: Dict[str, float] = defaultdict(float)
        sp_total:   Dict[str, int]   = defaultdict(int)
        for loc, sp in matched_cells:
            entry = per_location_results[loc]["arms"][arm]["per_species"].get(sp)
            if entry is None or entry["n_groups"] == 0:
                continue
            nc_pool += entry["n_correct"]
            ng_pool += entry["n_groups"]
            cell_accs.append(entry["accuracy"])
            sp_correct[sp] += entry["n_correct"]
            sp_total[sp]   += entry["n_groups"]
        return {
            "pooled_accuracy":    (nc_pool / ng_pool) if ng_pool else None,
            "cell_macro_accuracy": float(np.mean(cell_accs)) if cell_accs else None,
            "cell_macro_std":      float(np.std(cell_accs)) if cell_accs else None,
            "n_cells":            len(cell_accs),
            "n_groups":           int(ng_pool),
            "per_species_accuracy": {
                sp: (sp_correct[sp] / sp_total[sp] if sp_total[sp] > 0 else None)
                for sp in sorted(sp_total)
            },
        }

    matched_summary = {
        "n_matched_cells": len(matched_cells),
        "matched_cells": [{"location": l, "species": s} for l, s in matched_cells],
        "per_arm": {arm: _matched_arm(arm) for arm in ARMS},
    }

    # ── Log summary ───────────────────────────────────────────────────────
    logger.info(
        f"\nSummary  ({len(per_location_results)} locations, k_shot={k_shot}, "
        f"n_query={n_query}, elapsed={elapsed:.1f}s)"
    )
    logger.info("  Per-arm (own scope — each arm over its available cells):")
    for arm in ARMS:
        s = per_arm_summary[arm]
        if s["mean_accuracy"] is None:
            logger.info(f"    {arm:<18s}  (no cells)")
            continue
        logger.info(
            f"    {arm:<18s}  fold-mean={s['mean_accuracy']:.4f} ±{s['std_accuracy']:.4f}  "
            f"pooled={s['pooled_accuracy']:.4f}  "
            f"(folds={s['n_locations']}, groups={s['n_groups']})"
        )
    logger.info(
        f"\n  Matched comparison (cells with ALL 4 parts present — "
        f"{matched_summary['n_matched_cells']} cells; every arm scores the same cells):"
    )
    base = matched_summary["per_arm"]["all"]["pooled_accuracy"]
    for arm in ARMS:
        m = matched_summary["per_arm"][arm]
        if m["pooled_accuracy"] is None:
            logger.info(f"    {arm:<18s}  (no matched cells)")
            continue
        delta = (m["pooled_accuracy"] - base) if base is not None else 0.0
        logger.info(
            f"    {arm:<18s}  pooled={m['pooled_accuracy']:.4f}  "
            f"cell-macro={m['cell_macro_accuracy']:.4f} ±{m['cell_macro_std']:.4f}  "
            f"d(vs all)={delta:+.4f}  (cells={m['n_cells']}, groups={m['n_groups']})"
        )

    logger.info("\n  Per-species pooled accuracy by arm (own scope):")
    header = "    " + f"{'species':<22s}" + "".join(f"{a[:8]:>9s}" for a in ARMS)
    logger.info(header)
    for cls_name in class_names:
        cells = []
        for arm in ARMS:
            v = per_arm_summary[arm]["per_species_accuracy"][cls_name]
            cells.append(f"{v*100:>8.1f}" if v is not None else f"{'--':>8s}")
        logger.info(f"    {cls_name:<22s}" + "".join(f" {c}" for c in cells))

    # ── Save results ──────────────────────────────────────────────────────
    results = {
        "experiment_name": cfg.experiment_name,
        "script":          "eval_lolo_per_part_query.py",
        "timestamp":       datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
        "arms":            list(ARMS),
        "config": {
            "k_shot":                k_shot,
            "parts":                 list(PARTS),
            "n_query":               n_query,
            "min_image_draws":       min_image_draws,
            "gallery_seeds":         gallery_seeds,
            "n_gallery_seeds":       len(gallery_seeds),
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
            "per_arm": per_arm_summary,
            "matched": matched_summary,
        },
        "per_location": per_location_results,
    }

    out_path = Path(cfg.output_dir) / "lolo_per_part_query_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
