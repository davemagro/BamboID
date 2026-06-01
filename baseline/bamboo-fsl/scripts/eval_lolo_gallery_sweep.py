"""Gallery Coverage Sweep — three gap types.

Demonstrates that the prototype-based gallery mechanism handles coverage gaps
without retraining:

  1. Quantity gap:   more images per species → better prototype → higher accuracy.
                     Sweeps k from 1 to 50.

  2. Part/view diversity gap:  a gallery restricted to one morphological view
                     type (leaf-only, node-only, …) hurts accuracy; balanced
                     coverage across all four part types heals it. Surrogate for
                     the seasonal-coverage claim (wet-season images would fill an
                     analogous gap).

  3. Location diversity gap:  a gallery drawn from a single collection site is
                     fragile; spreading across more sites forces the prototype to
                     average out site-specific appearance noise.

All three experiments share one feature-extraction pass (DINO ViT-S/16, clean
profile). Results are written to a single resumable JSON after every condition
completes, so the script can be interrupted and restarted safely.

Usage (from bamboo-fsl project root)::

    # Full run — all three experiments
    python scripts/eval_lolo_gallery_sweep.py

    # Smoke-test a single condition
    python scripts/eval_lolo_gallery_sweep.py \\
        quantity_sweep.k_values=[1] \\
        part_diversity.enabled=false \\
        location_diversity.enabled=false
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf

# Project root on sys.path first, then scripts dir (for eval_lolo import).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data.dataset import FewShotDataset
from src.data.transforms import get_eval_transform
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed

# Import reusable helpers from eval_lolo.py.  Safe because eval_lolo.py is
# guarded by ``if __name__ == "__main__": main()`` so the Hydra decorator does
# not fire on import.
from eval_lolo import (
    _composite_key,
    _load_flag_map,
    _load_part_map,
    _resolve_annotated_json,
    _parse_exclude_cells,
    _cell_keys_by_mode,
    _load_backbone,
    _extract_raw_features,
    _sample_gallery,
    _compute_ss_prototypes,
    _train_linear_head,
    _sample_query_groups,
    _predict_group,
)
from eval_lolo_part_balanced import _sample_part_balanced_gallery

PARTS = ("leaf", "internode_cluster", "node", "whole")


# ---------------------------------------------------------------------------
# New gallery samplers (not in existing scripts)
# ---------------------------------------------------------------------------

def _sample_single_part_gallery(
    class_to_part_to_indices: Dict[int, Dict[str, List[int]]],
    class_to_sample_indices: Dict[int, List[int]],
    sample_locations: List[str],
    held_out_loc: str,
    k: int,
    part: str,
    rng: random.Random,
) -> Tuple[List[int], List[int]]:
    """Sample k images of a single part type per species.

    Fallback hierarchy (ensures all classes always have a gallery prototype):
      1. k images of *part* from outside held-out location.
      2. All images of *part* from outside held-out location (if fewer than k).
      3. If no images of *part* exist for a species at all: fall back to the
         species' full image pool (any part), using the standard option-A policy
         (outside-then-full).
    """
    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    for cls_i in sorted(class_to_sample_indices.keys()):
        part_pools = class_to_part_to_indices.get(cls_i, {})
        all_part_idxs = part_pools.get(part, [])
        outside_part = [i for i in all_part_idxs if sample_locations[i] != held_out_loc]

        if outside_part:
            pool: List[int] = outside_part
        elif all_part_idxs:
            pool = all_part_idxs  # single-location species: option-A fallback
        else:
            # Species has no images of this part type — use full pool for this species.
            full = class_to_sample_indices.get(cls_i, [])
            full_outside = [i for i in full if sample_locations[i] != held_out_loc]
            pool = full_outside if full_outside else full

        if not pool:
            continue
        chosen = rng.sample(pool, min(k, len(pool)))
        gal_idx.extend(chosen)
        gal_lbl.extend([cls_i] * len(chosen))
    return gal_idx, gal_lbl


def _sample_location_restricted_gallery(
    class_to_sample_indices: Dict[int, List[int]],
    sample_locations: List[str],
    held_out_loc: str,
    k: int,
    max_locs: int,
    rng: random.Random,
    gallery_excluded_idx: frozenset = frozenset(),
) -> Tuple[List[int], List[int]]:
    """Sample k images per species from at most *max_locs* gallery source locations.

    ``max_locs == -1`` means no restriction (equivalent to :func:`_sample_gallery`).

    The same ``rng`` is used first to select which locations to allow and then to
    sample images within those locations — so both sources of randomness are
    controlled by a single seed.

    Fallback: if a species has no images in the chosen locations, falls back to
    the standard option-A policy (outside-then-full) so all classes always have
    gallery images.
    """
    available_locs = sorted({
        sample_locations[i]
        for i in range(len(sample_locations))
        if sample_locations[i] != held_out_loc
    })

    if max_locs == -1 or max_locs >= len(available_locs):
        allowed_locs = set(available_locs)
    else:
        allowed_locs = set(rng.sample(available_locs, max_locs))

    gal_idx: List[int] = []
    gal_lbl: List[int] = []
    for cls_i, idxs in sorted(class_to_sample_indices.items()):
        pool_full = [i for i in idxs if i not in gallery_excluded_idx]
        in_allowed = [i for i in pool_full if sample_locations[i] in allowed_locs]

        if in_allowed:
            pool: List[int] = in_allowed
        else:
            # Species absent from the chosen locations: fall back to standard option A.
            outside = [i for i in pool_full if sample_locations[i] != held_out_loc]
            pool = outside if outside else pool_full

        if not pool:
            continue
        chosen = rng.sample(pool, min(k, len(pool)))
        gal_idx.extend(chosen)
        gal_lbl.extend([cls_i] * len(chosen))
    return gal_idx, gal_lbl


# ---------------------------------------------------------------------------
# Core fold evaluation (shared across all three experiments)
# ---------------------------------------------------------------------------

def _eval_condition(
    all_locations: List[str],
    class_to_sample_indices: Dict[int, List[int]],
    location_to_sample_indices: Dict[str, List[int]],
    sample_locations: List[str],
    sample_labels: List[int],
    all_emb_clean: torch.Tensor,
    class_names: List[str],
    n_classes: int,
    gallery_seeds: List[int],
    n_query: int,
    min_image_draws: int,
    classifier_type: str,
    ecfg: DictConfig,
    device: torch.device,
    query_base_seed: int,
    gallery_sampler_fn: Callable[[str, random.Random], Tuple[List[int], List[int]]],
    label: str,
    logger: logging.Logger,
    query_excluded_idx: frozenset = frozenset(),
) -> Dict[str, Dict]:
    """Run LOLO evaluation for one experimental condition.

    ``gallery_sampler_fn(held_out_loc, rng)`` → ``(gal_idx, gal_lbl)``.

    Returns ``per_location_results`` mapping each held-out location to a dict
    with ``accuracy``, ``accuracy_std``, ``per_species``, and ``confusion_matrix``.
    """
    per_location_results: Dict[str, Dict] = {}

    for fold_idx, held_out_loc in enumerate(all_locations):
        query_idxs = [
            i for i in location_to_sample_indices[held_out_loc]
            if i not in query_excluded_idx
        ]
        if not query_idxs:
            continue

        # Species whose only images are at the held-out location: skip from scoring.
        single_loc_classes = {
            cls_i for cls_i, idxs in class_to_sample_indices.items()
            if not any(sample_locations[i] != held_out_loc for i in idxs)
        }

        # Build query groups once per fold (fixed across gallery seeds).
        query_rng = random.Random(query_base_seed + fold_idx * 10_000)
        query_groups_by_cls: Dict[int, List[List[int]]] = {}
        for cls_i in range(n_classes):
            sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
            if sp_query and cls_i not in single_loc_classes:
                query_groups_by_cls[cls_i] = _sample_query_groups(
                    sp_query, n_query, min_image_draws, query_rng
                )

        # Multiple gallery draws, averaged across seeds.
        seed_accs: List[float] = []
        sp_correct_seeds: Dict[int, List[float]] = {
            cls_i: [] for cls_i in query_groups_by_cls
        }
        # Confusion matrix summed over all seeds (mirrors eval_lolo.py behaviour).
        fold_conf = np.zeros((n_classes, n_classes), dtype=np.int64)

        for gseed in gallery_seeds:
            gal_rng = random.Random(gseed + fold_idx)
            gal_idx, gal_lbl = gallery_sampler_fn(held_out_loc, gal_rng)

            gallery_emb = all_emb_clean[gal_idx]
            gallery_labels = torch.tensor(gal_lbl, dtype=torch.long)

            if classifier_type == "simpleshot":
                prototypes: Optional[torch.Tensor] = _compute_ss_prototypes(
                    gallery_emb, gallery_labels, n_classes
                )
                head: Optional[torch.nn.Linear] = None
            else:
                head = _train_linear_head(
                    gallery_emb, gallery_labels, n_classes, device,
                    n_steps=int(ecfg.get("probe_n_steps", 100)),
                    lr=float(ecfg.get("probe_lr", 0.01)),
                    weight_decay=float(ecfg.get("probe_weight_decay", 1e-3)),
                )
                prototypes = None

            n_correct = 0
            n_total = 0
            sp_correct_this: Dict[int, int] = defaultdict(int)

            for cls_i, groups in query_groups_by_cls.items():
                for group in groups:
                    pred, _ = _predict_group(
                        group, all_emb_clean, classifier_type, prototypes, head, device
                    )
                    correct = int(pred == cls_i)
                    n_correct += correct
                    n_total += 1
                    sp_correct_this[cls_i] += correct
                    fold_conf[cls_i, pred] += 1

            seed_accs.append(n_correct / n_total if n_total else 0.0)
            for cls_i in query_groups_by_cls:
                sp_correct_seeds[cls_i].append(float(sp_correct_this[cls_i]))

        avg_acc = float(np.mean(seed_accs))

        # Per-species summary (averaged over seeds).
        per_species: Dict[str, Dict] = {}
        for cls_i, cls_name in enumerate(class_names):
            sp_query = [i for i in query_idxs if sample_labels[i] == cls_i]
            if not sp_query:
                continue
            if cls_i in single_loc_classes:
                per_species[cls_name] = {"skipped": True, "reason": "single_location_species"}
            elif cls_i in query_groups_by_cls:
                n_groups = len(query_groups_by_cls[cls_i])
                n_correct_mean = float(np.mean(sp_correct_seeds[cls_i]))
                per_species[cls_name] = {
                    "n_groups": n_groups,
                    "n_correct": n_correct_mean,
                    "accuracy": n_correct_mean / n_groups if n_groups else 0.0,
                }

        per_location_results[held_out_loc] = {
            "accuracy": avg_acc,
            "accuracy_std": float(np.std(seed_accs)) if len(gallery_seeds) > 1 else 0.0,
            "n_gallery_seeds": len(gallery_seeds),
            "per_species": per_species,
            "confusion_matrix": fold_conf.tolist(),
        }

        logger.info(
            f"  [{label}] [{fold_idx+1:>2}/{len(all_locations)}] "
            f"{held_out_loc:<35s} acc={avg_acc:.3f}"
        )

    return per_location_results


# ---------------------------------------------------------------------------
# Summary + JSON helpers
# ---------------------------------------------------------------------------

def _build_sweep_summary(
    per_location_results: Dict[str, Dict],
    class_names: List[str],
    n_classes: int,
) -> Dict:
    """Aggregate per-fold results into an overall condition summary."""
    loc_accs = [v["accuracy"] for v in per_location_results.values()]
    sp_correct: Dict[str, float] = {c: 0.0 for c in class_names}
    sp_total: Dict[str, int] = {c: 0 for c in class_names}
    global_conf = np.zeros((n_classes, n_classes), dtype=np.int64)

    for loc_data in per_location_results.values():
        for cls_name in class_names:
            sp = loc_data["per_species"].get(cls_name, {})
            if sp.get("skipped"):
                continue
            sp_correct[cls_name] += sp.get("n_correct", 0.0)
            sp_total[cls_name] += sp.get("n_groups", 0)
        cm = loc_data.get("confusion_matrix")
        if cm is not None:
            global_conf += np.array(cm, dtype=np.int64)

    return {
        "mean_accuracy": float(np.mean(loc_accs)),
        "std_accuracy": float(np.std(loc_accs)),
        "min_accuracy": float(min(loc_accs)),
        "max_accuracy": float(max(loc_accs)),
        "n_folds": len(loc_accs),
        "per_species_accuracy": {
            c: (float(sp_correct[c] / sp_total[c]) if sp_total[c] > 0 else None)
            for c in class_names
        },
        "confusion_matrix": global_conf.tolist(),
    }


def _atomic_write_json(path: Path, data: dict) -> None:
    """Write *data* to *path* atomically (write to .tmp, then rename)."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _load_existing(path: Path) -> dict:
    """Load existing sweep JSON, or return an empty skeleton."""
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        data.setdefault("quantity_sweep", {"per_k": {}})
        data["quantity_sweep"].setdefault("per_k", {})
        data.setdefault("part_diversity", {"per_strategy": {}})
        data["part_diversity"].setdefault("per_strategy", {})
        data.setdefault("location_diversity", {"per_max_locs": {}})
        data["location_diversity"].setdefault("per_max_locs", {})
        return data
    return {
        "quantity_sweep": {"per_k": {}},
        "part_diversity": {"per_strategy": {}},
        "location_diversity": {"per_max_locs": {}},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(
    version_base=None,
    config_path="../configs",
    config_name="config_eval_lolo_gallery_sweep",
)
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_gallery_sweep",
        log_file=log_dir / "eval_lolo_gallery_sweep.log",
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

    # ── Species-flag exclusion ────────────────────────────────────────────
    exclude_flags = set(cfg.lolo.get("exclude_species_flags", []))
    flag_map: Dict[str, str] = {}
    flagged_keys: set = set()
    if exclude_flags:
        annotated_json = _resolve_annotated_json(cfg)
        flag_map = _load_flag_map(annotated_json)
        flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
        logger.info(f"Excluding {len(flagged_keys)} species-flagged images.")
    else:
        logger.info("No species-flag exclusion (exclude_species_flags=[]).")

    # ── Part labels (needed for part_diversity experiment) ────────────────
    part_map: Dict[str, str] = {}
    if cfg.part_diversity.get("enabled", False):
        try:
            part_map = _load_part_map(_resolve_annotated_json(cfg))
            logger.info(f"Part labels loaded: {len(part_map)} images annotated.")
        except FileNotFoundError:
            logger.warning(
                "annotated.json not found — part_diversity experiment will be skipped."
            )

    # ── Per-cell (species x location) exclusion ───────────────────────────
    exclude_cells = _parse_exclude_cells(cfg)
    both_cells, gallery_cells, query_cells = _cell_keys_by_mode(exclude_cells)

    # ── Dataset ───────────────────────────────────────────────────────────
    manifest = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}
    dataset_exclude_cells = (
        OmegaConf.to_container(cfg.dataset.get("exclude_cells", None) or [], resolve=True)
        or []
    )
    if dataset_exclude_cells:
        logger.info(
            f"Dataset-level exclude_cells ({len(dataset_exclude_cells)}): "
            f"{dataset_exclude_cells}"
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

    # Drop species-flagged images + mode=both cell images.
    if flagged_keys or both_cells:
        keep = [
            i
            for i, (path_str, _, species, location) in enumerate(dataset.samples)
            if _composite_key(location, species, Path(path_str).name) not in flagged_keys
            and (location, species) not in both_cells
        ]
        n_removed = len(dataset.samples) - len(keep)
        dataset.restrict_to_indices(keep)
        logger.info(
            f"Removed {n_removed} image(s) (flagged + mode=both cells). "
            f"Dataset now {len(dataset.samples)} images."
        )

    n_classes = len(dataset.classes)
    class_names: List[str] = dataset.classes
    logger.info(f"Classes ({n_classes}): {class_names}")

    sample_locations = [loc for _, _, _, loc in dataset.samples]
    sample_labels = [lbl for _, lbl, _, _ in dataset.samples]

    # Standard index structures.
    class_to_sample_indices: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(sample_labels):
        class_to_sample_indices[lbl].append(i)

    location_to_sample_indices: Dict[str, List[int]] = defaultdict(list)
    for i, loc in enumerate(sample_locations):
        location_to_sample_indices[loc].append(i)

    all_locations = sorted(location_to_sample_indices.keys())
    logger.info(f"Locations ({len(all_locations)}): {all_locations}")

    gallery_excluded_idx: frozenset = frozenset(
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in gallery_cells
    )
    query_excluded_idx: frozenset = frozenset(
        i for i, (_, _, sp, loc) in enumerate(dataset.samples) if (loc, sp) in query_cells
    )

    # ── Part-indexed structures (for part_diversity experiment) ───────────
    # {cls_i: {part: [sample_idx, ...]}} — only images with valid part labels.
    class_to_part_to_indices: Dict[int, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    if part_map:
        for i, (path_str, lbl, sp, loc) in enumerate(dataset.samples):
            part = part_map.get(_composite_key(loc, sp, Path(path_str).name))
            if part in set(PARTS):
                class_to_part_to_indices[lbl][part].append(i)

    # Pre-filter gallery_excluded_idx out of the part-indexed pools.
    # Include all n_classes (even those with no part labels) so that
    # _sample_part_balanced_gallery sees every class and can apply its
    # own fallback logic per species.
    filtered_ctp2i: Dict[int, Dict[str, List[int]]] = {
        cls_i: {
            part: [
                j for j in class_to_part_to_indices.get(cls_i, {}).get(part, [])
                if j not in gallery_excluded_idx
            ]
            for part in PARTS
        }
        for cls_i in range(n_classes)
    }

    # ── Self-contained dataset metadata (embedded in result JSON) ─────────
    species_locations: Dict[str, set] = {c: set() for c in class_names}
    for _, _, species, location in dataset.samples:
        species_locations[species].add(location)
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
        "single_location_species": sorted(
            s for s, locs in species_locations.items() if len(locs) == 1
        ),
        "n_part_labelled": len(part_map) if part_map else 0,
    }

    # ── LOLO config ───────────────────────────────────────────────────────
    classifier_type = cfg.evaluation.classifier
    ecfg = cfg.evaluation
    lolo_cfg = cfg.lolo
    gallery_seeds = [int(s) for s in lolo_cfg.gallery_seeds]
    n_query = int(lolo_cfg.get("n_query", 10))
    min_image_draws = int(lolo_cfg.get("min_image_draws", 5))
    query_base_seed = int(cfg.seed)
    logger.info(
        f"LOLO: classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  gallery_seeds={gallery_seeds}"
    )

    # ── Backbone + feature extraction (one pass, shared by all experiments) ─
    embedding_net = _load_backbone(cfg, device)
    logger.info("Extracting features (clean)...")
    t0 = time.time()
    raw = _extract_raw_features(
        dataset,
        embedding_net.backbone,
        device,
        batch_size=64,
        num_workers=int(cfg.dataset.get("num_workers", 0)),
    )
    logger.info(f"  done in {time.time()-t0:.1f}s  shape={tuple(raw.shape)}")

    if classifier_type == "simpleshot" and ecfg.get("use_centering", True):
        all_emb_clean = F.normalize(raw - raw.mean(dim=0), p=2, dim=1)
    else:
        all_emb_clean = F.normalize(raw, p=2, dim=1)

    # ── Load existing results (resumability) ─────────────────────────────
    out_path = Path(cfg.output_dir) / cfg.output_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined = _load_existing(out_path)

    combined.update({
        "experiment_name": cfg.experiment_name,
        "script": "eval_lolo_gallery_sweep.py",
        "backbone": cfg.model.backbone,
        "classifier": classifier_type,
        "n_query": n_query,
        "min_image_draws": min_image_draws,
        "gallery_seeds": gallery_seeds,
        "exclude_species_flags": sorted(exclude_flags),
        "dataset": dataset_metadata,
    })

    # Common keyword args for _eval_condition (identical for all experiments).
    _common = dict(
        all_locations=all_locations,
        class_to_sample_indices=class_to_sample_indices,
        location_to_sample_indices=location_to_sample_indices,
        sample_locations=sample_locations,
        sample_labels=sample_labels,
        all_emb_clean=all_emb_clean,
        class_names=class_names,
        n_classes=n_classes,
        gallery_seeds=gallery_seeds,
        n_query=n_query,
        min_image_draws=min_image_draws,
        classifier_type=classifier_type,
        ecfg=ecfg,
        device=device,
        query_base_seed=query_base_seed,
        logger=logger,
        query_excluded_idx=query_excluded_idx,
    )

    # =======================================================================
    # EXPERIMENT 1: QUANTITY SWEEP
    # =======================================================================
    if cfg.quantity_sweep.get("enabled", True):
        k_values = [int(k) for k in cfg.quantity_sweep.k_values]
        combined["quantity_sweep"]["k_values"] = k_values
        logger.info(f"\n{'='*60}")
        logger.info(f"EXPERIMENT 1 — QUANTITY SWEEP  k={k_values}")
        logger.info(f"{'='*60}")

        for k in k_values:
            k_str = str(k)
            if k_str in combined["quantity_sweep"]["per_k"]:
                logger.info(f"[qty k={k}] already computed, skipping")
                continue

            logger.info(f"\n--- quantity_sweep  k={k} ---")
            t0 = time.time()

            def _make_qty_sampler(k_val: int, excl: frozenset) -> Callable:
                def sampler(held_out_loc: str, rng: random.Random):
                    return _sample_gallery(
                        class_to_sample_indices, sample_locations, held_out_loc,
                        k_val, rng, gallery_excluded_idx=excl,
                    )
                return sampler

            per_loc = _eval_condition(
                **_common,
                gallery_sampler_fn=_make_qty_sampler(k, gallery_excluded_idx),
                label=f"qty k={k}",
            )
            summary = _build_sweep_summary(per_loc, class_names, n_classes)
            combined["quantity_sweep"]["per_k"][k_str] = {
                "k_shot": k,
                "n_gallery_seeds": len(gallery_seeds),
                **summary,
                "per_location": per_loc,
            }
            _atomic_write_json(out_path, combined)
            logger.info(
                f"[qty k={k}] done in {time.time()-t0:.1f}s — "
                f"mean_acc={summary['mean_accuracy']:.4f}"
            )

    # =======================================================================
    # EXPERIMENT 2: PART/VIEW DIVERSITY
    # =======================================================================
    if cfg.part_diversity.get("enabled", True):
        if not part_map:
            logger.warning(
                "part_diversity.enabled=true but no part labels available. "
                "Skipping experiment 2."
            )
        else:
            k_budget = int(cfg.part_diversity.k_budget)
            j_per_part = k_budget // len(PARTS)
            strategies = [str(s) for s in cfg.part_diversity.strategies]
            combined["part_diversity"]["k_budget"] = k_budget
            combined["part_diversity"]["j_per_part"] = j_per_part
            combined["part_diversity"]["strategies"] = strategies
            logger.info(f"\n{'='*60}")
            logger.info(
                f"EXPERIMENT 2 — PART/VIEW DIVERSITY  "
                f"k_budget={k_budget}  j_per_part={j_per_part}  "
                f"strategies={strategies}"
            )
            logger.info(f"{'='*60}")

            for strategy in strategies:
                if strategy in combined["part_diversity"]["per_strategy"]:
                    logger.info(f"[part {strategy}] already computed, skipping")
                    continue

                logger.info(f"\n--- part_diversity  strategy={strategy} ---")
                t0 = time.time()

                if strategy == "random_k":
                    def _make_random_sampler(k_val: int, excl: frozenset) -> Callable:
                        def sampler(held_out_loc: str, rng: random.Random):
                            return _sample_gallery(
                                class_to_sample_indices, sample_locations, held_out_loc,
                                k_val, rng, gallery_excluded_idx=excl,
                            )
                        return sampler
                    sampler_fn = _make_random_sampler(k_budget, gallery_excluded_idx)

                elif strategy == "part_balanced":
                    def _make_pb_sampler(ctp2i: dict, j: int) -> Callable:
                        def sampler(held_out_loc: str, rng: random.Random):
                            gal_idx, gal_lbl, _ = _sample_part_balanced_gallery(
                                ctp2i, sample_locations, held_out_loc, j, rng,
                            )
                            return gal_idx, gal_lbl
                        return sampler
                    sampler_fn = _make_pb_sampler(filtered_ctp2i, j_per_part)

                elif strategy.endswith("_only"):
                    # e.g. "leaf_only" → part="leaf",
                    #      "internode_cluster_only" → part="internode_cluster"
                    part_name = strategy[: -len("_only")]
                    if part_name not in set(PARTS):
                        logger.warning(
                            f"Strategy '{strategy}' maps to part '{part_name}' "
                            f"which is not in {PARTS}. Skipping."
                        )
                        continue

                    def _make_part_sampler(
                        ctp2i: dict,
                        cls2idx: dict,
                        part: str,
                        k_val: int,
                    ) -> Callable:
                        def sampler(held_out_loc: str, rng: random.Random):
                            return _sample_single_part_gallery(
                                ctp2i, cls2idx, sample_locations, held_out_loc,
                                k_val, part, rng,
                            )
                        return sampler
                    sampler_fn = _make_part_sampler(
                        filtered_ctp2i,
                        class_to_sample_indices,
                        part_name,
                        k_budget,
                    )

                else:
                    logger.warning(f"Unknown strategy '{strategy}', skipping.")
                    continue

                per_loc = _eval_condition(
                    **_common,
                    gallery_sampler_fn=sampler_fn,
                    label=f"part {strategy}",
                )
                summary = _build_sweep_summary(per_loc, class_names, n_classes)
                combined["part_diversity"]["per_strategy"][strategy] = {
                    **summary,
                    "per_location": per_loc,
                }
                _atomic_write_json(out_path, combined)
                logger.info(
                    f"[part {strategy}] done in {time.time()-t0:.1f}s — "
                    f"mean_acc={summary['mean_accuracy']:.4f}"
                )

    # =======================================================================
    # EXPERIMENT 3: LOCATION DIVERSITY
    # =======================================================================
    if cfg.location_diversity.get("enabled", True):
        k_shot = int(cfg.location_diversity.k_shot)
        max_locs_raw = [int(v) for v in cfg.location_diversity.max_gallery_locs_values]
        combined["location_diversity"]["k_shot"] = k_shot
        combined["location_diversity"]["max_gallery_locs_values"] = [
            "all" if v == -1 else v for v in max_locs_raw
        ]
        logger.info(f"\n{'='*60}")
        logger.info(
            f"EXPERIMENT 3 — LOCATION DIVERSITY  "
            f"k={k_shot}  max_locs={combined['location_diversity']['max_gallery_locs_values']}"
        )
        logger.info(f"{'='*60}")

        for max_locs in max_locs_raw:
            ml_key = "all" if max_locs == -1 else str(max_locs)
            if ml_key in combined["location_diversity"]["per_max_locs"]:
                logger.info(f"[loc max_locs={ml_key}] already computed, skipping")
                continue

            logger.info(f"\n--- location_diversity  max_locs={ml_key} ---")
            t0 = time.time()

            def _make_loc_sampler(k_val: int, ml: int, excl: frozenset) -> Callable:
                def sampler(held_out_loc: str, rng: random.Random):
                    return _sample_location_restricted_gallery(
                        class_to_sample_indices, sample_locations, held_out_loc,
                        k_val, ml, rng, gallery_excluded_idx=excl,
                    )
                return sampler

            per_loc = _eval_condition(
                **_common,
                gallery_sampler_fn=_make_loc_sampler(k_shot, max_locs, gallery_excluded_idx),
                label=f"loc max={ml_key}",
            )
            summary = _build_sweep_summary(per_loc, class_names, n_classes)
            combined["location_diversity"]["per_max_locs"][ml_key] = {
                **summary,
                "per_location": per_loc,
            }
            _atomic_write_json(out_path, combined)
            logger.info(
                f"[loc max_locs={ml_key}] done in {time.time()-t0:.1f}s — "
                f"mean_acc={summary['mean_accuracy']:.4f}"
            )

    # ── Finalize ─────────────────────────────────────────────────────────
    combined["timestamp"] = datetime.now().isoformat(timespec="seconds")
    _atomic_write_json(out_path, combined)
    logger.info(f"\nAll experiments complete. Results saved -> {out_path}")


if __name__ == "__main__":
    main()
