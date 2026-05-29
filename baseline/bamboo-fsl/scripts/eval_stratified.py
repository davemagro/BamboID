"""Stratified capture-condition robustness evaluation for bamboo FSL.

Tests whether a gallery built under ONE capture condition (e.g. midday light,
sunny weather) still identifies query plants photographed under OTHER conditions
(afternoon, overcast, rainy). This is the deployment concern: the reference
library is collected on good dry-season days — does identification survive when
a user photographs in different light or in the rain?

Methodology (mirrors eval_lolo.py with a condition tag replacing location):
  Gallery:  k images per species sampled from `gallery_condition`. If a species
            has fewer than k images in that condition, fall back to its full
            pool (option A) so the gallery always has all 13 classes as
            distractors; such species are flagged `gallery_fallback`.
  Query:    every remaining image, scored within a subgroup keyed by its OWN
            condition value. The subgroup equal to the gallery condition is the
            in-condition ceiling; every other subgroup is a cross-condition test.
            One gallery → in-condition vs cross-condition delta, apples to apples.
  Aggregation: query images are grouped into non-overlapping sets of n_query and
            averaged before classification (the canonical deployment mode).

Condition tags are read from a Label Studio export (`annotations_path`) and
joined to dataset samples by filename. Supported fields: time_of_day, weather,
environment, primary_part.

Confounding note: capture conditions are correlated with collection trip / site
/ camera by design, so this is a robustness-under-realistic-conditions demo, not
a clean causal isolation — same framing as the LOLO experiments.

Usage (from bamboo-fsl project root)::

    # Time-of-day: gallery from midday, query split midday/afternoon/morning
    python scripts/eval_stratified.py \\
        stratified.condition_field=time_of_day \\
        stratified.gallery_condition=midday \\
        experiment_name=eval_stratified_tod_midday

    # Weather: gallery from sunny, query split sunny/partly_cloudy/rainy
    python scripts/eval_stratified.py \\
        stratified.condition_field=weather \\
        stratified.gallery_condition=sunny \\
        experiment_name=eval_stratified_weather_sunny

    # Environment: gallery from open, query split open/partial/shaded
    python scripts/eval_stratified.py \\
        stratified.condition_field=environment \\
        stratified.gallery_condition=open \\
        experiment_name=eval_stratified_env_open
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig, ListConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts

from src.data.dataset import FewShotDataset
from src.data.transforms import get_eval_transform
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed

# Reuse the battle-tested LOLO primitives (backbone load, feature extraction,
# classifier fitting, query grouping, group prediction).
from eval_lolo import (
    _load_backbone,
    _extract_raw_features,
    _compute_ss_prototypes,
    _train_linear_head,
    _sample_query_groups,
    _predict_group,
)


# ---------------------------------------------------------------------------
# Annotation join
# ---------------------------------------------------------------------------

def _build_condition_map(
    annotations_path: Path,
    condition_field: str,
    exclude_values: Set[str],
) -> Dict[str, Optional[str]]:
    """Map image filename -> condition value for `condition_field`.

    Values in `exclude_values` (and empty/None) become None (treated as untagged).
    """
    with open(annotations_path) as f:
        tasks = json.load(f)

    cond_map: Dict[str, Optional[str]] = {}
    for task in tasks:
        data = task.get("data", {})
        fname = data.get("filename")
        if not fname:
            continue
        anns = task.get("annotations", [])
        value: Optional[str] = None
        if anns:
            for r in anns[0].get("result", []):
                if r.get("from_name") == condition_field:
                    choices = r.get("value", {}).get("choices", [])
                    value = choices[0] if choices else None
                    break
        if value in exclude_values:
            value = None
        cond_map[fname] = value
    return cond_map


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_stratified")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_stratified",
        log_file=log_dir / "eval_stratified.log",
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

    scfg = cfg.stratified
    condition_field = str(scfg.condition_field)

    # gallery_condition may be a single value or a list (mixed-condition gallery)
    raw_gc = scfg.gallery_condition
    if isinstance(raw_gc, (list, ListConfig)):
        gallery_vals: Set[str] = {str(v) for v in raw_gc}
    else:
        gallery_vals = {str(raw_gc)}
    exclude_values: Set[str] = {str(v) for v in scfg.get("exclude_values", [])}

    classifier_type = cfg.evaluation.classifier
    ecfg            = cfg.evaluation
    k_shot          = int(scfg.k_shot)
    n_query         = int(scfg.get("n_query", 5))
    min_image_draws = int(scfg.get("min_image_draws", 3))
    paired_min      = int(scfg.get("paired_min_images", 15))
    _raw_seeds      = scfg.get("gallery_seeds", None)
    gallery_seeds: List[int] = (
        [int(s) for s in _raw_seeds] if _raw_seeds else [int(cfg.seed)]
    )
    n_gallery_seeds = len(gallery_seeds)

    # ── Dataset (all 13 classes) ─────────────────────────────────────────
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
    )
    logger.info(f"Dataset: {dataset}")

    n_classes   = len(dataset.classes)
    class_names: List[str] = dataset.classes

    sample_labels = [lbl for _, lbl, _, _ in dataset.samples]
    sample_files  = [Path(p).name for p, _, _, _ in dataset.samples]

    # ── Join condition tags ──────────────────────────────────────────────
    cond_map = _build_condition_map(
        Path(scfg.annotations_path), condition_field, exclude_values
    )
    sample_cond: List[Optional[str]] = [cond_map.get(fn) for fn in sample_files]

    n_unmatched = sum(1 for fn in sample_files if fn not in cond_map)
    n_untagged  = sum(1 for c in sample_cond if c is None)
    if n_unmatched:
        logger.warning(
            f"{n_unmatched} dataset images had no matching filename in the "
            f"annotation export (treated as untagged)."
        )
    logger.info(
        f"Condition field '{condition_field}': "
        f"{len(sample_cond) - n_untagged}/{len(sample_cond)} samples tagged "
        f"({n_untagged} untagged/excluded)."
    )

    # Condition value distribution
    cond_counts: Dict[str, int] = defaultdict(int)
    for c in sample_cond:
        cond_counts[str(c)] += 1
    logger.info(f"Condition distribution: {dict(sorted(cond_counts.items()))}")

    class_to_indices: Dict[int, List[int]] = defaultdict(list)
    for i, lbl in enumerate(sample_labels):
        class_to_indices[lbl].append(i)

    # Query subgroups = all observed condition values (non-None), gallery first.
    observed_vals = sorted({c for c in sample_cond if c is not None})
    in_cond_vals  = [v for v in observed_vals if v in gallery_vals]
    cross_vals    = [v for v in observed_vals if v not in gallery_vals]
    subgroup_vals = in_cond_vals + cross_vals  # in-condition subgroups first
    logger.info(
        f"Gallery condition: {sorted(gallery_vals)}  |  "
        f"query subgroups: {subgroup_vals}"
    )

    # ── Backbone + clean features (once) ─────────────────────────────────
    embedding_net = _load_backbone(cfg, device)
    num_workers   = int(cfg.dataset.get("num_workers", 0))

    logger.info("Extracting clean features...")
    t0  = time.time()
    raw = _extract_raw_features(
        dataset, embedding_net.backbone, device,
        batch_size=64, num_workers=num_workers,
    )
    logger.info(f"  done in {time.time()-t0:.1f}s  shape={tuple(raw.shape)}")

    def _normalise(r: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F
        if classifier_type == "simpleshot" and ecfg.get("use_centering", True):
            return F.normalize(r - r.mean(dim=0), p=2, dim=1)
        return F.normalize(r, p=2, dim=1)

    all_emb = _normalise(raw)

    # ── Seed loop ─────────────────────────────────────────────────────────
    # seed_results[seed_idx][subgroup_val][cls_name] = {n_correct, n_groups, n_images}
    seed_results: List[Dict[str, Dict[str, Dict]]] = []
    gallery_fallback_classes: Set[str] = set()

    logger.info(
        f"\nStratified eval  field={condition_field}  k={k_shot}  "
        f"classifier={classifier_type}  n_query={n_query}  "
        f"min_image_draws={min_image_draws}  seeds={gallery_seeds}"
    )
    t_start = time.time()

    for seed_idx, gseed in enumerate(gallery_seeds):
        gal_rng = random.Random(gseed)

        # Sample gallery: k per class from gallery-condition pool (fallback full).
        gal_idx: List[int] = []
        gal_lbl: List[int] = []
        for cls_i in sorted(class_to_indices):
            pool = [i for i in class_to_indices[cls_i] if sample_cond[i] in gallery_vals]
            if len(pool) < k_shot:
                pool = class_to_indices[cls_i]
                gallery_fallback_classes.add(class_names[cls_i])
            chosen = gal_rng.sample(pool, min(k_shot, len(pool)))
            gal_idx.extend(chosen)
            gal_lbl.extend([cls_i] * len(chosen))
        gal_set = set(gal_idx)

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
            )
            prototypes = None

        this_seed: Dict[str, Dict[str, Dict]] = {}
        for sg_idx, sv in enumerate(subgroup_vals):
            per_species: Dict[str, Dict] = {}
            for cls_i in sorted(class_to_indices):
                cls_name = class_names[cls_i]
                sp_query = [
                    i for i in class_to_indices[cls_i]
                    if sample_cond[i] == sv and i not in gal_set
                ]
                if not sp_query:
                    continue
                q_rng  = random.Random(gseed * 100003 + sg_idx * 131 + cls_i)
                groups = _sample_query_groups(sp_query, n_query, min_image_draws, q_rng)
                n_correct = sum(
                    int(_predict_group(g, all_emb, classifier_type, prototypes, head, device) == cls_i)
                    for g in groups
                )
                per_species[cls_name] = {
                    "n_images":  len(sp_query),
                    "n_groups":  len(groups),
                    "n_correct": n_correct,
                }
            this_seed[sv] = per_species
        seed_results.append(this_seed)

    elapsed = time.time() - t_start

    # ── Average across seeds + build summaries ───────────────────────────
    def _mean(xs: List[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    def _std(xs: List[float]) -> float:
        return float(np.std(xs)) if len(xs) > 1 else 0.0

    subgroup_summaries: Dict[str, Dict] = {}
    for sv in subgroup_vals:
        # Per-species accuracy averaged across seeds.
        per_species: Dict[str, Dict] = {}
        for cls_name in class_names:
            accs, ncorr, ngroups, nimg = [], [], None, None
            for sr in seed_results:
                e = sr[sv].get(cls_name)
                if e is None:
                    continue
                accs.append(e["n_correct"] / e["n_groups"])
                ncorr.append(e["n_correct"])
                ngroups = e["n_groups"]   # fixed grouping size; last wins
                nimg = e["n_images"]
            if not accs:
                continue
            per_species[cls_name] = {
                "n_images":     nimg,
                "n_groups":     ngroups,
                "accuracy":     _mean(accs),
                "accuracy_std": _std(accs),
            }

        # Pooled overall accuracy per seed, then averaged (matches LOLO pooling).
        pooled_per_seed = []
        for sr in seed_results:
            tot_c = sum(e["n_correct"] for e in sr[sv].values())
            tot_g = sum(e["n_groups"] for e in sr[sv].values())
            pooled_per_seed.append(tot_c / tot_g if tot_g else 0.0)
        macro_per_seed = []
        for sr in seed_results:
            sp_accs = [e["n_correct"] / e["n_groups"] for e in sr[sv].values()]
            macro_per_seed.append(_mean(sp_accs))

        subgroup_summaries[sv] = {
            "is_in_condition":     sv in gallery_vals,
            "n_species":           len(per_species),
            "pooled_accuracy":     _mean(pooled_per_seed),
            "pooled_accuracy_std": _std(pooled_per_seed),
            "macro_accuracy":      _mean(macro_per_seed),
            "macro_accuracy_std":  _std(macro_per_seed),
            "per_species":         per_species,
        }

    # ── Paired in-condition vs cross-condition deltas ─────────────────────
    # Compare each cross subgroup to the in-condition ceiling over the SAME set
    # of species (those with >= paired_min query images in both subgroups). This
    # is the apples-to-apples robustness claim.
    paired_comparisons: Dict[str, Dict] = {}
    for in_v in in_cond_vals:
        in_species = subgroup_summaries[in_v]["per_species"]
        for cross_v in cross_vals:
            cross_species = subgroup_summaries[cross_v]["per_species"]
            shared = [
                c for c in class_names
                if c in in_species and c in cross_species
                and in_species[c]["n_images"] >= paired_min
                and cross_species[c]["n_images"] >= paired_min
            ]
            if not shared:
                continue
            rows = []
            for c in shared:
                rows.append({
                    "species":        c,
                    "in_accuracy":    in_species[c]["accuracy"],
                    "cross_accuracy": cross_species[c]["accuracy"],
                    "delta":          cross_species[c]["accuracy"] - in_species[c]["accuracy"],
                    "in_n_images":    in_species[c]["n_images"],
                    "cross_n_images": cross_species[c]["n_images"],
                })
            in_macro    = _mean([r["in_accuracy"] for r in rows])
            cross_macro = _mean([r["cross_accuracy"] for r in rows])
            paired_comparisons[f"{in_v}_to_{cross_v}"] = {
                "gallery_condition": in_v,
                "query_condition":   cross_v,
                "n_species":         len(shared),
                "species":           shared,
                "in_macro_accuracy":    in_macro,
                "cross_macro_accuracy": cross_macro,
                "macro_delta":          cross_macro - in_macro,
                "per_species":          rows,
            }

    # ── Log summary ───────────────────────────────────────────────────────
    logger.info(
        f"\nStratified summary  (field={condition_field}, "
        f"gallery={sorted(gallery_vals)}, k={k_shot}, n_query={n_query}, "
        f"seeds={n_gallery_seeds}, elapsed={elapsed:.1f}s)"
    )
    if gallery_fallback_classes:
        logger.info(
            f"  Gallery fallback (had <{k_shot} in gallery condition, used full "
            f"pool): {sorted(gallery_fallback_classes)}"
        )
    logger.info(f"  {'subgroup':<18}{'role':<14}{'pooled':>9}{'±std':>8}{'macro':>9}{'n_sp':>6}")
    logger.info("  " + "-" * 64)
    for sv in subgroup_vals:
        s = subgroup_summaries[sv]
        role = "in-condition" if s["is_in_condition"] else "cross-cond"
        logger.info(
            f"  {sv:<18}{role:<14}{s['pooled_accuracy']:>9.4f}"
            f"{s['pooled_accuracy_std']:>8.4f}{s['macro_accuracy']:>9.4f}"
            f"{s['n_species']:>6}"
        )

    for key, pc in paired_comparisons.items():
        logger.info(
            f"\n  Paired [{key}]  ({pc['n_species']} species, >= {paired_min} imgs both):"
        )
        logger.info(
            f"    in-condition macro={pc['in_macro_accuracy']:.4f}  "
            f"cross macro={pc['cross_macro_accuracy']:.4f}  "
            f"delta={pc['macro_delta']:+.4f}"
        )
        for r in sorted(pc["per_species"], key=lambda x: x["delta"]):
            logger.info(
                f"      {r['species']:<22} in={r['in_accuracy']:.3f} "
                f"cross={r['cross_accuracy']:.3f} delta={r['delta']:+.3f}  "
                f"(n {r['in_n_images']}->{r['cross_n_images']})"
            )

    # ── Save ────────────────────────────────────────────────────────────
    results = {
        "experiment_name":   cfg.experiment_name,
        "backbone":          cfg.model.backbone,
        "classifier":        classifier_type,
        "condition_field":   condition_field,
        "gallery_condition": sorted(gallery_vals),
        "k_shot":            k_shot,
        "n_query":           n_query,
        "gallery_seeds":     gallery_seeds,
        "n_gallery_seeds":   n_gallery_seeds,
        "paired_min_images": paired_min,
        "n_classes":         n_classes,
        "class_names":       class_names,
        "condition_distribution": dict(sorted(cond_counts.items())),
        "gallery_fallback_classes": sorted(gallery_fallback_classes),
        "n_untagged_samples": n_untagged,
        "subgroup_vals":     subgroup_vals,
        "subgroup_summaries": subgroup_summaries,
        "paired_comparisons": paired_comparisons,
    }
    out_path = Path(cfg.output_dir) / "stratified_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()
