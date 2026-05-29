"""Aggregated-query leave-out-species OOD benchmark (deployment-realistic).

Companion to ``scripts/eval_ood.py``. Same leave-out-species protocol, same four
post-hoc methods (MSP / Energy / Mahalanobis / kNN), same metrics — but the TEST
side is scored on AVERAGED multi-shot query groups instead of single images.

Why: in the field the device captures several photos of one plant and averages
their embeddings before deciding (predict_aggregated). Averaging suppresses
per-image noise, so OOD separation should improve over the single-image numbers
from eval_ood.py. This script quantifies that gain.

What stays the same vs eval_ood.py (imported and reused — single source of truth):
  * Backbone load + embedding cache (`_get_embeddings`).
  * Fold construction + degeneracy guard (`_build_folds`).
  * Per-KNOWN-species fit/test split (`_split_known`) — held-out species still
    contribute ZERO to any fit step.
  * FIT side: linear head (`_train_linear_head`), Mahalanobis (shared covariance),
    kNN bank — all built from INDIVIDUAL known fit images (the gallery is per-image).
  * Scorers (MSP/Energy/Mahalanobis/kNN), metrics (AUROC/FPR95/AUPR), aggregation.
  * annotated.json species-flag exclusion.

What changes: the ID test images and the OOD (held-out) images are grouped per
species into query groups of ``n_query`` (via the same overlapping-group sampler
as eval_lolo.py). Each group's per-image L2-normalized embeddings are averaged and
re-normalized (normalize -> mean -> renormalize, identical to eval_lolo._predict_group
and the deployed predict_aggregated). Every method then scores these AGGREGATED
embeddings. UNIFORM CONVENTION unchanged: higher score == more OOD.

Results saved to results/<experiment_name>/ood_results.json (same schema as
eval_ood.py, plus n_query / min_image_draws and per-fold group counts).

Usage (from bamboo-fsl project root)::

    python scripts/eval_ood_aggregated.py
    python scripts/eval_ood_aggregated.py ood.n_query=5 ood.min_image_draws=3
    python scripts/eval_ood_aggregated.py ood.holdout_species=bolo,tinik,budha,bagacay
"""

from __future__ import annotations

import json
import logging
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import roc_auc_score

# Make sibling script importable, then reuse it as the single source of truth.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood as base  # noqa: E402

from src.data.dataset import FewShotDataset  # noqa: E402
from src.data.transforms import get_eval_transform  # noqa: E402
from src.utils.logging import setup_logger  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402

METHODS = base.METHODS


# ---------------------------------------------------------------------------
# Query-group sampling + aggregation
# ---------------------------------------------------------------------------

def _sample_query_groups(
    indices: List[int],
    n_query: int,
    min_image_draws: int,
    rng: random.Random,
) -> List[List[int]]:
    """Generate query groups so every image appears in >= min_image_draws groups.

    Copied verbatim from scripts/eval_lolo.py to keep the grouping identical to
    the established LOLO aggregation. For n_images >= n_query: concatenate
    min_image_draws random permutations, then partition into groups of n_query
    (last group padded). For n_images < n_query: draw min_image_draws groups,
    each sampling n_query images with replacement.
    """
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


def _aggregate_groups(
    emb_norm_all: torch.Tensor,
    groups: List[List[int]],
) -> torch.Tensor:
    """Average each group's L2-normalized embeddings, then re-normalize.

    Mirrors eval_lolo._predict_group and the deployed predict_aggregated:
    normalize -> mean -> renormalize. Returns (n_groups, D).
    """
    out = []
    for g in groups:
        mean = emb_norm_all[g].mean(dim=0, keepdim=True)
        out.append(F.normalize(mean, p=2, dim=1))
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs",
            config_name="config_eval_ood_aggregated")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_ood_agg",
        log_file=log_dir / "eval_ood_aggregated.log",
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

    # ── Dataset (ALL species) with robust tensor-cache resolution ─────────
    manifest = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}
    image_size = int(cfg.dataset.image_size)
    configured_cache = cfg.dataset.get("precomputed_cache", None)
    derived_cache = (
        Path(cfg.dataset.root).resolve() / ".cache" / f"eval_tensors_{image_size}_v1.pt"
    )
    if configured_cache is not None and Path(configured_cache).exists():
        precomputed_cache = configured_cache
    elif derived_cache.exists():
        precomputed_cache = str(derived_cache)
        logger.info(f"Using tensor cache derived from dataset.root: {derived_cache}")
    else:
        precomputed_cache = None
        logger.info("No precomputed tensor cache found; PIL-decoding for one-time extraction.")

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

    # ── Embeddings (shared cache with eval_ood.py) ────────────────────────
    embeddings, paths, sample_species, sample_locs = base._get_embeddings(
        cfg, dataset, device, logger
    )
    embeddings = embeddings.float()

    # ── Species-flag exclusion (identical to eval_ood.py) ─────────────────
    n_flagged_excluded = 0
    exclude_flags = set(cfg.ood.get("exclude_species_flags", []) or [])
    if exclude_flags:
        ann_path = Path(cfg.ood.annotated_json)
        if not ann_path.exists():
            ann_path = Path(__file__).resolve().parent.parent / cfg.ood.annotated_json
        if not ann_path.exists():
            logger.warning(
                f"annotated.json not found ('{cfg.ood.annotated_json}', also tried "
                f"{ann_path}); NO species-flag exclusion applied."
            )
        else:
            flag_map = base._load_species_flags(ann_path)
            flagged_keys = {k for k, v in flag_map.items() if v in exclude_flags}
            logger.info(
                f"Loaded {len(flag_map)} species_flag annotation(s); "
                f"excluding {len(flagged_keys)} flagged {sorted(exclude_flags)}."
            )
            keep = [
                i for i, (p, sp, loc) in enumerate(zip(paths, sample_species, sample_locs))
                if base._composite_key(loc, sp, Path(p).name) not in flagged_keys
            ]
            n_flagged_excluded = len(sample_species) - len(keep)
            if flagged_keys and n_flagged_excluded == 0:
                logger.warning(
                    "annotated.json has flagged images but NONE matched the dataset — "
                    "the annotated<->disk join may have broken."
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

    # Per-image L2-normalized embeddings (constant across folds) — groups index
    # into this; aggregation = normalize -> mean -> renormalize.
    emb_norm_all = base._l2(embeddings)

    ocfg = cfg.ood
    n_holdout = int(ocfg.n_holdout)
    n_folds = int(ocfg.n_folds)
    fold_seed = int(ocfg.get("seed", cfg.seed))
    id_train_frac = float(ocfg.id_train_frac)
    min_images = int(ocfg.min_images_per_known)
    n_query = int(ocfg.n_query)
    min_image_draws = int(ocfg.min_image_draws)
    knn_k = int(ocfg.knn_k)
    knn_metric = str(ocfg.knn_metric)
    energy_T = float(ocfg.energy_T)
    maha_eps = float(ocfg.mahalanobis_eps)
    probe_n_steps = int(ocfg.probe_n_steps)
    probe_lr = float(ocfg.probe_lr)
    probe_wd = float(ocfg.probe_weight_decay)
    redraw_attempts = int(ocfg.get("redraw_attempts", 50))

    if knn_metric not in ("cosine", "euclidean"):
        raise ValueError(f"knn_metric must be cosine|euclidean, got {knn_metric}")

    raw_holdout = ocfg.get("holdout_species", None)
    holdout_species = None
    if raw_holdout:
        if isinstance(raw_holdout, str):
            holdout_species = [s.strip() for s in raw_holdout.split(",") if s.strip()]
        else:
            holdout_species = [str(s) for s in raw_holdout]

    folds = base._build_folds(
        all_species, n_holdout, n_folds, fold_seed, species_counts,
        min_images, redraw_attempts, holdout_species, logger,
    )
    logger.info(f"Running {len(folds)} fold(s); n_query={n_query}, min_image_draws={min_image_draws}.")

    # ── Per-fold evaluation ───────────────────────────────────────────────
    fold_results: List[dict] = []
    for f, held_out in enumerate(folds):
        known_species = [s for s in all_species if s not in held_out]
        known_to_label = {sp: i for i, sp in enumerate(known_species)}
        n_known = len(known_species)

        split_seed = fold_seed + 1000 * (f + 1)
        fit, id_test = base._split_known(species_to_indices, known_species, id_train_frac, split_seed)

        # FIT side (per-image, unchanged from eval_ood.py).
        fit_idx = [i for i, _ in fit]
        fit_norm = base._l2(embeddings[fit_idx])
        fit_labels = torch.tensor([known_to_label[sp] for _, sp in fit], dtype=torch.long)

        t_fit = time.time()
        head, lp_loss, lp_train_acc = base._train_linear_head(
            fit_norm, fit_labels, n_known, device, probe_n_steps, probe_lr, probe_wd
        )
        maha = base.MahalanobisScorer(eps=maha_eps)
        maha.fit(fit_norm, fit_labels, n_known)
        knn = base.KNNScorer(k=knn_k, metric=knn_metric)
        knn.fit(fit_norm)
        fit_secs = time.time() - t_fit

        # TEST side: build AGGREGATED query groups (the change).
        gr_rng = random.Random(split_seed + 777)

        id_sp_to_idx: Dict[str, List[int]] = defaultdict(list)
        for gi, sp in id_test:
            id_sp_to_idx[sp].append(gi)
        id_groups: List[List[int]] = []
        id_group_labels: List[int] = []
        for sp, idxs in id_sp_to_idx.items():
            for g in _sample_query_groups(idxs, n_query, min_image_draws, gr_rng):
                id_groups.append(g)
                id_group_labels.append(known_to_label[sp])

        ood_groups: List[List[int]] = []
        ood_group_species: List[str] = []
        for sp in held_out:
            for g in _sample_query_groups(species_to_indices[sp], n_query, min_image_draws, gr_rng):
                ood_groups.append(g)
                ood_group_species.append(sp)

        id_agg = _aggregate_groups(emb_norm_all, id_groups)     # (M_id, D), normalized
        ood_agg = _aggregate_groups(emb_norm_all, ood_groups)   # (M_ood, D), normalized
        id_labels_t = torch.tensor(id_group_labels, dtype=torch.long)
        ood_species_arr = np.array(ood_group_species)

        n_ood_imgs = sum(len(species_to_indices[s]) for s in held_out)
        logger.info(
            f"[Fold {f}] held_out={held_out} | known={n_known} | n_fit={len(fit_idx)} "
            f"| id_groups={len(id_groups)} ood_groups={len(ood_groups)} "
            f"(from id_imgs={len(id_test)} ood_imgs={n_ood_imgs})"
        )

        # Closed-set accuracy on AGGREGATED ID groups (deployment-realistic sanity).
        id_logits = base._logits(head, id_agg, device)
        id_closed_set_acc = float((id_logits.argmax(1) == id_labels_t).float().mean())
        ood_logits = base._logits(head, ood_agg, device)

        method_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
            "msp": (base.score_msp(id_logits), base.score_msp(ood_logits)),
            "energy": (base.score_energy(id_logits, energy_T), base.score_energy(ood_logits, energy_T)),
            "mahalanobis": (maha.score(id_agg), maha.score(ood_agg)),
            "knn": (knn.score(id_agg), knn.score(ood_agg)),
        }

        methods_out: Dict[str, dict] = {}
        for m in METHODS:
            id_s, ood_s = method_scores[m]
            assert np.isfinite(id_s).all() and np.isfinite(ood_s).all(), f"{m}: non-finite scores"
            assert id_s.shape == (len(id_groups),) and ood_s.shape == (len(ood_groups),), f"{m}: bad shape"
            if np.median(ood_s) <= np.median(id_s):
                logger.warning(
                    f"[Fold {f}] {m}: OOD median ({np.median(ood_s):.4f}) <= ID median "
                    f"({np.median(id_s):.4f}) — poor separation on this fold."
                )
            mres = base._ood_metrics(id_s, ood_s)

            per_species: Dict[str, dict] = {}
            for sp in held_out:
                mask = ood_species_arr == sp
                sp_scores = ood_s[mask]
                labels = np.concatenate([np.zeros(len(id_s)), np.ones(len(sp_scores))])
                scores = np.concatenate([id_s, sp_scores])
                per_species[sp] = {
                    "auroc": float(roc_auc_score(labels, scores)),
                    "mean_ood_score": float(np.mean(sp_scores)),
                    "n_groups": int(mask.sum()),
                }
            mres["per_holdout_species"] = per_species
            methods_out[m] = mres

        fold_results.append({
            "fold": f,
            "holdout_species": held_out,
            "known_species": known_species,
            "n_known": n_known,
            "n_fit": len(fit_idx),
            "n_id_test_images": len(id_test),
            "n_id_test_groups": len(id_groups),
            "n_ood_test_groups": len(ood_groups),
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
        logger.info(f"[Fold {f}] id_closed_set_acc(agg)={id_closed_set_acc:.4f}")

    # ── Aggregate across folds (mean +/- std) ─────────────────────────────
    summary: Dict[str, dict] = {}
    for m in METHODS:
        summary[m] = {
            "auroc": base._agg([fr["methods"][m]["auroc"] for fr in fold_results]),
            "fpr95": base._agg([fr["methods"][m]["fpr95"] for fr in fold_results]),
            "aupr_ood": base._agg([fr["methods"][m]["aupr_ood"] for fr in fold_results]),
            "aupr_id": base._agg([fr["methods"][m]["aupr_id"] for fr in fold_results]),
        }
    summary["id_closed_set_acc"] = base._agg([fr["id_closed_set_acc"] for fr in fold_results])

    ranking = sorted(
        ((m, summary[m]["auroc"]["mean"]) for m in METHODS),
        key=lambda kv: (kv[1] is not None, kv[1]),
        reverse=True,
    )
    summary["ranking_by_auroc"] = [[m, v] for m, v in ranking]

    per_species_auroc: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for fr in fold_results:
        for m in METHODS:
            for sp, d in fr["methods"][m]["per_holdout_species"].items():
                per_species_auroc[sp][m].append(d["auroc"])
    per_species_difficulty: Dict[str, dict] = {}
    for sp, by_method in per_species_auroc.items():
        all_aurocs = [v for vals in by_method.values() for v in vals]
        per_species_difficulty[sp] = {
            "mean_auroc_overall": float(np.mean(all_aurocs)),
            "n_times_held_out": max(len(v) for v in by_method.values()),
            "mean_auroc_by_method": {m: base._agg(by_method[m])["mean"] for m in by_method},
        }
    summary["per_species_difficulty"] = dict(
        sorted(per_species_difficulty.items(), key=lambda kv: kv[1]["mean_auroc_overall"])
    )

    results = {
        "experiment_name": cfg.experiment_name,
        "mode": "aggregated_query",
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
            "n_query": n_query,
            "min_image_draws": min_image_draws,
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

    logger.info("=" * 64)
    logger.info(f"Aggregated-query OOD summary ({len(folds)} folds, n_query={n_query}, mean +/- std):")
    logger.info(f"{'method':<14}{'AUROC':>16}{'FPR@95':>16}{'AUPR_ood':>16}")
    for m, _ in ranking:
        a, fp, ap = summary[m]["auroc"], summary[m]["fpr95"], summary[m]["aupr_ood"]
        logger.info(
            f"{m:<14}{a['mean']:.4f}+/-{a['std']:.4f}   "
            f"{fp['mean']:.4f}+/-{fp['std']:.4f}   {ap['mean']:.4f}+/-{ap['std']:.4f}"
        )
    sacc = summary["id_closed_set_acc"]
    logger.info(f"ID closed-set acc (aggregated): {sacc['mean']:.4f} +/- {sacc['std']:.4f}")
    logger.info(f"Best by AUROC: {ranking[0][0]}")
    logger.info("=" * 64)


if __name__ == "__main__":
    main()
