"""Rejection-threshold calibration & stability study for the FSOSR reject gate.

Phase 1 already chose the OOD *method* (MSP / Energy on aggregated queries,
~0.97 AUROC). This script answers the remaining deployment question: what
threshold ``tau`` turns an OOD *score* into an accept/reject decision, and can a
single ``tau`` be fixed at build time (STATIC) or must it be recomputed as the
user registers more species (DYNAMIC)?

Calibration principle (no OOD leakage)
--------------------------------------
In the field there is no labelled "unregistered species" set to tune against, so
``tau`` is set purely from KNOWN in-distribution scores as a quantile::

    tau = quantile(cal_ID_scores, 1 - budget)

Because higher score == more OOD, a query is REJECTED when ``score >= tau``. By
construction this rejects ``budget`` of KNOWN plants (a controlled FALSE-REJECT
rate); the resulting OOD recall (fraction of unregistered species correctly
rejected) is then *measured*, not chosen. This is the conformal framing
(Angelopoulos & Bates 2021): you control the false-reject rate, the rejection
power is whatever the score separation gives you.

Three-way per-KNOWN-species split (held-out OOD species contribute ZERO to both
fit AND calibrate -- no leakage):

    fit  -> train the LP head + Mahalanobis/kNN stats (per-image gallery)
    cal  -> set tau                       (aggregated ID query groups)
    test -> report realized FRR + recall  (aggregated)

All cal/test scoring runs on AGGREGATED multi-shot query groups -- the deployment
path -- reusing eval_ood_aggregated's grouping + averaging helpers.

Two studies in one run
----------------------
Study 1 (calibration + static-vs-dynamic), at the configured n_holdout (fixed
n_known so composition, not class count, is the only variable):
  * budget sweep -> for each false-reject budget, realized FRR and OOD recall.
  * DYNAMIC: each fold calibrates tau on its own cal split (= "recompute tau on
    every registration"). Realized FRR should sit near the budget.
  * STATIC (leave-one-fold-out): tau calibrated on the *other* folds' pooled cal
    scores, applied to the held fold -- tests whether one fixed number transfers
    across species compositions. High realized-FRR variance => static won't do.

Study 2 (threshold stability vs registered-species count): sweep n_holdout so
n_known varies, and record the calibrated tau per method at ``ref_budget``.
Logit-based scores (MSP/Energy) are expected to DRIFT with n_known (max-softmax
shrinks as classes are added); feature-based scores (kNN/Mahalanobis) should stay
flat. A sloped tau-vs-n_known curve means that method needs dynamic recalibration.

Reuses (single source of truth):
  * eval_ood            as ``base`` -- backbone/cache, folds, scorers, _agg, _l2.
  * eval_ood_aggregated as ``agg``  -- _sample_query_groups, _aggregate_groups.

Results -> results/<experiment_name>/threshold_results.json.

Usage (from bamboo-fsl project root)::

    python scripts/eval_ood_threshold.py
    python scripts/eval_ood_threshold.py ood.budgets=[0.05,0.1] ood.n_known_sweep_holdouts=[]
    python scripts/eval_ood_threshold.py ood.fit_frac=0.6 ood.cal_frac=0.25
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
from omegaconf import DictConfig, OmegaConf

# Make sibling scripts importable, then reuse them as the single source of truth.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_ood as base  # noqa: E402
import eval_ood_aggregated as agg  # noqa: E402

from src.data.dataset import FewShotDataset  # noqa: E402
from src.data.transforms import get_eval_transform  # noqa: E402
from src.utils.logging import setup_logger  # noqa: E402
from src.utils.seeding import set_seed  # noqa: E402

METHODS = base.METHODS


# ---------------------------------------------------------------------------
# Three-way KNOWN split + thresholding
# ---------------------------------------------------------------------------

def _split_known_3way(
    species_to_indices: Dict[str, List[int]],
    known_species: List[str],
    fit_frac: float,
    cal_frac: float,
    seed: int,
) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Stratified per-species split of KNOWN images into (fit, cal, test).

    Extends eval_ood._split_known to three ways. Each species keeps >=1 image in
    every split (requires >=3 images; the fold guard enforces min_images_per_known).
    """
    rng = random.Random(seed)
    fit: List[Tuple[int, str]] = []
    cal: List[Tuple[int, str]] = []
    test: List[Tuple[int, str]] = []
    for sp in known_species:
        idxs = list(species_to_indices[sp])
        rng.shuffle(idxs)
        n = len(idxs)
        n_fit = max(1, round(n * fit_frac))
        n_cal = max(1, round(n * cal_frac))
        # Guarantee >=1 image left for test.
        while n_fit + n_cal > n - 1:
            if n_cal > 1:
                n_cal -= 1
            elif n_fit > 1:
                n_fit -= 1
            else:
                break  # n < 3: degenerate, but the fold guard should prevent this
        fit.extend((i, sp) for i in idxs[:n_fit])
        cal.extend((i, sp) for i in idxs[n_fit:n_fit + n_cal])
        test.extend((i, sp) for i in idxs[n_fit + n_cal:])
    return fit, cal, test


def _calibrate_tau(cal_id_scores: np.ndarray, budget: float) -> float:
    """tau such that exactly ``budget`` of KNOWN cal scores are rejected.

    Higher score == more OOD, so reject when score >= tau. The (1 - budget)
    quantile of ID scores leaves ``budget`` of ID above it (false-rejected).
    """
    return float(np.quantile(cal_id_scores, 1.0 - budget))


def _realized(test_id: np.ndarray, test_ood: np.ndarray, tau: float) -> Tuple[float, float]:
    """(realized false-reject rate on ID, OOD recall) at threshold tau."""
    frr = float(np.mean(test_id >= tau))
    recall = float(np.mean(test_ood >= tau))
    return frr, recall


# ---------------------------------------------------------------------------
# Per-fold scoring (fit on KNOWN fit split; score aggregated cal/test groups)
# ---------------------------------------------------------------------------

def _fold_scores(
    embeddings: torch.Tensor,
    emb_norm_all: torch.Tensor,
    species_to_indices: Dict[str, List[int]],
    all_species: List[str],
    held_out: List[str],
    *,
    fit_frac: float,
    cal_frac: float,
    split_seed: int,
    n_query: int,
    min_image_draws: int,
    knn_k: int,
    knn_metric: str,
    energy_T: float,
    maha_eps: float,
    probe_n_steps: int,
    probe_lr: float,
    probe_weight_decay: float,
    device: torch.device,
) -> dict:
    """Fit on the KNOWN fit split, then score AGGREGATED cal / test-ID / test-OOD
    query groups with every method. Returns score arrays + diagnostics for one fold.
    """
    known_species = [s for s in all_species if s not in held_out]
    known_to_label = {sp: i for i, sp in enumerate(known_species)}
    n_known = len(known_species)

    fit, cal, test = _split_known_3way(
        species_to_indices, known_species, fit_frac, cal_frac, split_seed
    )

    # FIT side (per-image gallery; held-out species absent by construction).
    fit_idx = [i for i, _ in fit]
    fit_norm = base._l2(embeddings[fit_idx])
    fit_labels = torch.tensor([known_to_label[sp] for _, sp in fit], dtype=torch.long)
    head, lp_loss, lp_train_acc = base._train_linear_head(
        fit_norm, fit_labels, n_known, device, probe_n_steps, probe_lr, probe_weight_decay
    )
    maha = base.MahalanobisScorer(eps=maha_eps)
    maha.fit(fit_norm, fit_labels, n_known)
    knn = base.KNNScorer(k=knn_k, metric=knn_metric)
    knn.fit(fit_norm)
    ncm = base.NCMScorer()
    ncm.fit(fit_norm, fit_labels, n_known)
    rmd = base.RelativeMahalanobisScorer(eps=maha_eps)
    rmd.fit(fit_norm, fit_labels, n_known)

    # Build AGGREGATED query groups for cal / test-ID / test-OOD.
    rng = random.Random(split_seed + 777)

    def _groups(pairs: List[Tuple[int, str]]) -> Tuple[torch.Tensor, np.ndarray, torch.Tensor]:
        sp_to_idx: Dict[str, List[int]] = defaultdict(list)
        for i, sp in pairs:
            sp_to_idx[sp].append(i)
        groups: List[List[int]] = []
        group_sp: List[str] = []
        for sp, idxs in sp_to_idx.items():
            for g in agg._sample_query_groups(idxs, n_query, min_image_draws, rng):
                groups.append(g)
                group_sp.append(sp)
        emb = agg._aggregate_groups(emb_norm_all, groups)
        labels = torch.tensor([known_to_label.get(sp, -1) for sp in group_sp], dtype=torch.long)
        return emb, np.array(group_sp), labels

    cal_agg, _cal_sp, _cal_lbl = _groups(cal)
    tid_agg, _tid_sp, tid_lbl = _groups(test)
    ood_pairs = [(i, sp) for sp in held_out for i in species_to_indices[sp]]
    ood_agg, ood_sp, _ood_lbl = _groups(ood_pairs)

    # Closed-set accuracy on aggregated test-ID groups (deployment-realistic sanity).
    tid_logits = base._logits(head, tid_agg, device)
    id_closed_set_acc = float((tid_logits.argmax(1) == tid_lbl).float().mean())
    cal_logits = base._logits(head, cal_agg, device)
    ood_logits = base._logits(head, ood_agg, device)

    scores: Dict[str, Dict[str, np.ndarray]] = {}
    scores["msp"] = {
        "cal": base.score_msp(cal_logits),
        "test_id": base.score_msp(tid_logits),
        "test_ood": base.score_msp(ood_logits),
    }
    scores["energy"] = {
        "cal": base.score_energy(cal_logits, energy_T),
        "test_id": base.score_energy(tid_logits, energy_T),
        "test_ood": base.score_energy(ood_logits, energy_T),
    }
    scores["entropy"] = {
        "cal": base.score_entropy(cal_logits),
        "test_id": base.score_entropy(tid_logits),
        "test_ood": base.score_entropy(ood_logits),
    }
    scores["mahalanobis"] = {
        "cal": maha.score(cal_agg),
        "test_id": maha.score(tid_agg),
        "test_ood": maha.score(ood_agg),
    }
    scores["knn"] = {
        "cal": knn.score(cal_agg),
        "test_id": knn.score(tid_agg),
        "test_ood": knn.score(ood_agg),
    }
    scores["ncm"] = {
        "cal": ncm.score(cal_agg),
        "test_id": ncm.score(tid_agg),
        "test_ood": ncm.score(ood_agg),
    }
    scores["rmd"] = {
        "cal": rmd.score(cal_agg),
        "test_id": rmd.score(tid_agg),
        "test_ood": rmd.score(ood_agg),
    }
    for m in METHODS:
        for k, v in scores[m].items():
            assert np.isfinite(v).all(), f"{m}/{k}: non-finite scores"

    return {
        "held_out": held_out,
        "known_species": known_species,
        "n_known": n_known,
        "n_fit": len(fit_idx),
        "n_cal_groups": int(cal_agg.shape[0]),
        "n_test_id_groups": int(tid_agg.shape[0]),
        "n_test_ood_groups": int(ood_agg.shape[0]),
        "id_closed_set_acc": id_closed_set_acc,
        "ood_group_species": ood_sp,
        "diagnostics": {
            "lp_final_train_loss": lp_loss,
            "lp_final_train_acc": lp_train_acc,
            "mahalanobis_used_pinv": maha.used_pinv,
            "mahalanobis_cond_number": maha.cond_number,
            "knn_bank_size": int(fit_norm.shape[0]),
        },
        "scores": scores,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs",
            config_name="config_eval_ood_threshold")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_ood_threshold",
        log_file=log_dir / "eval_ood_threshold.log",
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

    # ── Species-flag exclusion (identical to eval_ood / eval_ood_aggregated) ─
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

    emb_norm_all = base._l2(embeddings)

    ocfg = cfg.ood
    n_holdout = int(ocfg.n_holdout)
    n_folds = int(ocfg.n_folds)
    fold_seed = int(ocfg.get("seed", cfg.seed))
    fit_frac = float(ocfg.fit_frac)
    cal_frac = float(ocfg.cal_frac)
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
    budgets = [float(b) for b in ocfg.budgets]
    ref_budget = float(ocfg.ref_budget)
    sweep_holdouts = [int(h) for h in ocfg.get("n_known_sweep_holdouts", []) or []]

    if knn_metric not in ("cosine", "euclidean"):
        raise ValueError(f"knn_metric must be cosine|euclidean, got {knn_metric}")
    if not (0.0 < fit_frac < 1.0 and 0.0 < cal_frac < 1.0 and fit_frac + cal_frac < 1.0):
        raise ValueError(
            f"Need 0<fit_frac<1, 0<cal_frac<1, fit_frac+cal_frac<1 (got "
            f"fit={fit_frac}, cal={cal_frac})."
        )

    raw_holdout = ocfg.get("holdout_species", None)
    holdout_species = None
    if raw_holdout:
        if isinstance(raw_holdout, str):
            holdout_species = [s.strip() for s in raw_holdout.split(",") if s.strip()]
        else:
            holdout_species = [str(s) for s in raw_holdout]

    common = dict(
        fit_frac=fit_frac, cal_frac=cal_frac, n_query=n_query,
        min_image_draws=min_image_draws, knn_k=knn_k, knn_metric=knn_metric,
        energy_T=energy_T, maha_eps=maha_eps, probe_n_steps=probe_n_steps,
        probe_lr=probe_lr, probe_weight_decay=probe_wd, device=device,
    )

    # ═══════════════════════════════════════════════════════════════════════
    # Study 1 — calibration + static-vs-dynamic, at the configured n_holdout
    # ═══════════════════════════════════════════════════════════════════════
    folds = base._build_folds(
        all_species, n_holdout, n_folds, fold_seed, species_counts,
        min_images, redraw_attempts, holdout_species, logger,
    )
    logger.info(f"[Study 1] {len(folds)} fold(s) at n_holdout={n_holdout} "
                f"(n_known={len(all_species) - n_holdout}); budgets={budgets}")

    t0 = time.time()
    fold_payload: List[dict] = []
    for f, held_out in enumerate(folds):
        fr = _fold_scores(
            embeddings, emb_norm_all, species_to_indices, all_species, held_out,
            split_seed=fold_seed + 1000 * (f + 1), **common,
        )
        fold_payload.append(fr)
        logger.info(
            f"[Study 1][Fold {f}] held_out={held_out} | known={fr['n_known']} "
            f"| n_fit={fr['n_fit']} cal_grp={fr['n_cal_groups']} "
            f"test_id_grp={fr['n_test_id_groups']} ood_grp={fr['n_test_ood_groups']} "
            f"| id_closed_set_acc={fr['id_closed_set_acc']:.4f}"
        )

    # Calibration table: per method, per budget -> dynamic & static(LOFO).
    calibration: Dict[str, dict] = {}
    n_f = len(fold_payload)
    for m in METHODS:
        calibration[m] = {}
        for b in budgets:
            per_fold = []
            dyn_frr, dyn_rec, dyn_tau = [], [], []
            sta_frr, sta_rec, sta_tau = [], [], []
            for f, fr in enumerate(fold_payload):
                s = fr["scores"][m]
                # Dynamic: calibrate on this fold's own cal split.
                tau_d = _calibrate_tau(s["cal"], b)
                frr_d, rec_d = _realized(s["test_id"], s["test_ood"], tau_d)
                # Static (leave-one-fold-out): tau from the OTHER folds' pooled cal.
                if n_f > 1:
                    other = np.concatenate(
                        [fold_payload[g]["scores"][m]["cal"] for g in range(n_f) if g != f]
                    )
                    tau_s = _calibrate_tau(other, b)
                else:
                    tau_s = tau_d
                frr_s, rec_s = _realized(s["test_id"], s["test_ood"], tau_s)

                per_fold.append({
                    "fold": f,
                    "tau_dynamic": tau_d, "realized_frr_dynamic": frr_d, "ood_recall_dynamic": rec_d,
                    "tau_static": tau_s, "realized_frr_static": frr_s, "ood_recall_static": rec_s,
                })
                dyn_frr.append(frr_d); dyn_rec.append(rec_d); dyn_tau.append(tau_d)
                sta_frr.append(frr_s); sta_rec.append(rec_s); sta_tau.append(tau_s)

            calibration[m][f"{b:.3f}"] = {
                "budget": b,
                "dynamic": {
                    "realized_frr": base._agg(dyn_frr),
                    "ood_recall": base._agg(dyn_rec),
                    "tau": base._agg(dyn_tau),
                },
                "static_lofo": {
                    "realized_frr": base._agg(sta_frr),
                    "ood_recall": base._agg(sta_rec),
                    "tau": base._agg(sta_tau),
                },
                "per_fold": per_fold,
            }

    # Per-held-out-species OOD recall at ref_budget (dynamic) — which species
    # still slip past the gate at the chosen operating point.
    per_species_recall: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for m in METHODS:
        for fr in fold_payload:
            s = fr["scores"][m]
            tau = _calibrate_tau(s["cal"], ref_budget)
            sp_arr = fr["ood_group_species"]
            ood = s["test_ood"]
            for sp in np.unique(sp_arr):
                rec = float(np.mean(ood[sp_arr == sp] >= tau))
                per_species_recall[m][str(sp)].append(rec)
    per_species_recall_agg = {
        m: {sp: base._agg(v) for sp, v in by_sp.items()}
        for m, by_sp in per_species_recall.items()
    }

    # ═══════════════════════════════════════════════════════════════════════
    # Study 2 — threshold stability vs registered-species count
    # ═══════════════════════════════════════════════════════════════════════
    n_known_sweep: Dict[str, List[dict]] = {m: [] for m in METHODS}
    if sweep_holdouts:
        logger.info(f"[Study 2] tau-vs-n_known sweep at ref_budget={ref_budget}; "
                    f"n_holdout in {sweep_holdouts}")
        for h in sweep_holdouts:
            if h >= len(all_species) - 1:
                logger.warning(f"[Study 2] skip n_holdout={h} (<2 known species).")
                continue
            try:
                sweep_folds = base._build_folds(
                    all_species, h, n_folds, fold_seed, species_counts,
                    min_images, redraw_attempts, None, logger,
                )
            except (ValueError, RuntimeError) as e:
                logger.warning(f"[Study 2] skip n_holdout={h}: {e}")
                continue
            tau_by_m = {m: [] for m in METHODS}
            frr_by_m = {m: [] for m in METHODS}
            rec_by_m = {m: [] for m in METHODS}
            acc_list = []
            for f, held_out in enumerate(sweep_folds):
                fr = _fold_scores(
                    embeddings, emb_norm_all, species_to_indices, all_species, held_out,
                    split_seed=fold_seed + 1000 * (f + 1), **common,
                )
                acc_list.append(fr["id_closed_set_acc"])
                for m in METHODS:
                    s = fr["scores"][m]
                    tau = _calibrate_tau(s["cal"], ref_budget)
                    frr, rec = _realized(s["test_id"], s["test_ood"], tau)
                    tau_by_m[m].append(tau)
                    frr_by_m[m].append(frr)
                    rec_by_m[m].append(rec)
            n_known = len(all_species) - h
            for m in METHODS:
                n_known_sweep[m].append({
                    "n_holdout": h,
                    "n_known": n_known,
                    "n_folds": len(sweep_folds),
                    "tau": base._agg(tau_by_m[m]),
                    "realized_frr": base._agg(frr_by_m[m]),
                    "ood_recall": base._agg(rec_by_m[m]),
                })
            logger.info(
                f"[Study 2] n_holdout={h} n_known={n_known}: "
                + "  ".join(
                    f"{m}=tau {base._agg(tau_by_m[m])['mean']:.3f}/rec "
                    f"{base._agg(rec_by_m[m])['mean']:.3f}" for m in METHODS
                )
                + f"  (id_acc {base._agg(acc_list)['mean']:.3f})"
            )

    # ── Assemble results ──────────────────────────────────────────────────
    id_closed_set_acc = base._agg([fr["id_closed_set_acc"] for fr in fold_payload])
    results = {
        "experiment_name": cfg.experiment_name,
        "mode": "threshold_calibration",
        "backbone": cfg.model.backbone,
        "backbone_checkpoint": str(cfg.get("backbone_checkpoint", None)),
        "config": {
            "n_holdout": n_holdout,
            "n_folds": n_folds,
            "n_folds_run": len(folds),
            "holdout_species": holdout_species,
            "seed": fold_seed,
            "fit_frac": fit_frac,
            "cal_frac": cal_frac,
            "min_images_per_known": min_images,
            "n_query": n_query,
            "min_image_draws": min_image_draws,
            "budgets": budgets,
            "ref_budget": ref_budget,
            "n_known_sweep_holdouts": sweep_holdouts,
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
        "id_closed_set_acc": id_closed_set_acc,
        "calibration": calibration,
        "per_species_ood_recall_at_ref": per_species_recall_agg,
        "n_known_sweep": n_known_sweep,
        "folds": [
            {
                "fold": f,
                "holdout_species": fr["held_out"],
                "known_species": fr["known_species"],
                "n_known": fr["n_known"],
                "n_fit": fr["n_fit"],
                "n_cal_groups": fr["n_cal_groups"],
                "n_test_id_groups": fr["n_test_id_groups"],
                "n_test_ood_groups": fr["n_test_ood_groups"],
                "id_closed_set_acc": fr["id_closed_set_acc"],
                "diagnostics": fr["diagnostics"],
            }
            for f, fr in enumerate(fold_payload)
        ],
    }

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "threshold_results.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    logger.info(f"Wrote results: {out_path}  ({time.time() - t0:.1f}s)")

    # ── Console summary ────────────────────────────────────────────────────
    logger.info("=" * 78)
    logger.info(f"Threshold calibration — {len(folds)} folds, n_known={len(all_species) - n_holdout}, "
                f"id_closed_set_acc={id_closed_set_acc['mean']:.4f}")
    logger.info("DYNAMIC (recalibrate per fold) — realized FRR should track the budget:")
    logger.info(f"{'method':<13}{'budget':>8}{'realized_FRR':>16}{'OOD_recall':>16}")
    for m in METHODS:
        for b in budgets:
            d = calibration[m][f"{b:.3f}"]["dynamic"]
            logger.info(
                f"{m:<13}{b:>8.2f}"
                f"{d['realized_frr']['mean']:>10.3f}+/-{d['realized_frr']['std']:.3f}"
                f"{d['ood_recall']['mean']:>10.3f}+/-{d['ood_recall']['std']:.3f}"
            )
    logger.info("-" * 78)
    logger.info(f"STATIC (one tau across folds, LOFO) at ref_budget={ref_budget} — "
                "FRR spread = transfer error:")
    for m in METHODS:
        d = calibration[m][f"{ref_budget:.3f}"]["dynamic"]
        s = calibration[m][f"{ref_budget:.3f}"]["static_lofo"]
        logger.info(
            f"{m:<13} dynamic FRR {d['realized_frr']['mean']:.3f}+/-{d['realized_frr']['std']:.3f} "
            f"rec {d['ood_recall']['mean']:.3f} | "
            f"static FRR {s['realized_frr']['mean']:.3f}+/-{s['realized_frr']['std']:.3f} "
            f"rec {s['ood_recall']['mean']:.3f}"
        )
    if sweep_holdouts:
        logger.info("-" * 78)
        logger.info(f"STABILITY vs n_known (tau at ref_budget={ref_budget}); "
                    "flat tau => static OK, sloped => needs dynamic recal:")
        for m in METHODS:
            pts = n_known_sweep[m]
            if pts:
                desc = "  ".join(f"nk{p['n_known']}={p['tau']['mean']:.3f}" for p in pts)
                logger.info(f"{m:<13} {desc}")
    logger.info("=" * 78)


if __name__ == "__main__":
    main()
