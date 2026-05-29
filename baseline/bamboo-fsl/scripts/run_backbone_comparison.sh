#!/usr/bin/env bash
#
# run_backbone_comparison.sh
# Backbone × classifier selection: 5 backbones × 3 classifier variants = 15 runs.
# All runs use the canonical setting: 13-way 10-shot 5-query aggregated, eval_split=all.
#
# Classifier variants compared:
#   SimpleShot with centering    (the SimpleShot paper default)
#   SimpleShot without centering (ablation — sometimes wins on small datasets)
#   LinearProbe (RFS, Tian et al.)
#
# Centering is folded into this step so the classifier choice can't lock in
# before the centering knob has been checked — picking LinearProbe when
# SimpleShot-no-centering would have won is the failure mode this prevents.
#
# Backbones compared:
#   resnet50        CNN, supervised ImageNet, feat_dim=2048
#   efficientnet_b0 CNN, supervised ImageNet, feat_dim=1280
#   mobilenet_v3    CNN, supervised ImageNet, feat_dim=960  (edge-optimized)
#   dino_vits       ViT-S/16, self-supervised DINO v1,  feat_dim=384
#   dinov2_vits     ViT-S/14, self-supervised DINOv2,   feat_dim=384
#
# Usage (from the bamboo-fsl project root):
#   bash scripts/run_backbone_comparison.sh
#
# Env overrides:
#   DATASET_ROOT=data/bamboo   dataset path (default)
#   MAX_JOBS_SS=2              SimpleShot concurrent jobs (default 2)
#   MAX_JOBS_LP=1              LinearProbe concurrent jobs (default 1)
#   LOG_DIR=logs/backbone_cmp  per-experiment stdout/stderr directory (default)
#   SKIP_EXISTING=true         skip experiments whose result JSON already exists (default)

set -uo pipefail

ROOT="${DATASET_ROOT:-data/bamboo}"
MAX_SS="${MAX_JOBS_SS:-2}"
MAX_LP="${MAX_JOBS_LP:-2}"
LOG_DIR="${LOG_DIR:-logs/backbone_cmp}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FAIL_DIR="$LOG_DIR/.failures"

mkdir -p "$LOG_DIR" "$FAIL_DIR"

ts()      { date '+%H:%M:%S'; }
reltime() { local s=$1; printf '%dm%02ds' $((s/60)) $((s%60)); }

_exists() { [[ -f "results/$1/eval_results.json" ]]; }

run() {
    local name="$1"; shift
    local t0=$SECONDS

    if [[ "$SKIP_EXISTING" == "true" ]] && _exists "$name"; then
        printf '[%s] SKIP   %s (result exists)\n' "$(ts)" "$name"
        return 0
    fi

    rm -f "$FAIL_DIR/$name"
    printf '[%s] START  %s\n' "$(ts)" "$name"

    if python scripts/eval_fsl.py \
        backbone_checkpoint=null \
        "dataset.root=$ROOT" \
        evaluation.eval_split=all \
        evaluation.n_way=13 \
        evaluation.k_shot=10 \
        evaluation.n_query=5 \
        evaluation.aggregate_query=true \
        "experiment_name=$name" \
        "$@" \
        >"$LOG_DIR/$name.out" 2>&1
    then
        printf '[%s] DONE   %s (%s)\n' "$(ts)" "$name" "$(reltime $((SECONDS-t0)))"
    else
        touch "$FAIL_DIR/$name"
        printf '[%s] FAILED %s — see %s/%s.out\n' "$(ts)" "$name" "$LOG_DIR" "$name"
    fi
}

_PIDS=()

_launch() {
    local max_jobs="$1"; shift
    if (( ${#_PIDS[@]} >= max_jobs )); then
        wait "${_PIDS[0]}" || true
        _PIDS=("${_PIDS[@]:1}")
    fi
    ( run "$@" ) &
    _PIDS+=($!)
}

_drain() {
    if (( ${#_PIDS[@]} > 0 )); then
        wait "${_PIDS[@]}" || true
        _PIDS=()
    fi
    printf '[%s] --- batch complete ---\n\n' "$(ts)"
}

ss() { _launch "$MAX_SS" "$@"; }
lp() { _launch "$MAX_LP" "$@"; }

# ── Header ────────────────────────────────────────────────────────────────────
T0=$SECONDS
printf '\n[%s] === Backbone Comparison — 15 Runs (5 backbones × {SS+ctr, SS-noctr, LP}) ===\n' "$(ts)"
printf '    Setting: 13-way 10-shot 5-query aggregated, eval_split=all\n'
printf '    SS_parallel=%s  LP_parallel=%s  skip_existing=%s\n' \
    "$MAX_SS" "$MAX_LP" "$SKIP_EXISTING"
printf '    Dataset: %s   Logs: %s\n\n' "$ROOT" "$LOG_DIR"

# ==============================================================================
# PHASE 1: SimpleShot WITH centering (5 runs, fast — run 2 at a time)
# Existing name pattern `_ss_` kept = centering ON (the paper default).
# ==============================================================================
printf '[%s] Phase 1/3: SimpleShot + centering (5 runs, %s parallel)\n\n' "$(ts)" "$MAX_SS"

ss eval_backbone_resnet50_ss_13w10s5q_agg \
    model=resnet50 evaluation=simpleshot evaluation.use_centering=true

ss eval_backbone_efficientnet_b0_ss_13w10s5q_agg \
    model=efficientnet_b0 evaluation=simpleshot evaluation.use_centering=true

ss eval_backbone_mobilenet_v3_ss_13w10s5q_agg \
    model=mobilenet_v3 evaluation=simpleshot evaluation.use_centering=true

ss eval_backbone_dino_vits_ss_13w10s5q_agg \
    model=dino_vits evaluation=simpleshot evaluation.use_centering=true

ss eval_backbone_dinov2_vits_ss_13w10s5q_agg \
    model=dinov2_vits evaluation=simpleshot evaluation.use_centering=true

_drain

# ==============================================================================
# PHASE 2: SimpleShot WITHOUT centering (5 runs)
# Folded into Step A so we don't pick a classifier before checking this knob.
# ==============================================================================
printf '[%s] Phase 2/3: SimpleShot — no centering (5 runs, %s parallel)\n\n' "$(ts)" "$MAX_SS"

ss eval_backbone_resnet50_ss_noctr_13w10s5q_agg \
    model=resnet50 evaluation=simpleshot evaluation.use_centering=false

ss eval_backbone_efficientnet_b0_ss_noctr_13w10s5q_agg \
    model=efficientnet_b0 evaluation=simpleshot evaluation.use_centering=false

ss eval_backbone_mobilenet_v3_ss_noctr_13w10s5q_agg \
    model=mobilenet_v3 evaluation=simpleshot evaluation.use_centering=false

ss eval_backbone_dino_vits_ss_noctr_13w10s5q_agg \
    model=dino_vits evaluation=simpleshot evaluation.use_centering=false

ss eval_backbone_dinov2_vits_ss_noctr_13w10s5q_agg \
    model=dinov2_vits evaluation=simpleshot evaluation.use_centering=false

_drain

# ==============================================================================
# PHASE 3: LinearProbe (5 runs, GPU training — sequential default)
# ==============================================================================
printf '[%s] Phase 3/3: LinearProbe (5 runs, %s parallel)\n\n' "$(ts)" "$MAX_LP"

lp eval_backbone_resnet50_lp_13w10s5q_agg \
    model=resnet50 evaluation=linear_probe

lp eval_backbone_efficientnet_b0_lp_13w10s5q_agg \
    model=efficientnet_b0 evaluation=linear_probe

lp eval_backbone_mobilenet_v3_lp_13w10s5q_agg \
    model=mobilenet_v3 evaluation=linear_probe

lp eval_backbone_dino_vits_lp_13w10s5q_agg \
    model=dino_vits evaluation=linear_probe

lp eval_backbone_dinov2_vits_lp_13w10s5q_agg \
    model=dinov2_vits evaluation=linear_probe

_drain

# ==============================================================================
# Summary
# ==============================================================================
FAIL_COUNT=$(find "$FAIL_DIR" -maxdepth 1 -type f 2>/dev/null | wc -l)
printf '[%s] === All done — %s elapsed, %d/15 failed ===\n' \
    "$(ts)" "$(reltime $((SECONDS-T0)))" "$FAIL_COUNT"

if (( FAIL_COUNT > 0 )); then
    printf '\nFailed experiments:\n'
    find "$FAIL_DIR" -maxdepth 1 -type f -exec basename {} \; | sort | sed 's/^/  /'
    exit 1
fi
