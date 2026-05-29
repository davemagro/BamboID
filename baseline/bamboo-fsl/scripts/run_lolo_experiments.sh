#!/usr/bin/env bash
#
# run_lolo_experiments.sh
# Location Leave-One-Out (LOLO) robustness evaluation.
# 6 runs: 2 classifiers × 3 k-shot values, all with DINOv2 OTS.
#
# Each run:
#   - Holds out one location at a time (37 folds)
#   - Gallery: k images per species from non-held-out locations
#   - Query:   all images from held-out location
#   - Reports per-location and per-species accuracy breakdown
#
# Usage (from bamboo-fsl project root):
#   bash scripts/run_lolo_experiments.sh
#
# Env overrides:
#   DATASET_ROOT=data/bamboo   dataset path (default)
#   LOG_DIR=logs/lolo          per-experiment stdout/stderr directory (default)
#   SKIP_EXISTING=true         skip runs whose result JSON already exists (default)

set -uo pipefail

ROOT="${DATASET_ROOT:-data/bamboo}"
LOG_DIR="${LOG_DIR:-logs/lolo}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FAIL_DIR="$LOG_DIR/.failures"

mkdir -p "$LOG_DIR" "$FAIL_DIR"

ts()      { date '+%H:%M:%S'; }
reltime() { local s=$1; printf '%dm%02ds' $((s/60)) $((s%60)); }

_exists() { [[ -f "results/$1/lolo_results.json" ]]; }

run() {
    local name="$1"; shift
    local t0=$SECONDS

    if [[ "$SKIP_EXISTING" == "true" ]] && _exists "$name"; then
        printf '[%s] SKIP   %s (result exists)\n' "$(ts)" "$name"
        return 0
    fi

    rm -f "$FAIL_DIR/$name"
    printf '[%s] START  %s\n' "$(ts)" "$name"

    if python scripts/eval_lolo.py \
        backbone_checkpoint=null \
        "dataset.root=$ROOT" \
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

# ── Header ────────────────────────────────────────────────────────────────────
T0=$SECONDS
printf '\n[%s] === LOLO Experiments — 6 Runs (2 classifiers × 3 k-shot) ===\n' "$(ts)"
printf '    Backbone: DINOv2 ViT-S OTS   Folds: 37 locations\n'
printf '    k-shot values: 3, 5, 10   skip_existing=%s\n' "$SKIP_EXISTING"
printf '    Dataset: %s   Logs: %s\n\n' "$ROOT" "$LOG_DIR"

# ==============================================================================
# SimpleShot (fast — no per-fold GPU training, sequential is fine)
# ==============================================================================
printf '[%s] SimpleShot runs (3 × k-shot)\n\n' "$(ts)"

run eval_lolo_dinov2_ss_3shot \
    model=dinov2_vits evaluation=simpleshot lolo.k_shot=3

run eval_lolo_dinov2_ss_5shot \
    model=dinov2_vits evaluation=simpleshot lolo.k_shot=5

run eval_lolo_dinov2_ss_10shot \
    model=dinov2_vits evaluation=simpleshot lolo.k_shot=10

# ==============================================================================
# LinearProbe (each fold trains a linear head — ~37 × 100 steps per run)
# ==============================================================================
printf '[%s] LinearProbe runs (3 × k-shot)\n\n' "$(ts)"

run eval_lolo_dinov2_lp_3shot \
    model=dinov2_vits evaluation=linear_probe lolo.k_shot=3

run eval_lolo_dinov2_lp_5shot \
    model=dinov2_vits evaluation=linear_probe lolo.k_shot=5

run eval_lolo_dinov2_lp_10shot \
    model=dinov2_vits evaluation=linear_probe lolo.k_shot=10

# ==============================================================================
# Summary
# ==============================================================================
FAIL_COUNT=$(find "$FAIL_DIR" -maxdepth 1 -type f 2>/dev/null | wc -l)
printf '[%s] === All done — %s elapsed, %d/6 failed ===\n' \
    "$(ts)" "$(reltime $((SECONDS-T0)))" "$FAIL_COUNT"

if (( FAIL_COUNT > 0 )); then
    printf '\nFailed experiments:\n'
    find "$FAIL_DIR" -maxdepth 1 -type f -exec basename {} \; | sort | sed 's/^/  /'
    exit 1
fi
