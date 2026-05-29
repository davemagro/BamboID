#!/usr/bin/env bash
#
# run_all_experiments.sh
# Runs all 36 FSL evaluation experiments from AGGREGATED_QUERY_EXPERIMENTS.md.
#
# Usage (from the bamboo-fsl project root):
#   bash scripts/run_all_experiments.sh
#
# Env overrides:
#   DATASET_ROOT=data/bamboo   dataset path (default)
#   MAX_JOBS_SS=2              SimpleShot concurrent jobs (default 2)
#   MAX_JOBS_LP=1              LinearProbe concurrent jobs (default 1)
#                              LP trains a linear head per episode — raising to 2
#                              can help on GPUs with >8 GB VRAM, but may slow each.
#   LOG_DIR=logs/run_all       per-experiment stdout/stderr directory (default)
#   SKIP_EXISTING=true         skip experiments whose result JSON already exists (default)
#
# Ordering rationale:
#   SimpleShot (18 runs) first — fast (feature extract + k-NN, no training).
#   LinearProbe (18 runs) after — slower (100-step gradient training per episode).
#   Running SS concurrently frees wall-clock time; LP default-sequential avoids
#   GPU contention during the linear head training phase.

set -uo pipefail

ROOT="${DATASET_ROOT:-data/bamboo}"
MAX_SS="${MAX_JOBS_SS:-2}"
MAX_LP="${MAX_JOBS_LP:-1}"
LOG_DIR="${LOG_DIR:-logs/run_all}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FAIL_DIR="$LOG_DIR/.failures"

mkdir -p "$LOG_DIR" "$FAIL_DIR"

ts()    { date '+%H:%M:%S'; }
reltime() { local s=$1; printf '%dm%02ds' $((s/60)) $((s%60)); }

# ── Result existence check ────────────────────────────────────────────────────
_exists() { [[ -f "results/$1/eval_results.json" ]]; }

# ── Core runner ───────────────────────────────────────────────────────────────
# Usage: run <experiment_name> [hydra_override ...]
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
        model=dino_vits \
        backbone_checkpoint=null \
        "dataset.root=$ROOT" \
        evaluation.eval_split=all \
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

# ── Parallel job pool ─────────────────────────────────────────────────────────
_PIDS=()

_launch() {
    local max_jobs="$1"; shift
    # Drain oldest slot when at capacity (streaming pipeline, not strict batching)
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

# Convenience aliases
ss() { _launch "$MAX_SS" "$@"; }
lp() { _launch "$MAX_LP" "$@"; }

# ── Header ────────────────────────────────────────────────────────────────────
T0=$SECONDS
printf '\n[%s] === Bamboo FSL — 36 Eval Experiments ===\n' "$(ts)"
printf '    SS_parallel=%s  LP_parallel=%s  skip_existing=%s\n' \
    "$MAX_SS" "$MAX_LP" "$SKIP_EXISTING"
printf '    Dataset: %s   Logs: %s\n\n' "$ROOT" "$LOG_DIR"

# ==============================================================================
# PHASE 1: SimpleShot (18 runs)
# ==============================================================================
printf '[%s] Phase 1/2: SimpleShot (18 runs, %s parallel)\n\n' "$(ts)" "$MAX_SS"

# --- Aggregated, 10-shot ---
ss eval_dino_ots_simpleshot_10s1q_agg \
    evaluation=simpleshot evaluation.k_shot=10 evaluation.n_query=1 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_10s3q_agg \
    evaluation=simpleshot evaluation.k_shot=10 evaluation.n_query=3 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_10s5q_agg \
    evaluation=simpleshot evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true

# --- Aggregated, 20-shot ---
ss eval_dino_ots_simpleshot_20s1q_agg \
    evaluation=simpleshot evaluation.k_shot=20 evaluation.n_query=1 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_20s3q_agg \
    evaluation=simpleshot evaluation.k_shot=20 evaluation.n_query=3 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_20s5q_agg \
    evaluation=simpleshot evaluation.k_shot=20 evaluation.n_query=5 evaluation.aggregate_query=true

# --- Non-aggregated ---
ss eval_dino_ots_simpleshot_10s3q \
    evaluation=simpleshot evaluation.k_shot=10 evaluation.n_query=3
ss eval_dino_ots_simpleshot_10s5q \
    evaluation=simpleshot evaluation.k_shot=10 evaluation.n_query=5
ss eval_dino_ots_simpleshot_20s3q \
    evaluation=simpleshot evaluation.k_shot=20 evaluation.n_query=3
ss eval_dino_ots_simpleshot_20s5q \
    evaluation=simpleshot evaluation.k_shot=20 evaluation.n_query=5

# --- N-way aggregated ---
ss eval_dino_ots_simpleshot_3way_10s5q_agg \
    evaluation=simpleshot evaluation.n_way=3  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_5way_10s5q_agg \
    evaluation=simpleshot evaluation.n_way=5  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_10way_10s5q_agg \
    evaluation=simpleshot evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
ss eval_dino_ots_simpleshot_13way_10s5q_agg \
    evaluation=simpleshot evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true

# --- N-way non-aggregated ---
ss eval_dino_ots_simpleshot_3way_10s5q \
    evaluation=simpleshot evaluation.n_way=3  evaluation.k_shot=10 evaluation.n_query=5
ss eval_dino_ots_simpleshot_5way_10s5q \
    evaluation=simpleshot evaluation.n_way=5  evaluation.k_shot=10 evaluation.n_query=5
ss eval_dino_ots_simpleshot_10way_10s5q \
    evaluation=simpleshot evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5
ss eval_dino_ots_simpleshot_13way_10s5q \
    evaluation=simpleshot evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5

_drain

# ==============================================================================
# PHASE 2: LinearProbe (18 runs)
# ==============================================================================
printf '[%s] Phase 2/2: LinearProbe (18 runs, %s parallel)\n\n' "$(ts)" "$MAX_LP"

# --- Aggregated, 10-shot ---
lp eval_dino_ots_lp_10s1q_agg \
    evaluation=linear_probe evaluation.k_shot=10 evaluation.n_query=1 evaluation.aggregate_query=true
lp eval_dino_ots_lp_10s3q_agg \
    evaluation=linear_probe evaluation.k_shot=10 evaluation.n_query=3 evaluation.aggregate_query=true
lp eval_dino_ots_lp_10s5q_agg \
    evaluation=linear_probe evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true

# --- Aggregated, 20-shot ---
lp eval_dino_ots_lp_20s1q_agg \
    evaluation=linear_probe evaluation.k_shot=20 evaluation.n_query=1 evaluation.aggregate_query=true
lp eval_dino_ots_lp_20s3q_agg \
    evaluation=linear_probe evaluation.k_shot=20 evaluation.n_query=3 evaluation.aggregate_query=true
lp eval_dino_ots_lp_20s5q_agg \
    evaluation=linear_probe evaluation.k_shot=20 evaluation.n_query=5 evaluation.aggregate_query=true

# --- Non-aggregated ---
lp eval_dino_ots_lp_10s3q \
    evaluation=linear_probe evaluation.k_shot=10 evaluation.n_query=3
lp eval_dino_ots_lp_10s5q \
    evaluation=linear_probe evaluation.k_shot=10 evaluation.n_query=5
lp eval_dino_ots_lp_20s3q \
    evaluation=linear_probe evaluation.k_shot=20 evaluation.n_query=3
lp eval_dino_ots_lp_20s5q \
    evaluation=linear_probe evaluation.k_shot=20 evaluation.n_query=5

# --- N-way aggregated ---
lp eval_dino_ots_lp_3way_10s5q_agg \
    evaluation=linear_probe evaluation.n_way=3  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
lp eval_dino_ots_lp_5way_10s5q_agg \
    evaluation=linear_probe evaluation.n_way=5  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
lp eval_dino_ots_lp_10way_10s5q_agg \
    evaluation=linear_probe evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true
lp eval_dino_ots_lp_13way_10s5q_agg \
    evaluation=linear_probe evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true

# --- N-way non-aggregated ---
lp eval_dino_ots_lp_3way_10s5q \
    evaluation=linear_probe evaluation.n_way=3  evaluation.k_shot=10 evaluation.n_query=5
lp eval_dino_ots_lp_5way_10s5q \
    evaluation=linear_probe evaluation.n_way=5  evaluation.k_shot=10 evaluation.n_query=5
lp eval_dino_ots_lp_10way_10s5q \
    evaluation=linear_probe evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5
lp eval_dino_ots_lp_13way_10s5q \
    evaluation=linear_probe evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5

_drain

# ==============================================================================
# Summary
# ==============================================================================
FAIL_COUNT=$(find "$FAIL_DIR" -maxdepth 1 -type f 2>/dev/null | wc -l)
printf '[%s] === All done — %s elapsed, %d/36 failed ===\n' \
    "$(ts)" "$(reltime $((SECONDS-T0)))" "$FAIL_COUNT"

if (( FAIL_COUNT > 0 )); then
    printf '\nFailed experiments:\n'
    find "$FAIL_DIR" -maxdepth 1 -type f -exec basename {} \; | sort | sed 's/^/  /'
    exit 1
fi
