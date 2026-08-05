#!/usr/bin/env bash
#
# run_exp2_dinov3.sh
# Experiment 2: Few-Shot Baseline Performance Evaluation with DINOv3 ViT-S+/16 LP.
# Three sweeps at 13-way, 600 episodes, seed=42:
#   1. k-shot sweep: k ∈ {1, 3, 5, 20}        (k=10 reuses canonical result)
#   2. n-way sweep:  n ∈ {3, 5, 10}            (13-way reuses canonical result)
#   3. query sweep:  q ∈ {1, 3, 10} × {agg=T/F} + q=5 agg=F  (q=5 agg=T reuses canonical)
#
# Total new runs: 14   (canonical eval_backbone_dinov3_vits_lp_13w10s5q_agg not re-run)
#
# Usage (from bamboo-fsl project root):
#   bash scripts/run_exp2_dinov3.sh
#
# Env overrides:
#   DATASET_ROOT=data/bamboo         dataset path
#   CACHE_PATH=                      precomputed tensor cache (.pt file); leave empty to disable
#   SKIP_EXISTING=true               skip runs whose result JSON already exists (default: true)
#   LOG_DIR=logs/exp2_dinov3

set -uo pipefail

ROOT="${DATASET_ROOT:-data/bamboo}"
CACHE="${CACHE_PATH:-}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
LOG_DIR="${LOG_DIR:-logs/exp2_dinov3}"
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

    # Build cache arg conditionally
    local cache_arg=()
    if [[ -n "$CACHE" ]]; then
        cache_arg=("dataset.precomputed_cache=$CACHE")
    fi

    if python3 scripts/eval_fsl.py \
        backbone_checkpoint=null \
        "dataset.root=$ROOT" \
        evaluation.eval_split=all \
        seed=42 \
        "${cache_arg[@]}" \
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
printf '\n[%s] === Experiment 2: Few-Shot Baseline Sweeps (DINOv3 ViT-S+/16 LP) ===\n' "$(ts)"
printf '    Backbone: DINOv3 ViT-S+/16 LP   Classifier: linear_probe   seed=42\n'
printf '    Sweeps: k-shot (4 new) | n-way (3 new) | query×agg (7 new) = 14 total\n'
printf '    Canonical k=10 q=5 agg result (already exists) will be reused by plot script\n'
printf '    skip_existing=%s   Dataset: %s   Cache: %s\n' \
    "$SKIP_EXISTING" "$ROOT" "${CACHE:-<none>}"
printf '    Logs: %s\n\n' "$LOG_DIR"

# ==============================================================================
# SWEEP 1: k-shot   (13-way, q=5, agg=true)
# ==============================================================================
printf '[%s] Sweep 1/3: k-shot (k ∈ {1,3,5,20}, 13-way q=5 agg)\n\n' "$(ts)"

run eval_p1_dinov3_vits_lp_13w1s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=1 evaluation.n_way=13 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w3s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=3 evaluation.n_way=13 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w5s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=5 evaluation.n_way=13 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w20s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=20 evaluation.n_way=13 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

printf '[%s] --- Sweep 1 complete ---\n\n' "$(ts)"

# ==============================================================================
# SWEEP 2: n-way   (k=10, q=5, agg=true)
# ==============================================================================
printf '[%s] Sweep 2/3: n-way (n ∈ {3,5,10}, k=10 q=5 agg)\n\n' "$(ts)"

run eval_p1_dinov3_vits_lp_3w10s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=3 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_5w10s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=5 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_10w10s5q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=10 evaluation.n_query=5 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

printf '[%s] --- Sweep 2 complete ---\n\n' "$(ts)"

# ==============================================================================
# SWEEP 3: query count × aggregation   (13-way, k=10)
# ==============================================================================
printf '[%s] Sweep 3/3: query×agg (q ∈ {1,3,10}×{T/F} + q=5 agg=F)\n\n' "$(ts)"

# with aggregation
run eval_p1_dinov3_vits_lp_13w10s1q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=1 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w10s3q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=3 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w10s10q_agg \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=10 \
    evaluation.aggregate_query=true evaluation.n_episodes=200

# without aggregation
run eval_p1_dinov3_vits_lp_13w10s1q \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=1 \
    evaluation.aggregate_query=false evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w10s3q \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=3 \
    evaluation.aggregate_query=false evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w10s5q \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=5 \
    evaluation.aggregate_query=false evaluation.n_episodes=200

run eval_p1_dinov3_vits_lp_13w10s10q \
    model=dinov3_vits16 evaluation=linear_probe \
    evaluation.k_shot=10 evaluation.n_way=13 evaluation.n_query=10 \
    evaluation.aggregate_query=false evaluation.n_episodes=200

printf '[%s] --- Sweep 3 complete ---\n\n' "$(ts)"

# ==============================================================================
# Summary
# ==============================================================================
FAIL_COUNT=$(find "$FAIL_DIR" -maxdepth 1 -type f 2>/dev/null | wc -l)
printf '[%s] === All done — %s elapsed, %d/14 failed ===\n' \
    "$(ts)" "$(reltime $((SECONDS-T0)))" "$FAIL_COUNT"

if (( FAIL_COUNT > 0 )); then
    printf '\nFailed experiments:\n'
    find "$FAIL_DIR" -maxdepth 1 -type f -exec basename {} \; | sort | sed 's/^/  /'
    exit 1
fi
