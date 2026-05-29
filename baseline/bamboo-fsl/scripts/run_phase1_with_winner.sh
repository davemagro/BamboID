#!/usr/bin/env bash
#
# run_phase1_with_winner.sh
# Phase 1 characterization sweeps for the WINNING (backbone, classifier) pair
# from Step A. Three sweeps in one script:
#
#   B. k-shot curve:        k ∈ {1, 3, 5, 10, 20}  at 13-way, n_query=5, agg
#   C. n-way curve:         n ∈ {3, 5, 10, 13}     at k=10, n_query=5, agg
#   D. query-count × agg:   n_query ∈ {1, 3, 5, 10}, agg ∈ {true, false}
#                                                  at 13-way, k=10
#
# All runs use eval_split=all, off-the-shelf backbone, 600 episodes.
#
# Usage (from bamboo-fsl project root):
#   BACKBONE=dinov2_vits CLASSIFIER=linear_probe bash scripts/run_phase1_with_winner.sh
#
# If SimpleShot-no-centering won Step A, also pass:
#   EXTRA_OVERRIDES="evaluation.use_centering=false"
#
# Required env:
#   BACKBONE          model config name (e.g. dinov2_vits, dino_vits, mobilenet_v3)
#   CLASSIFIER        simpleshot | linear_probe
#
# Optional env:
#   DATASET_ROOT=data/bamboo
#   MAX_JOBS_SS=2            (parallelism for SimpleShot; LP stays sequential)
#   STEPS="B C D"            which sweeps to run (default: all three)
#   EXTRA_OVERRIDES=""       extra space-separated Hydra overrides applied to every run
#   LOG_DIR=logs/phase1_winner
#   SKIP_EXISTING=true

set -uo pipefail

: "${BACKBONE:?Set BACKBONE (e.g. dinov2_vits)}"
: "${CLASSIFIER:?Set CLASSIFIER (simpleshot | linear_probe)}"

case "$CLASSIFIER" in
    simpleshot)   TAG="ss"; MAX_JOBS_DEFAULT=2 ;;
    linear_probe) TAG="lp"; MAX_JOBS_DEFAULT=1 ;;
    *) echo "CLASSIFIER must be 'simpleshot' or 'linear_probe' (got $CLASSIFIER)"; exit 2 ;;
esac

ROOT="${DATASET_ROOT:-data/bamboo}"
MAX_JOBS="${MAX_JOBS_SS:-$MAX_JOBS_DEFAULT}"
STEPS="${STEPS:-B C D}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
LOG_DIR="${LOG_DIR:-logs/phase1_winner}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FAIL_DIR="$LOG_DIR/.failures"
# Result-name suffix encodes centering choice when relevant so SS-noctr runs
# don't collide with their centered counterparts.
NCTR_SUFFIX=""
if [[ "$CLASSIFIER" == "simpleshot" && "$EXTRA_OVERRIDES" == *use_centering=false* ]]; then
    NCTR_SUFFIX="_noctr"
fi
PREFIX="eval_p1_${BACKBONE}_${TAG}${NCTR_SUFFIX}"

mkdir -p "$LOG_DIR" "$FAIL_DIR"

ts()      { date '+%H:%M:%S'; }
reltime() { local s=$1; printf '%dm%02ds' $((s/60)) $((s%60)); }
_exists() { [[ -f "results/$1/eval_results.json" ]]; }

run() {
    local name="$1"; shift
    local t0=$SECONDS
    if [[ "$SKIP_EXISTING" == "true" ]] && _exists "$name"; then
        printf '[%s] SKIP   %s\n' "$(ts)" "$name"; return 0
    fi
    rm -f "$FAIL_DIR/$name"
    printf '[%s] START  %s\n' "$(ts)" "$name"
    if python scripts/eval_fsl.py \
        "model=$BACKBONE" \
        backbone_checkpoint=null \
        "dataset.root=$ROOT" \
        "evaluation=$CLASSIFIER" \
        evaluation.eval_split=all \
        "experiment_name=$name" \
        "$@" \
        $EXTRA_OVERRIDES \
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
    if (( ${#_PIDS[@]} >= MAX_JOBS )); then
        wait "${_PIDS[0]}" || true; _PIDS=("${_PIDS[@]:1}")
    fi
    ( run "$@" ) & _PIDS+=($!)
}
_drain() {
    if (( ${#_PIDS[@]} > 0 )); then wait "${_PIDS[@]}" || true; _PIDS=(); fi
    printf '[%s] --- batch complete ---\n\n' "$(ts)"
}

T0=$SECONDS
printf '\n[%s] === Phase 1 Winner Sweeps ===\n' "$(ts)"
printf '    Backbone: %s   Classifier: %s\n' "$BACKBONE" "$CLASSIFIER"
printf '    Steps: %s   Parallel=%s   Logs: %s\n\n' \
    "$STEPS" "$MAX_JOBS" "$LOG_DIR"

# ──────────────────────────────────────────────────────────────────────────────
# B. k-shot curve  (k ∈ {1,3,5,10,20}) at 13-way, n_query=5, aggregated
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$STEPS" == *B* ]]; then
    printf '[%s] Sweep B — k-shot curve (5 runs)\n' "$(ts)"
    for k in 1 3 5 10 20; do
        _launch "${PREFIX}_13w${k}s5q_agg" \
            evaluation.n_way=13 evaluation.k_shot="$k" \
            evaluation.n_query=5 evaluation.aggregate_query=true
    done
    _drain
fi

# ──────────────────────────────────────────────────────────────────────────────
# C. n-way curve  (n ∈ {3,5,10,13}) at k=10, n_query=5, aggregated
# Note: dataset has 13 species — no n>13 here. Stress test above 13 needs
# borrowed distractor classes (separate experiment, not in Phase 1).
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$STEPS" == *C* ]]; then
    printf '[%s] Sweep C — n-way curve (4 runs)\n' "$(ts)"
    for n in 3 5 10 13; do
        _launch "${PREFIX}_${n}w10s5q_agg" \
            evaluation.n_way="$n" evaluation.k_shot=10 \
            evaluation.n_query=5 evaluation.aggregate_query=true
    done
    _drain
fi

# ──────────────────────────────────────────────────────────────────────────────
# D. query-count × agg  (n_query ∈ {1,3,5,10}; aggregate ∈ {true,false})
#    n_query=1 with agg=false is identical to agg=true, so it's omitted in
#    the non-agg sweep.
# ──────────────────────────────────────────────────────────────────────────────
if [[ "$STEPS" == *D* ]]; then
    printf '[%s] Sweep D — query-count × agg (7 runs)\n' "$(ts)"
    for q in 1 3 5 10; do
        _launch "${PREFIX}_13w10s${q}q_agg" \
            evaluation.n_way=13 evaluation.k_shot=10 \
            evaluation.n_query="$q" evaluation.aggregate_query=true
    done
    for q in 3 5 10; do
        _launch "${PREFIX}_13w10s${q}q" \
            evaluation.n_way=13 evaluation.k_shot=10 \
            evaluation.n_query="$q" evaluation.aggregate_query=false
    done
    _drain
fi

# ──────────────────────────────────────────────────────────────────────────────
FAIL_COUNT=$(find "$FAIL_DIR" -maxdepth 1 -type f 2>/dev/null | wc -l)
printf '[%s] === All done — %s elapsed, %d failed ===\n' \
    "$(ts)" "$(reltime $((SECONDS-T0)))" "$FAIL_COUNT"
if (( FAIL_COUNT > 0 )); then
    printf '\nFailed experiments:\n'
    find "$FAIL_DIR" -maxdepth 1 -type f -exec basename {} \; | sort | sed 's/^/  /'
    exit 1
fi
