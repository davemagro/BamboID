#!/usr/bin/env bash
#
# run_stratified_experiments.sh
# Capture-condition robustness evaluation (Phase 2, experiment #4).
#
# Answers the thesis concern: the reference gallery is collected on good
# dry-season days — does identification survive different light / rain?
#
# 5 runs, all DINO ViT-S/16 (off-the-shelf) + LinearProbe, k=10, q5, 5 seeds:
#   1. tod_midday    — gallery=midday;    queries split midday/afternoon/morning
#   2. tod_afternoon — gallery=afternoon; queries split afternoon/midday/morning
#   3. weather_sunny — gallery=sunny;     queries split sunny/partly_cloudy/rainy
#   4. env_open      — gallery=open;      queries split open/partial/shaded
#   5. env_partial   — gallery=partial;   queries split partial/open/shaded
#
# Runs 1 & 2 give the symmetric time-of-day delta; 4 & 5 the symmetric
# open<->partial-canopy delta (8 species well-powered). Run 3 is the rain test
# (well-powered only for budha / unknown-species-1 / unknown-species-3 /
# yellow-tiring). NOTE: weather=rainy and environment=shaded are sparse — the
# `shaded` subgroup is a single species (botong), so treat it as a footnote,
# not a claim. See per_species / paired_comparisons in each result JSON.
#
# Usage (from bamboo-fsl project root):
#   bash scripts/run_stratified_experiments.sh
#
# Env overrides:
#   DATASET_ROOT=data/bamboo        dataset path (default)
#   LOG_DIR=logs/stratified         per-experiment stdout/stderr dir (default)
#   SKIP_EXISTING=true              skip runs whose result JSON already exists

set -uo pipefail

ROOT="${DATASET_ROOT:-data/bamboo}"
LOG_DIR="${LOG_DIR:-logs/stratified}"
SKIP_EXISTING="${SKIP_EXISTING:-true}"
FAIL_DIR="$LOG_DIR/.failures"

mkdir -p "$LOG_DIR" "$FAIL_DIR"

ts()      { date '+%H:%M:%S'; }
reltime() { local s=$1; printf '%dm%02ds' $((s/60)) $((s%60)); }

_exists() { [[ -f "results/$1/stratified_results.json" ]]; }

run() {
    local name="$1"; shift
    local t0=$SECONDS

    if [[ "$SKIP_EXISTING" == "true" ]] && _exists "$name"; then
        printf '[%s] SKIP   %s (result exists)\n' "$(ts)" "$name"
        return 0
    fi

    printf '[%s] START  %s\n' "$(ts)" "$name"
    if python scripts/eval_stratified.py \
            dataset.root="$ROOT" \
            experiment_name="$name" \
            "$@" >"$LOG_DIR/$name.out" 2>&1; then
        printf '[%s] DONE   %s  (%s)\n' "$(ts)" "$name" "$(reltime $((SECONDS-t0)))"
    else
        printf '[%s] FAIL   %s  (see %s/%s.out)\n' "$(ts)" "$name" "$LOG_DIR" "$name"
        cp "$LOG_DIR/$name.out" "$FAIL_DIR/$name.out"
    fi
}

run eval_stratified_tod_midday \
    stratified.condition_field=time_of_day \
    stratified.gallery_condition=midday

run eval_stratified_tod_afternoon \
    stratified.condition_field=time_of_day \
    stratified.gallery_condition=afternoon

run eval_stratified_weather_sunny \
    stratified.condition_field=weather \
    stratified.gallery_condition=sunny

run eval_stratified_env_open \
    stratified.condition_field=environment \
    stratified.gallery_condition=open

run eval_stratified_env_partial \
    stratified.condition_field=environment \
    stratified.gallery_condition=partial

printf '[%s] all stratified runs complete\n' "$(ts)"
