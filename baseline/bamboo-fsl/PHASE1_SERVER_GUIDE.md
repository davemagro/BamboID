# Phase 1 — Server Experiment Guide (Model Selection)

This is the **model-selection** phase. Goal: pick a single (backbone, classifier) pair
plus its inference settings, so the rest of the project (stratified robustness,
RPi deployment, integration) can be built on top of one frozen choice — not a
moving target.

Phase 1 deliberately does **not** include the stratified robustness experiments
(location LOLO, camera, temporal, composition). Those characterize a *chosen*
model; running them across every candidate is wasted compute. They come in Phase 2.

---

## 0. What Phase 1 Actually Decides

| Decision | How |
|---|---|
| Which backbone? | Step A (backbone × classifier comparison) |
| Which classifier? (SS+centering, SS-no-centering, or LP) | Step A — centering is folded in |
| Does accuracy hold at our deployment registry size (k-shot)? | Step B |
| Does accuracy hold as we register more species (n-way scaling)? | Step C |
| Does multi-photo aggregation help, and at what query count? | Step D |
| Does the chosen backbone meet the RPi 5 latency budget? | Step E (RPi-side, **not** on the server) |

Open-set rejection (confidence threshold for unknown species) is deferred — it
needs a small code change before it can run, and it does not affect which
backbone we pick. It will be added once Step A is done.

---

## 1. Pre-Flight (same as before)

Specs, upload, env setup, smoke test — identical to `SERVER_GUIDE.md` §0–§4.
The only Phase-1-specific addition: confirm all five model configs resolve.

```bash
cd ~/bamboo-fsl
source .venv/bin/activate

# Sanity-check model configs (each should print without error)
for m in resnet50 efficientnet_b0 mobilenet_v3 dino_vits dinov2_vits; do
    python -c "from hydra import compose, initialize; \
import hydra; \
hydra.core.global_hydra.GlobalHydra.instance().clear(); \
initialize(version_base=None, config_path='configs'); \
print('$m:', compose('config_eval_fsl', overrides=['model=$m']).model.backbone)"
done
```

Pre-cache hub weights so the first run isn't stuck downloading:

```bash
python -c "import torch; \
torch.hub.load('facebookresearch/dino:main',   'dino_vits16',  pretrained=True, verbose=False); \
torch.hub.load('facebookresearch/dinov2',      'dinov2_vits14',                     verbose=False); \
print('hub weights cached')"
```

Start a tmux session and stay in it for the rest of the runs:

```bash
tmux new-session -s phase1
```

### Pre-build the on-disk image cache (one-time, ~1 min)

Every eval reads a single precomputed tensor file (`data/bamboo/.cache/eval_tensors_224_v1.pt`) instead of decoding + transforming 2110 images on every run. Build it once before launching any Step-A experiments:

```bash
python scripts/build_image_cache.py dataset.root=data/bamboo
# → data/bamboo/.cache/eval_tensors_224_v1.pt  (~1.3 GB)
# Re-run is a no-op once the dataset hash matches. Force with +rebuild=true.
```

If you change the dataset (add/remove/rename images) or `get_eval_transform` in `src/data/transforms.py`, the next eval run will **fail loud** with "rebuild your cache" — rerun the command above.

### Sizing `num_workers` / `MAX_JOBS_{SS,LP}`

Before launching parallel runs, satisfy both:

```
MAX_JOBS_SS * num_workers <= nproc
MAX_JOBS_LP * num_workers <= nproc
```

`nproc` is the rented server's CPU count (`nproc` shell command). Violating this oversubscribes CPU and slows everything — Step A on a 12-vCPU box with `num_workers=0` + `MAX_JOBS_SS=2` ran at ~13.7 s/episode because two single-threaded eval loops were CPU-bound while 10 cores idled. With the precomputed tensor cache active (previous subsection), `num_workers=0` is fine; without it, set `num_workers=4` for the current 12-vCPU / `MAX_JOBS_SS=MAX_JOBS_LP=2` config. Override per-run via `EXTRA_OVERRIDES="dataset.num_workers=4"` if needed.

---

## 2. Run Order (strict)

Each step depends on the previous one's result. **Do not skip ahead** — Step B/C/D
target the winner from Step A; running them blind wastes compute.

```
A → (read results, pick winner) → B → C → D → E (on RPi)
```

Estimated wall-clock on a single mid-range GPU (RTX 3090 / 4090):

| Step | Runs | Approx time |
|---|---|---|
| A — Backbone × classifier (SS+ctr / SS-noctr / LP) | 15 | 2–4 h |
| B — k-shot curve | 5 | 30–60 min |
| C — n-way curve | 4 | 25–45 min |
| D — query × agg | 7 | 45–90 min |
| **Total (server)** | **31** | **~4–7 h** |

---

## 3. Step A — Backbone × Classifier Selection

**What it does:** 5 backbones × 3 classifier variants at the canonical setting
(13-way, 10-shot, 5-query, aggregated, eval_split=all, 600 episodes).
This is the single comparison that picks our deployment model.

**Backbones compared:** `resnet50`, `efficientnet_b0`, `mobilenet_v3`,
`dino_vits`, `dinov2_vits`.
**Classifier variants:** SimpleShot with centering, SimpleShot **without**
centering, LinearProbe.

> **Why all three together:** running centering as a separate later step risks
> locking in LinearProbe when SimpleShot-no-centering would have won. Folding
> it in adds 5 runs (~30 min) and removes the ordering hazard.

```bash
bash scripts/run_backbone_comparison.sh
```

Result naming:
- `results/eval_backbone_<backbone>_ss_13w10s5q_agg/`        — SS, centering ON
- `results/eval_backbone_<backbone>_ss_noctr_13w10s5q_agg/`  — SS, centering OFF
- `results/eval_backbone_<backbone>_lp_13w10s5q_agg/`        — LinearProbe

### How to pick the winner

After all 15 runs finish, look at three things together — accuracy *is not* the
only criterion since this model has to deploy on a Pi 5.

1. **Accuracy** (`accuracy_mean` and 95% CI). Anything inside another model's CI
   is statistically a tie — break ties by criteria 2 and 3.
2. **Param count / FLOPs** (proxy for RPi latency until Step E runs). Smaller
   wins if accuracy ties.
3. **Self-supervised vs supervised**. DINO/DINOv2 features often generalize
   better to new species; this matters for novel-species registration even if
   accuracy looks similar on known classes.

For SimpleShot, the winner could be either centering variant. Lock in whichever
won — that becomes the deployment default for the chosen backbone.

Write the winner to `results/PHASE1_WINNER.md` (free-form note) — including
backbone, classifier (`simpleshot` or `linear_probe`), and centering choice
(`use_centering=true` or `false`). You'll plug these into the next steps.

---

## 4. Steps B, C, D — Characterize the Winner

Plug in your Step A winner via env vars. **Run all three sweeps in one go:**

```bash
BACKBONE=dinov2_vits CLASSIFIER=linear_probe \
    bash scripts/run_phase1_with_winner.sh
```

(Replace `dinov2_vits` / `linear_probe` with your actual winner. Valid
`CLASSIFIER` values: `simpleshot`, `linear_probe`.)

If SimpleShot won Step A *without* centering, also pass the override:

```bash
BACKBONE=dinov2_vits CLASSIFIER=simpleshot \
    EXTRA_OVERRIDES="evaluation.use_centering=false" \
    bash scripts/run_phase1_with_winner.sh
```

To run only a subset (e.g. re-do just k-shot):

```bash
BACKBONE=dinov2_vits CLASSIFIER=linear_probe STEPS="B" \
    bash scripts/run_phase1_with_winner.sh
```

### What each sweep measures

| Sweep | Varies | Fixed at | Tells us |
|---|---|---|---|
| **B — k-shot** | k ∈ {1, 3, 5, 10, 20} | 13-way, n_query=5, agg | How many registration photos per species are *enough* |
| **C — n-way** | n ∈ {3, 5, 10, 13}    | k=10, n_query=5, agg   | How accuracy scales with registry size up to deployment target |
| **D — query × agg** | n_query ∈ {1, 3, 5, 10}; agg ∈ {true, false} | 13-way, k=10 | Whether aggregating multiple query photos at inference helps, and how many to ask the user for |

### N-way stress test above 13 — DEFERRED to Phase 2

The dataset only has 13 species, so n > 13 needs *borrowed distractor classes*
from a related plant dataset. That's a separate setup task; not included here.
It belongs with the robustness experiments, not model selection.

---

## 6. Step E — Raspberry Pi 5 Latency Check *(NOT on the server)*

Run this **on the actual RPi 5**, not the rented GPU. Server CPU latency is
not representative of ARM Cortex-A76.

After Steps A–D, you'll have one chosen backbone. Export it to ONNX and time
single-image inference on the Pi:

```bash
# (rough recipe — script not included in Phase 1; build separately on the Pi)
# 1. Export EmbeddingNet backbone to ONNX
# 2. Run onnxruntime inference 30 times on a representative image
# 3. Report median + p95 latency
```

**Hard requirement to ship:** < 5 s / image at the chosen backbone, ideally < 2 s
with INT8 quantization. If the Step A winner blows the budget, fall back to the
strongest *small* backbone (likely MobileNet-V3 or EfficientNet-B0) and re-run
Steps B/C/D with that one. That's the cost of skipping latency as a hard filter
upfront — accept it, do not re-litigate Step A.

---

## 7. Monitoring & Downloading Results

Same as `SERVER_GUIDE.md` §6 and §8. Per-experiment stdout lives in
`logs/<step_dir>/<experiment_name>.out`. JSON results are in
`results/<experiment_name>/eval_results.json`.

Quick log tail:

```bash
tail -f logs/backbone_cmp/eval_backbone_dinov2_vits_lp_13w10s5q_agg.out
```

Download to laptop after each step (don't wait until the end):

```bash
rsync -avz user@<server-ip>:~/bamboo-fsl/results/ bamboo-fsl/results/
rsync -avz user@<server-ip>:~/bamboo-fsl/logs/    bamboo-fsl/logs/
```

---

## 8. After Phase 1 — What's Next

Once you have a frozen (backbone, classifier, k, n_query, agg) tuple:

1. **Phase 2 — robustness:** run `run_lolo_experiments.sh` and (once metadata
   is filled in) the camera / temporal / composition stratified evals on the
   chosen model only.
2. **N-way stress test** with borrowed distractor classes (deployment-scaling
   claim).
3. **Open-set rejection** experiment (confidence threshold sweep on held-out
   species — needs a small `eval_fsl.py` change to enable).
4. **Integration:** registration pipeline + inference service + RPi build,
   using the frozen choices from Phase 1.

If any Phase 1 result *contradicts* an existing design assumption (e.g. the
winner is too slow for RPi and the small-backbone fallback drops accuracy below
the 90–95% target), pause integration and revisit — don't paper over it.

---

## 9. Quick Reference — Phase 1 Commands

```bash
# Step A — pick backbone + classifier (15 runs: 5 backbones × {SS+ctr, SS-noctr, LP})
bash scripts/run_backbone_comparison.sh

# Steps B+C+D — characterize the winner (16 runs total)
BACKBONE=<winner> CLASSIFIER=<simpleshot|linear_probe> \
    bash scripts/run_phase1_with_winner.sh

# If SS-no-centering won A, pass the centering override:
BACKBONE=<winner> CLASSIFIER=simpleshot \
    EXTRA_OVERRIDES="evaluation.use_centering=false" \
    bash scripts/run_phase1_with_winner.sh

# Just one sweep, if re-running:
BACKBONE=<winner> CLASSIFIER=<...> STEPS="B" \
    bash scripts/run_phase1_with_winner.sh

# Step E — on the RPi, not the server (separate task)
```
