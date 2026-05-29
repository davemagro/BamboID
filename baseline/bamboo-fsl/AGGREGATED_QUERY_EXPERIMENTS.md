# Aggregated Query Experiments

## What This Is

Standard FSL evaluation classifies each query image independently.
**Aggregated query** groups N query images of the same species, averages their
embeddings into one vector, then finds the nearest prototype — one prediction
per class group, not per image.

This mirrors the real deployment scenario: a user takes multiple photos of the
same bamboo plant and asks the system to identify it.

## Implementation Files Changed

| File | Change |
|---|---|
| `src/models/simpleshot.py` | Added `predict_aggregated()` |
| `src/models/linear_probe.py` | Added `predict_aggregated()` |
| `src/evaluation/fsl_evaluator.py` | Added `aggregate_query` flag |
| `configs/evaluation/simpleshot.yaml` | Added `aggregate_query: false` |
| `configs/evaluation/linear_probe.yaml` | Added `aggregate_query: false` |
| `scripts/eval_fsl.py` | Wires `aggregate_query` through to evaluator |

Enable via Hydra override: `evaluation.aggregate_query=true`

---

## Experiment Commands

Backbone: **DINO ViT-S off-the-shelf** (no fine-tuning)  
Classifiers: SimpleShot, LinearProbe  
Configurations: 10-shot/20-shot × 1-query/3-query/5-query aggregated + 3-query/5-query non-aggregated  
Total: 20 runs (~2–3 min each on GPU)

### DINO OTS + SimpleShot, Aggregated

```bash
# 10-shot, 1 query image per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=10 evaluation.n_query=1 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10s1q_agg

# 10-shot, 3 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=10 evaluation.n_query=3 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10s3q_agg

# 10-shot, 5 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10s5q_agg

# 20-shot, 1 query image per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=20 evaluation.n_query=1 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_20s1q_agg

# 20-shot, 3 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=20 evaluation.n_query=3 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_20s3q_agg

# 20-shot, 5 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=20 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_20s5q_agg
```

### DINO OTS + LinearProbe, Aggregated

```bash
# 10-shot, 1 query image per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=10 evaluation.n_query=1 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10s1q_agg

# 10-shot, 3 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=10 evaluation.n_query=3 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10s3q_agg

# 10-shot, 5 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10s5q_agg

# 20-shot, 1 query image per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=20 evaluation.n_query=1 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_20s1q_agg

# 20-shot, 3 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=20 evaluation.n_query=3 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_20s3q_agg

# 20-shot, 5 query images per class group
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=20 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_20s5q_agg
```

### Non-Aggregated Baselines (for comparison)

Same k_shot configurations, same n_query counts, but each query image classified
independently (no embedding averaging). Comparing these against the aggregated runs
above isolates the effect of aggregation vs. simply using more query images.

Note: n_query=1 non-aggregated is mathematically identical to n_query=1 aggregated —
no need to run separately.

```bash
# --- SimpleShot, non-aggregated ---

# 10-shot, 3 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=10 evaluation.n_query=3 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10s3q

# 10-shot, 5 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10s5q

# 20-shot, 3 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=20 evaluation.n_query=3 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_20s3q

# 20-shot, 5 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.k_shot=20 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_20s5q
```

```bash
# --- LinearProbe, non-aggregated ---

# 10-shot, 3 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=10 evaluation.n_query=3 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10s3q

# 10-shot, 5 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10s5q

# 20-shot, 3 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=20 evaluation.n_query=3 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_20s3q

# 20-shot, 5 query images, standard per-image eval
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.k_shot=20 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_20s5q
```

---

## Baseline Results (5-shot, standard per-image eval, val split)

| Backbone | Classifier | Accuracy | 95% CI |
|---|---|---|---|
| DINO OTS | SimpleShot | 71.18% | [70.54, 71.79] |
| DINO OTS | LinearProbe | 74.99% | [74.44, 75.59] |

These are the reference numbers to compare aggregated results against.

---

## N-Way Ablation (all 13 classes)

The val/test class-disjoint splits are irrelevant for DINO off-the-shelf — the backbone
has never seen any bamboo species, so all 13 classes are equally novel. Evaluating on
all classes gives a more realistic picture of deployment performance.

To enable the all-classes split on **any** command in this document, add two overrides:

```bash
evaluation.eval_split=all evaluation.n_way=N
```

The `all` split is defined in `configs/dataset/bamboo.yaml` and includes all 13 species.
For SimpleShot, the feature center is automatically computed from all 13 classes when
using this split (instead of the train-split-only center used otherwise).

Fixed config for this ablation: **10-shot, 5-query aggregated**. Any shot/query/agg
combination from the sections above can be reproduced at a different n_way by adding
`evaluation.n_way=N evaluation.eval_split=all` overrides.

### DINO OTS + SimpleShot, N-Way Aggregated

```bash
# 3-way
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=3 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_3way_10s5q_agg

# 5-way
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=5 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_5way_10s5q_agg

# 10-way
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10way_10s5q_agg

# 13-way (all classes every episode)
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_13way_10s5q_agg
```

### DINO OTS + LinearProbe, N-Way Aggregated

```bash
# 3-way
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=3 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_3way_10s5q_agg

# 5-way
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=5 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_5way_10s5q_agg

# 10-way
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10way_10s5q_agg

# 13-way (all classes every episode)
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 evaluation.aggregate_query=true \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_13way_10s5q_agg
```

### N-Way Non-Aggregated (for comparison)

```bash
# SimpleShot
python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=3 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_3way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=5 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_5way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_10way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=simpleshot \
  evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_simpleshot_13way_10s5q

# LinearProbe
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=3 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_3way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=5 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_5way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=10 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_10way_10s5q

python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe \
  evaluation.n_way=13 evaluation.k_shot=10 evaluation.n_query=5 \
  evaluation.eval_split=all backbone_checkpoint=null dataset.root=data/bamboo \
  experiment_name=eval_dino_ots_lp_13way_10s5q
```

---

## Metrics & What to Look For

### Primary metric
**Mean accuracy ± 95% CI** — reported per run, comparable across all configurations.

### Four comparisons to make

| Comparison | How | What it shows |
|---|---|---|
| Aggregated 1q → 3q → 5q (same k_shot) | Hold k_shot fixed, vary n_query across agg runs | Does averaging more images cancel noise and push accuracy up? |
| Standard vs aggregated (same k_shot, same n_query) | `*_3q` vs `*_3q_agg`, `*_5q` vs `*_5q_agg` | Is aggregation itself adding value, or is it just more images? |
| 10-shot vs 20-shot (same classifier, same n_query) | Hold n_query fixed, compare k_shot | Does a richer support set matter as much as aggregating queries? |
| 3-way → 5-way → 10-way → 13-way (n-way ablation) | All-classes split, fixed 10s5q config | How does accuracy degrade as the classification task gets harder? |
| All runs vs 5-shot 15-query standard baseline | Compare against the baseline table below | Is 10/20-shot aggregated competitive with the established benchmark? |

### What is logged

All values are saved to `results/<experiment_name>/eval_results.json`:

| Field | Description |
|---|---|
| `accuracy_mean` | Mean top-1 accuracy over all episodes |
| `accuracy_ci_lo` / `accuracy_ci_hi` | 95% bootstrap CI bounds |
| `k_shot`, `n_query`, `n_way`, `n_episodes` | Episode config |
| `aggregate_query` | Whether aggregation was enabled |
| `backbone`, `classifier`, `backbone_checkpoint` | Model config |
| `elapsed_s` | Wall-clock eval time |

The final accuracy line is also printed to the log file (`logs/eval_fsl.log`):
```
Final: 0.XXXX [0.XXXX, 0.XXXX] (backbone=dino_vits16, classifier=..., checkpoint=off-the-shelf)
```

### Known gap
`per_episode_acc` (the full list of 600 per-episode values) is **excluded** from the saved
JSON — only the mean is stored. This means post-hoc distribution analysis or plotting
episode accuracy histograms requires re-running the eval. If you want the full list
saved, add it to `save_results()` in `src/evaluation/fsl_evaluator.py` before running.

---

## Notes

- **Accuracy meaning changes:** Standard eval = fraction of query *images* correct.
  Aggregated eval = fraction of query *class groups* correct per episode.
  Both are valid; aggregated is more aligned with deployment.
- **n_query=1 aggregated = standard n_query=1:** With only 1 image per group,
  averaging does nothing. Results should match a non-aggregated 1-query run.
- **Wider CIs expected at n_query=1:** Only 4 trials per episode (4-way × 1 group),
  so per-episode accuracy is coarser (0/4, 1/4, 2/4, 3/4, 4/4 only).
  600 episodes still gives a stable mean.
- **Why accuracy should increase with more queries:** Averaging more embeddings
  cancels noise and produces a vector closer to the true class center.
