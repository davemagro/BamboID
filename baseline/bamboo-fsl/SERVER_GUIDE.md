# Server Experiment Guide

Step-by-step instructions for running all bamboo-fsl baseline experiments on a
rented GPU server. Follow the sections in order.

> **Why these specific experiments?**
>
> The original bamboo-fsl model uses episodic (meta-learning) training with a
> prototypical network. During development it showed clear overfitting: training
> accuracy approached 99% while validation accuracy stagnated and val loss
> diverged. This is expected — the bamboo dataset is small (~1738 images, 11
> species) and class-disjoint splits leave very few examples per class for the
> episodic learner to generalize from.
>
> Rather than continuing to tune the episodic baseline, we designed this
> experiment set to compare it against non-meta-learning FSL approaches that
> are known to be competitive on small datasets:
>
> - **Exp 1 (Classical training):** same ResNet-18 backbone, but trained with
>   standard cross-entropy instead of episode sampling — tests whether removing
>   the episodic objective alone helps generalization.
> - **Exp 2 (Transfer + FSL eval):** freeze a stronger pretrained backbone
>   (ResNet-50 or DINO ViT-S) and evaluate it directly on novel classes using
>   SimpleShot or a linear probe — tests whether richer pretrained features
>   bypass the small-data problem entirely.
>
> All experiments share the same class-disjoint split (6 train / 4 val / 3 test
> classes) so results are directly comparable to the episodic baseline.

---

## 0. Before You Rent

### Recommended specs

| Resource | Minimum | Recommended |
|---|---|---|
| GPU VRAM | 8 GB | 16 GB |
| RAM | 16 GB | 32 GB |
| Disk | 20 GB | 40 GB |
| CUDA | 12.x | 12.8 |
| OS | Ubuntu 20.04+ | Ubuntu 22.04 |

Common options: RunPod RTX 3090 / RTX 4090, Vast.ai A100, Lambda Labs A10.

> DINO ViT-S fine-tuning uses the most memory (~6 GB VRAM for batch 32).
> If renting a smaller GPU, reduce `training.batch_size=8` for that run.

### What to have ready locally before connecting

- [ ] Smoke test passed on laptop: `python scripts/smoke_test.py --skip-dino`
- [ ] Laptop sanity-check configs ran and showed loss decreasing
- [ ] Dataset folder ready to upload (`data/bamboo/`)
- [ ] Your SSH key added to the server provider

---

## 1. Upload Code and Data

Connect to the server:
```bash
ssh user@<server-ip>
```

Upload the project (from your local machine, not from the server):
```bash
# Upload code
rsync -avz --exclude '__pycache__' --exclude '*.pyc' --exclude '.venv' \
    bamboo-fsl/ user@<server-ip>:~/bamboo-fsl/

# Upload dataset
rsync -avz data/bamboo/ user@<server-ip>:~/bamboo-fsl/data/bamboo/
```

> If the server provider gives you object storage (S3, etc.) instead of direct
> SSH, use their CLI to upload `data/bamboo/` and then download it on the server.

Verify the upload:
```bash
# On the server
ls ~/bamboo-fsl/data/bamboo/    # should list your species folders
ls ~/bamboo-fsl/scripts/        # should include train_classical.py, etc.
```

---

## 2. Environment Setup

All commands below run on the server from `~/bamboo-fsl/`.

```bash
cd ~/bamboo-fsl
```

Create a virtual environment and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA 12.8 + all other dependencies
pip install -r requirements.txt
```

Confirm GPU is visible:
```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Should print: True  and your GPU name
```

> If it prints `False`, the CUDA driver isn't set up. Most GPU providers
> pre-install CUDA — check their docs or pick a different image/template.

### DINO setup (first-time only)

DINO ViT-S loads via `torch.hub` on first use, which downloads ~330 MB. Run
this once to cache it before starting long training runs:

```bash
python -c "import torch; torch.hub.load('facebookresearch/dino:main', 'dino_vits16', pretrained=True, verbose=False); print('DINO cached.')"
```

---

## 3. Start a tmux Session

Training runs take 30 min – several hours. Use tmux so they keep running if
your SSH connection drops:

```bash
tmux new-session -s bamboo
```

To re-attach after disconnecting:
```bash
tmux attach -s bamboo
```

Inside tmux, activate the environment:
```bash
source ~/bamboo-fsl/.venv/bin/activate
cd ~/bamboo-fsl
```

---

## 4. Run the Smoke Test on the Server

Always do this first — it confirms the environment is correct before committing
to long training runs:

```bash
python scripts/smoke_test.py --dataset-root data/bamboo --skip-dino
```

This takes ~3–5 minutes and runs every pipeline with 2 epochs / 5 episodes.
Only proceed to Section 5 if you see `ALL ACTIVE PIPELINES PASSED`.

To also test DINO (skip if you already ran the DINO cache step):
```bash
python scripts/smoke_test.py --dataset-root data/bamboo
```

---

## 5. Run the Experiments

### Pre-build the on-disk image cache (one-time)

Eval scripts read a single precomputed tensor file (`data/bamboo/.cache/eval_tensors_224_v1.pt`) instead of decoding + transforming the dataset on every run. Build it once before launching any eval experiments:

```bash
python scripts/build_image_cache.py dataset.root=data/bamboo
# ~1 min for ~2000 images; produces a ~1.3 GB file. No-op on rerun unless dataset changes.
```

If you add/remove images or change `src/data/transforms.py:get_eval_transform`, the next eval will fail loud with "rebuild your cache" — rerun the command.

### Sizing `num_workers` / `MAX_JOBS_{SS,LP}`

Whenever you set `num_workers` (in `configs/dataset/bamboo.yaml` or per-run overrides), ensure both constraints hold:

```
MAX_JOBS_SS * num_workers <= nproc
MAX_JOBS_LP * num_workers <= nproc
```

`nproc` is the rented server's CPU count. Oversubscribing CPU costs more time than it saves. Defaults for a 12-vCPU box with `MAX_JOBS_SS=MAX_JOBS_LP=2`: `num_workers=4` (or `0` when the precomputed tensor cache is active, since each `__getitem__` is then an O(1) tensor row lookup).

### Running

Run each experiment in its own tmux window (`Ctrl+B c` to open a new window,
`Ctrl+B 0/1/2...` to switch). That way you can monitor multiple runs in
parallel if the GPU has enough memory, or queue them sequentially.

### Experiment 0 — Episodic Baseline (original bamboo-fsl model)

**What it does:** Trains the original prototypical network with episodic
(meta-learning) sampling — the model the project started with. Re-running it
here gives a clean, server-side reference result to compare all other
experiments against.

```bash
python scripts/train.py \
    dataset.root=data/bamboo \
    experiment_name=episodic_baseline
```

To resume if interrupted:
```bash
python scripts/train.py \
    dataset.root=data/bamboo \
    experiment_name=episodic_baseline \
    training.resume_from=checkpoints/episodic_baseline/checkpoint_last.pt
```

Expected: ~60–90 min. Val accuracy is likely to stagnate or diverge (this is
the known overfitting issue that motivated the other experiments). That result
is still valid to report — it is the baseline everything else is compared to.

---

### Experiment 1 — Classical Training (bamboo-fsl prototypical network)

**What it does:** Trains the same ResNet-18 + projection head as the episodic
baseline, but with standard cross-entropy over all 6 base classes instead of
episodic sampling. Validation uses nearest-neighbor on novel classes so the
val metric is directly comparable to the episodic baseline.

```bash
python scripts/train_classical.py \
    dataset.root=data/bamboo \
    experiment_name=classical_resnet18
```

Expected: ~30–60 min on a mid-range GPU. Watch for train loss decreasing and
val accuracy rising above chance (>25% for 4-way). If val accuracy stays flat,
the backbone is overfitting — that's still a valid result to report.

---

### Experiment 2a — Transfer Fine-Tuning (ResNet-50)

**What it does:** Fine-tunes a pretrained ResNet-50 on the 6 bamboo base
classes with cross-entropy. Saves `backbone_best.pt` for use in Exp 2b.

```bash
python scripts/train_transfer.py \
    dataset.root=data/bamboo \
    experiment_name=transfer_resnet50
```

Expected: ~45–90 min. Checkpoint saved at:
`checkpoints/transfer_resnet50/backbone_best.pt`

---

### Experiment 2a — Transfer Fine-Tuning (DINO ViT-S)

**What it does:** Same as above but with DINO ViT-S/16. Uses layer-wise LR
decay so earlier transformer blocks train more slowly.

```bash
python scripts/train_transfer.py \
    model=dino_vits \
    dataset.root=data/bamboo \
    experiment_name=transfer_dino_vits
```

Expected: ~60–120 min (ViT is slower per epoch than ResNet). Checkpoint:
`checkpoints/transfer_dino_vits/backbone_best.pt`

> If you get CUDA OOM: add `training.batch_size=16` (or `=8`) to the command.

---

### Experiment 2b — FSL Evaluation (8 combinations)

Run **after** Exp 2a has completed and saved its checkpoints.
Each eval run takes ~5–15 min.

#### Off-the-shelf backbones (no bamboo fine-tuning)

```bash
# ResNet-50 + SimpleShot
python scripts/eval_fsl.py \
    dataset.root=data/bamboo \
    experiment_name=eval_r50_ots_simpleshot

# ResNet-50 + LinearProbe
python scripts/eval_fsl.py \
    evaluation=linear_probe \
    dataset.root=data/bamboo \
    experiment_name=eval_r50_ots_linearprobe

# DINO ViT-S + SimpleShot
python scripts/eval_fsl.py \
    model=dino_vits \
    dataset.root=data/bamboo \
    experiment_name=eval_dino_ots_simpleshot

# DINO ViT-S + LinearProbe
python scripts/eval_fsl.py \
    model=dino_vits \
    evaluation=linear_probe \
    dataset.root=data/bamboo \
    experiment_name=eval_dino_ots_linearprobe
```

#### Fine-tuned backbones (using checkpoints from Exp 2a)

```bash
# ResNet-50 fine-tuned + SimpleShot
python scripts/eval_fsl.py \
    backbone_checkpoint=checkpoints/transfer_resnet50/backbone_best.pt \
    dataset.root=data/bamboo \
    experiment_name=eval_r50_ft_simpleshot

# ResNet-50 fine-tuned + LinearProbe
python scripts/eval_fsl.py \
    backbone_checkpoint=checkpoints/transfer_resnet50/backbone_best.pt \
    evaluation=linear_probe \
    dataset.root=data/bamboo \
    experiment_name=eval_r50_ft_linearprobe

# DINO ViT-S fine-tuned + SimpleShot
python scripts/eval_fsl.py \
    model=dino_vits \
    backbone_checkpoint=checkpoints/transfer_dino_vits/backbone_best.pt \
    dataset.root=data/bamboo \
    experiment_name=eval_dino_ft_simpleshot

# DINO ViT-S fine-tuned + LinearProbe
python scripts/eval_fsl.py \
    model=dino_vits \
    backbone_checkpoint=checkpoints/transfer_dino_vits/backbone_best.pt \
    evaluation=linear_probe \
    dataset.root=data/bamboo \
    experiment_name=eval_dino_ft_linearprobe
```

---

## 6. Monitor Progress

### Live log

Each script writes to `logs/<experiment_name>/train_classical.log` (or
`train_transfer.log` / `eval_fsl.log`). Follow it live:

```bash
tail -f logs/classical_resnet18/train_classical.log
```

### TensorBoard

Training and transfer runs write TensorBoard events. To view them, forward
port 6006 from the server to your laptop:

```bash
# On your laptop (new terminal)
ssh -L 6006:localhost:6006 user@<server-ip>

# On the server
tensorboard --logdir logs/ --port 6006
```

Then open `http://localhost:6006` in your browser.

### GPU utilization

```bash
watch -n 2 nvidia-smi
```

---

## 7. What Success Looks Like

| Experiment | Expected result |
|---|---|
| Episodic baseline | Val accuracy likely stagnant or diverging — this is the known overfitting issue, still a valid baseline result |
| Classical training | Train loss ↓, val NN accuracy > 25% (above random for 4-way) |
| Transfer ResNet-50 | Train accuracy > 70% by epoch 30 |
| Transfer DINO | Train accuracy > 75% by epoch 30 (DINO features transfer well) |
| Eval off-the-shelf | SimpleShot DINO > SimpleShot ResNet-50 (DINO clusters better) |
| Eval fine-tuned | Fine-tuned > off-the-shelf for both backbones |
| LinearProbe vs SimpleShot | LinearProbe should match or beat SimpleShot |

If any eval run gives accuracy near random chance (25% for 4-way), check the
log to confirm episodes are being sampled correctly and the backbone is loading.

---

## 8. Download Results

From your local machine after all runs finish:

```bash
# Download logs (metrics, TensorBoard events)
rsync -avz user@<server-ip>:~/bamboo-fsl/logs/ bamboo-fsl/logs/

# Download result JSON files
rsync -avz user@<server-ip>:~/bamboo-fsl/results/ bamboo-fsl/results/

# Download best checkpoints (for later evaluation or deployment)
rsync -avz --include='*/' --include='backbone_best.pt' --include='checkpoint_best.pt' \
    --exclude='*' user@<server-ip>:~/bamboo-fsl/checkpoints/ bamboo-fsl/checkpoints/
```

Results for each eval run are in:
`results/<experiment_name>/eval_results.json`

Each JSON contains `accuracy_mean`, `accuracy_ci_lo`, `accuracy_ci_hi`, plus
the backbone and classifier used — ready to copy into your results table.

---

## 9. Resuming an Interrupted Training Run

Classical and transfer trainers save `checkpoint_last.pt` every epoch.
If a run is killed (server time limit, OOM, etc.):

```bash
# Resume classical training
python scripts/train_classical.py \
    dataset.root=data/bamboo \
    experiment_name=classical_resnet18 \
    training.resume_from=checkpoints/classical_resnet18/checkpoint_last.pt

# Resume transfer training (ResNet-50)
# Note: transfer_trainer.py does not support resume_from yet.
# Re-run from scratch — epochs are short, it won't take long.
python scripts/train_transfer.py \
    dataset.root=data/bamboo \
    experiment_name=transfer_resnet50
```

Eval runs are fast enough (~5–15 min each) that they don't need resuming —
just re-run if interrupted.

---

## 10. Quick Reference — All Commands

```bash
# Smoke test (always run first)
python scripts/smoke_test.py --dataset-root data/bamboo

# Exp 0 — episodic baseline (original model)
python scripts/train.py dataset.root=data/bamboo experiment_name=episodic_baseline

# Exp 1
python scripts/train_classical.py dataset.root=data/bamboo experiment_name=classical_resnet18

# Exp 2a
python scripts/train_transfer.py dataset.root=data/bamboo experiment_name=transfer_resnet50
python scripts/train_transfer.py model=dino_vits dataset.root=data/bamboo experiment_name=transfer_dino_vits

# Exp 2b — off-the-shelf
python scripts/eval_fsl.py dataset.root=data/bamboo experiment_name=eval_r50_ots_simpleshot
python scripts/eval_fsl.py evaluation=linear_probe dataset.root=data/bamboo experiment_name=eval_r50_ots_linearprobe
python scripts/eval_fsl.py model=dino_vits dataset.root=data/bamboo experiment_name=eval_dino_ots_simpleshot
python scripts/eval_fsl.py model=dino_vits evaluation=linear_probe dataset.root=data/bamboo experiment_name=eval_dino_ots_linearprobe

# Exp 2b — fine-tuned
python scripts/eval_fsl.py backbone_checkpoint=checkpoints/transfer_resnet50/backbone_best.pt dataset.root=data/bamboo experiment_name=eval_r50_ft_simpleshot
python scripts/eval_fsl.py backbone_checkpoint=checkpoints/transfer_resnet50/backbone_best.pt evaluation=linear_probe dataset.root=data/bamboo experiment_name=eval_r50_ft_linearprobe
python scripts/eval_fsl.py model=dino_vits backbone_checkpoint=checkpoints/transfer_dino_vits/backbone_best.pt dataset.root=data/bamboo experiment_name=eval_dino_ft_simpleshot
python scripts/eval_fsl.py model=dino_vits backbone_checkpoint=checkpoints/transfer_dino_vits/backbone_best.pt evaluation=linear_probe dataset.root=data/bamboo experiment_name=eval_dino_ft_linearprobe
```
