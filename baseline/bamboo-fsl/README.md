# Bamboo Few-Shot Learning (bamboo-fsl)

Portable bamboo species identification using **Prototypical Networks** with few-shot learning. Designed for deployment on **Raspberry Pi CM5 + Camera Module 3**.

- **12 bamboo species**, 1,738 images across 23 geographic locations
- **Target accuracy**: ≥95% on pre-trained species, ≥90% on user-registered novel species
- **Inference constraint**: Results within 30 seconds on Pi CM5
- Supports **novel species registration post-deployment** — no retraining required

---

## Project Structure

```
bamboo-fsl/
├── configs/           # Hydra YAML configs (dataset, model, training, eval)
├── src/
│   ├── data/         # FewShotDataset, EpisodicSampler, transforms, validation
│   ├── models/       # EmbeddingNet, PrototypicalNetwork, distances, registry
│   ├── training/     # EpisodicTrainer, losses, schedulers
│   ├── evaluation/   # Metrics, LOLO/random-split/stratified validators
│   ├── utils/        # Logging, seeding, checkpointing, visualization, timer
│   └── inference/    # BambooInferencePipeline (Pi-ready stubs)
├── scripts/          # Entry-point scripts
├── tests/            # Smoke tests (pytest)
├── logs/             # Training logs + TensorBoard runs
├── checkpoints/      # Model weights (.pt files)
└── results/          # Metrics JSON, confusion matrices, embedding plots
```

---

## Setup

### Option A — pip (recommended for development)

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Option B — conda

```bash
conda env create -f environment.yml
conda activate bamboo-fsl
```

### Option C — GPU (PyTorch with CUDA 12.1)

```bash
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 \
    --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## Dataset Preparation

Place the dataset so it matches one of these layouts:

```
# Flat layout (species at root)
data/bamboo/
    bangto/
        img001.jpg
        ...
    botong/
        ...

# Nested layout (location → species)
data/bamboo/
    laguna/
        bangto/
            img001.jpg
        botong/
            ...
    cebu/
        ...
```

Both layouts are auto-detected.

---

## Example Commands

### 1 — Validate dataset & generate manifest

```bash
python scripts/validate_data.py \
    --root data/bamboo \
    --out results/dataset_manifest.json
```

### 2 — Smoke test (verifies pipeline on dummy data, no real images needed)

```bash
python -m pytest tests/test_smoke.py -v
```

### 3 — Baseline training (ResNet-18, 5-way 5-shot)

```bash
python scripts/train.py \
    dataset.root=data/bamboo \
    experiment_name=resnet18_5w5s
```

### 3b — Laptop smoke test (CPU, ~5–15 min, NOT for reporting)

A separate set of configs lives alongside the baseline (`config_laptop.yaml`,
`dataset/bamboo_laptop.yaml`, `model/prototypical_laptop.yaml`,
`training/laptop.yaml`, `evaluation/laptop.yaml`). They use a smaller image
size (128), a frozen MobileNetV3 backbone, 5 epochs × 20 episodes, and 0
DataLoader workers — enough to confirm the pipeline runs and peek at early
accuracy without a GPU.

```bash
python scripts/train.py --config-name=config_laptop dataset.root=data/bamboo
```

Override individual laptop settings without editing the files:

```bash
# Run only 2 epochs
python scripts/train.py --config-name=config_laptop \
    dataset.root=data/bamboo training.n_epochs=2

# Mix laptop dataset/model with baseline training schedule
python scripts/train.py --config-name=config_laptop \
    dataset.root=data/bamboo training=default
```

Evaluate the smoke-test checkpoint the same way as the baseline (see #5),
pointing `--checkpoint` at `checkpoints/laptop_smoke/checkpoint_best.pt`.

### 4 — Backbone benchmark (sweep across architectures)

```bash
python scripts/train.py --multirun \
    dataset.root=data/bamboo \
    model.backbone=resnet18,resnet34,resnet50,mobilenet_v3_large,efficientnet_b0 \
    experiment_name=backbone_sweep
```

### 5 — Evaluate checkpoint

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/resnet18_5w5s/checkpoint_best.pt \
    --root data/bamboo \
    --strategy random_split \
    --n-episodes 600
```

### 6 — Leave-One-Location-Out evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/resnet18_5w5s/checkpoint_best.pt \
    --root data/bamboo \
    --strategy lolo
```

### 7 — Visualize embedding space (t-SNE)

```bash
python scripts/visualize_embeddings.py \
    --checkpoint checkpoints/resnet18_5w5s/checkpoint_best.pt \
    --root data/bamboo \
    --method tsne \
    --out results/embeddings_tsne.png
```

### 8 — Register a novel species

```bash
python scripts/register_species.py \
    --checkpoint checkpoints/resnet18_5w5s/checkpoint_best.pt \
    --registry results/registry.json \
    --species-name "kawayan-tinik" \
    --support-dir data/new_species/support \
    --test-image data/new_species/query.jpg
```

### 9 — Resume interrupted training

```bash
python scripts/train.py \
    dataset.root=data/bamboo \
    experiment_name=resnet18_5w5s \
    training.resume_from=checkpoints/resnet18_5w5s/checkpoint_last.pt
```

### 10 — Launch TensorBoard

```bash
tensorboard --logdir logs/
```

---

## Configuration Override Examples

All configs live in `configs/`. Override any key from the CLI:

```bash
# Change N-way and distance metric
python scripts/train.py dataset.root=data/bamboo \
    training.n_way=10 model.distance_metric=cosine

# Use SGD with cosine annealing
python scripts/train.py dataset.root=data/bamboo \
    training.optimizer.name=sgd training.optimizer.lr=0.01 \
    training.scheduler.name=cosine

# Enable mixed precision
python scripts/train.py dataset.root=data/bamboo \
    training.mixed_precision=true

# Freeze backbone (linear probe)
python scripts/train.py dataset.root=data/bamboo \
    model.freeze_backbone=true training.optimizer.lr=0.01
```

### Manually choose which species go to train/val/test

Only applies when `dataset.split_strategy=class`. Set `dataset.class_split` in
the YAML (see the commented example in `configs/dataset/bamboo.yaml`) and the
fraction fields (`train_split`/`val_split`/`test_split`) are ignored. Every
species on disk must appear in exactly one split — the script validates this
and errors out on duplicates, missing species, or unknown names.

CLI overrides also work, though list syntax is awkward:

```bash
python scripts/train.py dataset.root=data/bamboo \
    'dataset.class_split.train=[bolo,bangto,green-tiring,bayug,yellow-tiring,botong]' \
    'dataset.class_split.val=[chinese-bamboo,bagacay,golden-bamboo]' \
    'dataset.class_split.test=[tinik,unknown-species-1]'
```

---

## Extending the System

### Add a new backbone

1. Edit `src/models/backbone.py` → `build_backbone()`.
2. Add the new name and feature dimension.
3. Reference it via `model.backbone=<name>` in config.

### Add a new distance metric

1. Implement a function `fn(queries, prototypes) → (N, C)` in `src/models/distance_metrics.py`.
2. Register it in `get_distance_fn()`.

### Add a new architecture (Matching Networks, Relation Networks)

1. Create a new module in `src/models/` implementing the episodic forward API.
2. Add a factory in `scripts/train.py` that selects the model.

### Enable LOLO or composition-stratified evaluation

- LOLO is fully implemented — it uses location metadata from the nested dataset layout.
- Camera-stratified and composition-stratified validators will auto-activate once per-image metadata is available via the manifest.

---

## Reproducibility

Every experiment auto-saves its resolved config to `logs/<experiment_name>/resolved_config.yaml`. Checkpoints include full RNG state for exact resumption.

---

## Hardware Notes (Raspberry Pi CM5)

- Use `--device cpu` for all Pi inference.
- Inference pipeline: `src/inference/pipeline.py`.
- Camera capture: stub in `BambooInferencePipeline.capture_and_predict()` — replace with `picamera2` calls.
- Quantization (optional, for speed): Use `torch.quantization.quantize_dynamic` on the loaded model before deployment.
