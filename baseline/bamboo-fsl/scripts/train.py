"""Main training entry point (Hydra-driven).

Launches episodic prototypical network training with full observability.
Configuration is loaded from configs/config.yaml and can be overridden
from the command line using Hydra syntax.

Usage::

    # Baseline training with defaults
    python scripts/train.py

    # Override backbone and N-way
    python scripts/train.py model.backbone=resnet50 training.n_way=10

    # Resume from checkpoint
    python scripts/train.py training.resume_from=checkpoints/baseline/checkpoint_last.pt

    # Hyperparameter sweep (Hydra multirun)
    python scripts/train.py --multirun model.backbone=resnet18,resnet50 training.n_way=5,10
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.sampler import build_class_split, build_instance_split
from src.data.transforms import get_eval_transform, get_train_transform
from src.models.backbone import EmbeddingNet
from src.models.distance_metrics import get_distance_fn
from src.models.prototypical_network import PrototypicalNetwork
from src.training.trainer import EpisodicTrainer
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    # ── Logging ─────────────────────────────────────────────────────────
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_fsl",
        log_file=log_dir / "train.log",
        level=logging.INFO,
    )

    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    # ── Seed ────────────────────────────────────────────────────────────
    set_seed(cfg.seed)

    # ── Device ──────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using device: {device}")

    # ── Dataset split strategy ───────────────────────────────────────────
    # instance_split (default): all 11 classes in every split, images divided
    #   per class. Allows N-way episodes up to 11-way in train/val/test.
    # class_split: disjoint species per split (classical FSL benchmark style).
    #   Only viable with many classes (>=30); with 11 species gives <=2 val
    #   classes which forces n_way=2.
    split_strategy = cfg.dataset.get("split_strategy", "instance")
    manifest = cfg.dataset.validation.get("manifest_path", None)

    # Load the full dataset once to compute splits
    _full_ds = FewShotDataset(
        root=cfg.dataset.root,
        transform=get_eval_transform(cfg.dataset.image_size),
        manifest_path=manifest,
    )
    logger.info(f"Full dataset: {len(_full_ds.classes)} classes, {len(_full_ds)} images")

    if split_strategy == "instance":
        idx_split = build_instance_split(
            dataset=_full_ds,
            train_frac=cfg.dataset.train_split,
            val_frac=cfg.dataset.val_split,
            seed=cfg.seed,
        )
        logger.info(
            f"Instance split -- train: {len(idx_split['train'])} imgs, "
            f"val: {len(idx_split['val'])} imgs, "
            f"test: {len(idx_split['test'])} imgs  "
            f"(all {len(_full_ds.classes)} classes in every split)"
        )

        train_ds = FewShotDataset(
            root=cfg.dataset.root,
            transform=get_train_transform(cfg.dataset.image_size),
            manifest_path=manifest,
            cache_in_memory=cfg.dataset.get("cache_in_memory", False),
            cache_resize=cfg.dataset.get("cache_resize", 256),
        )
        train_ds.restrict_to_indices(idx_split["train"])

        val_ds = FewShotDataset(
            root=cfg.dataset.root,
            transform=get_eval_transform(cfg.dataset.image_size),
            manifest_path=manifest,
            cache_in_memory=cfg.dataset.get("cache_in_memory", False),
            cache_resize=cfg.dataset.get("cache_resize", 256),
        )
        val_ds.restrict_to_indices(idx_split["val"])

    else:
        manual_split = cfg.dataset.get("class_split", None)
        if manual_split is not None:
            class_split = {k: list(v) for k, v in manual_split.items()}
            for required_key in ("train", "val", "test"):
                if required_key not in class_split:
                    raise ValueError(
                        f"dataset.class_split is missing '{required_key}' key"
                    )
            flat = [c for v in class_split.values() for c in v]
            if len(flat) != len(set(flat)):
                dupes = {c for c in flat if flat.count(c) > 1}
                raise ValueError(f"dataset.class_split has duplicate species: {dupes}")
            dataset_classes = set(_full_ds.classes)
            missing = dataset_classes - set(flat)
            extra = set(flat) - dataset_classes
            if missing or extra:
                raise ValueError(
                    f"dataset.class_split mismatch -- "
                    f"missing from config: {sorted(missing)}, "
                    f"not found on disk: {sorted(extra)}"
                )
            logger.info("Using manual class_split from config (train_split/val_split/test_split fractions ignored)")
        else:
            class_split = build_class_split(
                classes=_full_ds.classes,
                train_frac=cfg.dataset.train_split,
                val_frac=cfg.dataset.val_split,
                seed=cfg.seed,
            )
        logger.info(
            f"Class split -- train: {len(class_split['train'])} classes, "
            f"val: {len(class_split['val'])} classes, "
            f"test: {len(class_split['test'])} classes"
        )
        logger.info(f"Train classes: {sorted(class_split['train'])}")
        logger.info(f"Val classes:   {sorted(class_split['val'])}")
        logger.info(f"Test classes:  {sorted(class_split['test'])}")

        train_ds = FewShotDataset(
            root=cfg.dataset.root,
            transform=get_train_transform(cfg.dataset.image_size),
            manifest_path=manifest,
            split="train",
            class_split=class_split,
            cache_in_memory=cfg.dataset.get("cache_in_memory", False),
            cache_resize=cfg.dataset.get("cache_resize", 256),
        )
        val_ds = FewShotDataset(
            root=cfg.dataset.root,
            transform=get_eval_transform(cfg.dataset.image_size),
            manifest_path=manifest,
            split="val",
            class_split=class_split,
            cache_in_memory=cfg.dataset.get("cache_in_memory", False),
            cache_resize=cfg.dataset.get("cache_resize", 256),
        )

    logger.info(f"Train dataset: {train_ds}")
    logger.info(f"Val dataset:   {val_ds}")

    # ── Model ────────────────────────────────────────────────────────────
    mcfg = cfg.model
    distance_fn = get_distance_fn(
        metric=mcfg.distance_metric,
        embedding_dim=mcfg.embedding_dim,
        hidden_dim=mcfg.learned_metric.hidden_dim,
        n_layers=mcfg.learned_metric.n_layers,
    )

    embedding_net = EmbeddingNet(
        backbone_name=mcfg.backbone,
        embedding_dim=mcfg.embedding_dim,
        pretrained=mcfg.pretrained,
        dropout=mcfg.dropout,
        freeze_backbone=mcfg.freeze_backbone,
    )
    model = PrototypicalNetwork(embedding_net, distance_fn=distance_fn)
    logger.info(f"Model: {embedding_net}")

    # ── Train ────────────────────────────────────────────────────────────
    trainer = EpisodicTrainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        cfg=cfg,
        device=device,
    )

    resume = cfg.training.get("resume_from", None)
    results = trainer.train(resume_from=resume)

    logger.info(
        f"\nTraining complete. Best val accuracy: {results['best_val_acc']:.4f}"
    )


if __name__ == "__main__":
    main()
