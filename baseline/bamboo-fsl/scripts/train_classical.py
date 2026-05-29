"""Classical (non-episodic) training entry point for bamboo-fsl.

Trains the prototypical network backbone with standard cross-entropy over all
base classes instead of episodic sampling. Validation uses episodic nearest-
neighbor on novel classes so the metric is directly comparable to episodic
training results.

Usage::

    # Default (resnet18, same backbone as episodic baseline)
    python scripts/train_classical.py

    # Override backbone
    python scripts/train_classical.py model.backbone=resnet50

    # Override experiment name / learning rate
    python scripts/train_classical.py experiment_name=classical_resnet18_lr1e3 training.optimizer.lr=0.001

    # Resume from checkpoint
    python scripts/train_classical.py training.resume_from=checkpoints/classical_resnet18/checkpoint_last.pt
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
from src.data.transforms import get_eval_transform, get_train_transform
from src.models.backbone import EmbeddingNet
from src.models.classical_classifier import ClassicalClassifier
from src.training.classical_trainer import ClassicalTrainer
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config_classical")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_classical",
        log_file=log_dir / "train_classical.log",
        level=logging.INFO,
    )
    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    set_seed(cfg.seed)

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    logger.info(f"Using device: {device}")

    # Class-disjoint split — train on base classes, val on novel classes
    manifest = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}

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

    mcfg = cfg.model
    embedding_net = EmbeddingNet(
        backbone_name=mcfg.backbone,
        embedding_dim=mcfg.embedding_dim,
        pretrained=mcfg.pretrained,
        dropout=mcfg.dropout,
        freeze_backbone=mcfg.freeze_backbone,
        use_projection_head=mcfg.use_projection_head,
    )
    model = ClassicalClassifier(embedding_net, n_classes=mcfg.n_classes)
    logger.info(f"Model: {model}")

    trainer = ClassicalTrainer(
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
