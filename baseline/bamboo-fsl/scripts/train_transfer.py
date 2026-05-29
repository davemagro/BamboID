"""Backbone fine-tuning (transfer learning) entry point.

Fine-tunes a pretrained backbone (ResNet-50 or DINO ViT-S) on the bamboo base
classes using standard cross-entropy. Saves backbone weights only — the linear
head is discarded. The saved backbone is then used by eval_fsl.py for FSL
evaluation with SimpleShot or linear probe classifiers.

Usage::

    # Fine-tune ResNet-50 (default)
    python scripts/train_transfer.py

    # Fine-tune DINO ViT-S
    python scripts/train_transfer.py model=dino_vits experiment_name=transfer_dino_vits

    # Override learning rate
    python scripts/train_transfer.py training.optimizer.lr=0.00005

Saved backbone checkpoint::

    checkpoints/<experiment_name>/backbone_best.pt   ← best val accuracy
    checkpoints/<experiment_name>/backbone_last.pt   ← last epoch

These paths are passed to eval_fsl.py via backbone_checkpoint=<path>.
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
from src.training.transfer_trainer import TransferModel, TransferTrainer
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


@hydra.main(version_base=None, config_path="../configs", config_name="config_transfer")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_transfer",
        log_file=log_dir / "train_transfer.log",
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
        pretrained=mcfg.pretrained,
        dropout=mcfg.get("dropout", 0.0),
        freeze_backbone=False,
        use_projection_head=mcfg.get("use_projection_head", False),
        # embedding_dim only matters when use_projection_head=True
        embedding_dim=mcfg.get("embedding_dim", 256),
    )
    model = TransferModel(embedding_net, n_classes=mcfg.n_classes)
    logger.info(
        f"TransferModel: backbone={mcfg.backbone}, "
        f"feat_dim={embedding_net.embedding_dim}, "
        f"n_classes={mcfg.n_classes}"
    )

    trainer = TransferTrainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        cfg=cfg,
        device=device,
    )

    results = trainer.train()
    logger.info(
        f"\nFine-tuning complete. Best val accuracy: {results['best_val_acc']:.4f}"
    )
    logger.info(
        f"Backbone saved to: {Path(cfg.checkpoint_dir) / 'backbone_best.pt'}"
    )


if __name__ == "__main__":
    main()
