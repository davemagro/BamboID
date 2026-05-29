"""Transfer learning trainer: fine-tune a pretrained backbone on bamboo base classes.

Trains a backbone (ResNet-50 or DINO ViT-S) with a temporary linear head using
standard cross-entropy on the base classes. At the end of training (or on best
checkpoint), saves the backbone weights only — the linear head is discarded.
These backbone weights are loaded by eval_fsl.py for downstream FSL evaluation.

DINO ViT-S fine-tuning uses layer-wise LR decay: earlier transformer blocks
receive a lower LR to avoid destroying the pretrained representations.
"""

from __future__ import annotations

import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import FewShotDataset
from src.data.sampler import EpisodicSampler, collate_episode
from src.models.distance_metrics import euclidean_distance
from src.training.schedulers import EarlyStopping, build_optimizer, build_scheduler
from src.utils.seeding import set_seed
from src.utils.timer import ETA

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Layer-wise LR decay for DINO ViT
# ─────────────────────────────────────────────────────────────────────────────

def _build_layerwise_param_groups(
    backbone: nn.Module,
    base_lr: float,
    decay_factor: float,
    classifier: nn.Module,
    classifier_lr: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Build optimizer param groups with layer-wise LR decay for ViT backbones.

    Earlier blocks get lower LR: lr = base_lr * decay_factor^(depth_from_top).
    The classifier head always uses classifier_lr (== base_lr typically).

    Args:
        backbone: ViT backbone with a .blocks attribute (list of transformer blocks).
        base_lr: LR for the deepest (last) blocks and norm layer.
        decay_factor: Multiplicative decay per block going towards the input.
        classifier: Linear classification head.
        classifier_lr: LR for the classification head.
        weight_decay: Applied to all groups.

    Returns:
        List of param group dicts for torch.optim.
    """
    if not hasattr(backbone, "blocks"):
        logger.warning(
            "Backbone has no .blocks attribute — falling back to single LR group. "
            "Layer-wise LR decay is only supported for ViT backbones."
        )
        return [
            {"params": list(backbone.parameters()), "lr": base_lr, "weight_decay": weight_decay},
            {"params": list(classifier.parameters()), "lr": classifier_lr, "weight_decay": weight_decay},
        ]

    n_blocks = len(backbone.blocks)
    groups: List[Dict[str, Any]] = []

    # Patch embedding and positional encoding — lowest LR
    patch_params = list(backbone.patch_embed.parameters())
    if hasattr(backbone, "pos_embed"):
        patch_params.append(backbone.pos_embed)
    if hasattr(backbone, "cls_token"):
        patch_params.append(backbone.cls_token)
    patch_lr = base_lr * (decay_factor ** n_blocks)
    groups.append({"params": patch_params, "lr": patch_lr, "weight_decay": 0.0})

    # Transformer blocks — LR increases towards the output
    for i, block in enumerate(backbone.blocks):
        block_lr = base_lr * (decay_factor ** (n_blocks - 1 - i))
        groups.append({
            "params": list(block.parameters()),
            "lr": block_lr,
            "weight_decay": weight_decay,
        })

    # Norm layer — same as last block
    if hasattr(backbone, "norm"):
        groups.append({
            "params": list(backbone.norm.parameters()),
            "lr": base_lr,
            "weight_decay": weight_decay,
        })

    # Classification head
    groups.append({
        "params": list(classifier.parameters()),
        "lr": classifier_lr,
        "weight_decay": weight_decay,
    })

    return groups


def _compute_prototypes(embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    classes = labels.unique(sorted=True)
    return torch.stack([embeddings[labels == c].mean(dim=0) for c in classes])


# ─────────────────────────────────────────────────────────────────────────────
# TransferModel — backbone + linear head wrapper
# ─────────────────────────────────────────────────────────────────────────────

class TransferModel(nn.Module):
    """Backbone (EmbeddingNet) + linear classification head.

    The backbone outputs L2-normalized embeddings. The linear head is used
    only during training and is discarded when saving the backbone checkpoint.

    Args:
        embedding_net: EmbeddingNet (use_projection_head=False recommended
            so we keep rich backbone features without extra compression).
        n_classes: Number of base training classes.
    """

    def __init__(self, embedding_net: nn.Module, n_classes: int) -> None:
        super().__init__()
        self.embedding_net = embedding_net
        self.classifier = nn.Linear(embedding_net.embedding_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.embedding_net(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalized embeddings (no classification head)."""
        return self.embedding_net(x)

    def save_backbone(self, path: Path) -> None:
        """Save only the backbone (embedding_net) weights.

        This checkpoint is loaded by eval_fsl.py for FSL evaluation.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "backbone_state_dict": self.embedding_net.state_dict(),
                "embedding_dim": self.embedding_net.embedding_dim,
                "backbone_name": self.embedding_net.backbone_name,
            },
            path,
        )
        logger.info(f"Backbone checkpoint saved -> {path}")


# ─────────────────────────────────────────────────────────────────────────────
# TransferTrainer
# ─────────────────────────────────────────────────────────────────────────────

class TransferTrainer:
    """Fine-tunes a pretrained backbone on bamboo base classes.

    Train phase: standard cross-entropy mini-batches on base classes.
    Val phase: episodic nearest-neighbor on novel classes (backbone only).
    At the end of training, saves the backbone weights to
    ``<checkpoint_dir>/backbone_best.pt``.

    Args:
        model: TransferModel wrapping the backbone and a linear head.
        train_dataset: Training split (base classes).
        val_dataset: Validation split (novel classes).
        cfg: Full Hydra config.
        device: Torch device string.
    """

    def __init__(
        self,
        model: TransferModel,
        train_dataset: FewShotDataset,
        val_dataset: FewShotDataset,
        cfg: DictConfig,
        device: str | torch.device = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.device = torch.device(device)

        self.tcfg = cfg.training
        self.dcfg = cfg.dataset
        self.mcfg = cfg.model

        # Build optimizer — use layer-wise LR for DINO ViT
        use_layerwise = bool(self.mcfg.get("layerwise_lr_decay", False))
        if use_layerwise:
            decay_factor = float(self.mcfg.get("layerwise_lr_decay_factor", 0.75))
            base_lr = float(self.tcfg.optimizer.lr)
            wd = float(self.tcfg.optimizer.get("weight_decay", 0.05))
            param_groups = _build_layerwise_param_groups(
                backbone=self.model.embedding_net.backbone,
                base_lr=base_lr,
                decay_factor=decay_factor,
                classifier=self.model.classifier,
                classifier_lr=base_lr,
                weight_decay=wd,
            )
            opt_name = self.tcfg.optimizer.name.lower()
            betas = tuple(self.tcfg.optimizer.get("betas", [0.9, 0.999]))
            if opt_name == "adamw":
                self.optimizer = optim.AdamW(param_groups, betas=betas)
            elif opt_name == "adam":
                self.optimizer = optim.Adam(param_groups, betas=betas)
            else:
                self.optimizer = optim.SGD(param_groups, momentum=0.9, nesterov=True)
            n_groups = len(param_groups)
            logger.info(
                f"Layer-wise LR decay enabled: {n_groups} param groups, "
                f"decay_factor={decay_factor}"
            )
        else:
            self.optimizer = build_optimizer(
                list(self.model.parameters()), self.tcfg.optimizer
            )

        self.scheduler = build_scheduler(
            self.optimizer, self.tcfg.scheduler, n_epochs=self.tcfg.n_epochs
        )

        self.use_amp: bool = bool(self.tcfg.get("mixed_precision", False))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        es_cfg = self.tcfg.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=int(es_cfg.get("patience", 15)),
            min_delta=float(es_cfg.get("min_delta", 0.001)),
            mode="max",
        ) if es_cfg.get("enabled", True) else None

        self.log_dir = Path(cfg.log_dir)
        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
        self._json_log_path = self.log_dir / "metrics.jsonl"

        self.start_epoch: int = 0
        self.best_val_acc: float = 0.0
        self.epoch_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """Run the full training loop and save backbone checkpoint."""
        self._print_banner()

        train_loader = DataLoader(
            self.train_dataset,
            batch_size=int(self.tcfg.batch_size),
            shuffle=True,
            num_workers=int(self.dcfg.get("num_workers", 0)),
            pin_memory=bool(self.dcfg.get("pin_memory", True)) and torch.cuda.is_available(),
            drop_last=True,
            persistent_workers=int(self.dcfg.get("num_workers", 0)) > 0,
        )

        n_way_val = min(self.tcfg.n_way, len(self.val_dataset.classes))
        val_sampler = EpisodicSampler(
            dataset=self.val_dataset,
            n_way=n_way_val,
            k_shot=self.tcfg.k_shot,
            n_query=self.tcfg.n_query,
            n_episodes=self.tcfg.val_episodes,
            balanced=True,
            seed=self.cfg.seed + 1,
        )
        val_collate = partial(
            collate_episode, n_way=n_way_val,
            k_shot=self.tcfg.k_shot, n_query=self.tcfg.n_query,
        )
        val_loader = DataLoader(
            self.val_dataset,
            batch_sampler=val_sampler,
            num_workers=int(self.dcfg.get("num_workers", 0)),
            pin_memory=bool(self.dcfg.get("pin_memory", True)) and torch.cuda.is_available(),
            collate_fn=val_collate,
            persistent_workers=int(self.dcfg.get("num_workers", 0)) > 0,
        )

        epoch_eta = ETA(total=self.tcfg.n_epochs - self.start_epoch)

        for epoch in range(self.start_epoch, self.tcfg.n_epochs):
            train_metrics = self._run_train_epoch(train_loader, epoch)

            val_metrics: Dict[str, float] = {}
            if (epoch + 1) % self.tcfg.val_frequency == 0:
                val_metrics = self._run_val_epoch(val_loader, epoch)

            val_acc = val_metrics.get("accuracy", 0.0)
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()

            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                # Save backbone checkpoint on best val acc
                self.model.save_backbone(
                    self.checkpoint_dir / "backbone_best.pt"
                )

            record = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_acc": val_acc,
                "lr": self.optimizer.param_groups[-1]["lr"],
                "best_val_acc": self.best_val_acc,
                "epoch_time_s": epoch_eta.lap(),
            }
            self.epoch_log.append(record)
            self._log_epoch(record, is_best)
            epoch_eta.step()

            if self.early_stopping is not None:
                if self.early_stopping.step(val_acc):
                    logger.info(
                        f"Early stopping triggered after {epoch + 1} epochs."
                    )
                    break

        # Always save the final backbone state too
        self.model.save_backbone(self.checkpoint_dir / "backbone_last.pt")
        self.writer.close()
        return {"best_val_acc": self.best_val_acc, "log": self.epoch_log}

    # ------------------------------------------------------------------
    # Train epoch
    # ------------------------------------------------------------------

    def _run_train_epoch(
        self, loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        n_batches = len(loader)
        t_start = time.time()

        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits = self.model(images)
                loss = nn.functional.cross_entropy(logits, labels)

            self.scaler.scale(loss).backward()

            clip = self.tcfg.get("gradient_clip", None)
            if clip is not None:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), float(clip))

            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()
            total_correct += (logits.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)

            if (batch_idx + 1) % max(1, n_batches // 5) == 0 or batch_idx == n_batches - 1:
                logger.info(
                    f"  [train] batch {batch_idx+1:>4}/{n_batches}  "
                    f"loss={total_loss/(batch_idx+1):.4f}  "
                    f"acc={total_correct/total_samples:.4f}  "
                    f"elapsed={time.time()-t_start:.1f}s"
                )

        avg_loss = total_loss / n_batches
        avg_acc = total_correct / total_samples
        self.writer.add_scalar("train/loss", avg_loss, epoch)
        self.writer.add_scalar("train/accuracy", avg_acc, epoch)
        return {"loss": avg_loss, "accuracy": avg_acc}

    # ------------------------------------------------------------------
    # Val epoch — episodic NN on novel classes
    # ------------------------------------------------------------------

    def _run_val_epoch(
        self, loader: DataLoader, epoch: int
    ) -> Dict[str, float]:
        self.model.eval()
        total_acc = 0.0
        n_episodes = len(loader)

        with torch.no_grad():
            for sup_imgs, sup_labels, qry_imgs, qry_labels in loader:
                n_way, k_shot = sup_imgs.shape[:2]
                flat_sup = sup_imgs.reshape(n_way * k_shot, *sup_imgs.shape[2:]).to(self.device)
                flat_sup_labels = sup_labels.reshape(-1).to(self.device)
                qry_imgs = qry_imgs.to(self.device)
                qry_labels = qry_labels.to(self.device)

                sup_emb = self.model.encode(flat_sup)
                qry_emb = self.model.encode(qry_imgs)

                prototypes = _compute_prototypes(sup_emb, flat_sup_labels)
                distances = euclidean_distance(qry_emb, prototypes)
                preds = (-distances).argmax(dim=1)
                total_acc += (preds == qry_labels).float().mean().item()

        avg_acc = total_acc / n_episodes
        self.writer.add_scalar("val/accuracy", avg_acc, epoch)
        logger.info(f"  [val] episodic NN acc={avg_acc:.4f} over {n_episodes} episodes")
        return {"accuracy": avg_acc}

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log_epoch(self, record: Dict[str, Any], is_best: bool) -> None:
        best_marker = " <-- BEST" if is_best else ""
        logger.info(
            f"Epoch {record['epoch']:>3}/{self.tcfg.n_epochs}  "
            f"train_loss={record['train_loss']:.4f}  train_acc={record['train_acc']:.4f}  "
            f"val_acc={record['val_acc']:.4f}  lr={record['lr']:.2e}  "
            f"best={record['best_val_acc']:.4f}{best_marker}"
        )
        with open(self._json_log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _print_banner(self) -> None:
        line = "-" * 70
        logger.info(line)
        logger.info("  BAMBOO FSL -- TRANSFER LEARNING (backbone fine-tuning)")
        logger.info(line)
        logger.info(f"  Experiment  : {self.cfg.experiment_name}")
        logger.info(f"  Backbone    : {self.mcfg.backbone}")
        logger.info(f"  Pretrained  : {self.mcfg.pretrained}")
        logger.info(f"  Layer LR    : {self.mcfg.get('layerwise_lr_decay', False)}")
        logger.info(f"  Batch size  : {self.tcfg.batch_size}")
        logger.info(f"  Epochs      : {self.tcfg.n_epochs}")
        logger.info(f"  LR          : {self.tcfg.optimizer.lr}")
        logger.info(f"  Log dir     : {self.log_dir}")
        logger.info(f"  Ckpt dir    : {self.checkpoint_dir}")
        logger.info(line)

        dist = self.train_dataset.class_distribution()
        logger.info("  TRAIN CLASSES (base)")
        for sp, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            logger.info(f"    {sp:<28} {cnt:>4}")
        logger.info(f"  Total: {sum(dist.values())} images, {len(dist)} classes")

        vdist = self.val_dataset.class_distribution()
        logger.info("  VAL CLASSES (novel)")
        for sp, cnt in sorted(vdist.items(), key=lambda x: -x[1]):
            logger.info(f"    {sp:<28} {cnt:>4}")
        logger.info(f"  Total: {sum(vdist.values())} images, {len(vdist)} classes")
        logger.info(line)

        config_path = self.log_dir / "resolved_config.yaml"
        with open(config_path, "w") as f:
            f.write(OmegaConf.to_yaml(self.cfg, resolve=True))
        logger.info(f"  Resolved config saved -> {config_path}")
        logger.info(line)
