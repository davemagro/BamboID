"""Classical (non-episodic) training loop for bamboo species classification.

Trains ClassicalClassifier with standard cross-entropy batches over the base
(train) classes. Validation runs episodic nearest-neighbor on the novel (val)
classes using only the backbone embeddings — no classification head — so the
val metric is directly comparable to EpisodicTrainer.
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
from src.models.classical_classifier import ClassicalClassifier
from src.models.distance_metrics import euclidean_distance
from src.models.prototypical_network import PrototypicalNetwork
from src.training.schedulers import EarlyStopping, build_optimizer, build_scheduler
from src.utils.checkpointing import save_checkpoint, load_checkpoint
from src.utils.seeding import set_seed
from src.utils.timer import ETA

logger = logging.getLogger(__name__)


def _compute_prototypes(embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    classes = labels.unique(sorted=True)
    return torch.stack([embeddings[labels == c].mean(dim=0) for c in classes])


class ClassicalTrainer:
    """Manages the classical training lifecycle for ClassicalClassifier.

    Train phase: standard mini-batch cross-entropy on base classes.
    Val phase: episodic nearest-neighbor on novel classes (backbone only,
    no classification head) — gives a directly comparable FSL metric.

    Args:
        model: ClassicalClassifier to train.
        train_dataset: Training split (base classes).
        val_dataset: Validation split (novel classes).
        cfg: Full Hydra config.
        device: Torch device string.
    """

    def __init__(
        self,
        model: ClassicalClassifier,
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

        self.optimizer = build_optimizer(
            self.model.trainable_parameters(), self.tcfg.optimizer
        )
        self.scheduler = build_scheduler(
            self.optimizer, self.tcfg.scheduler, n_epochs=self.tcfg.n_epochs
        )

        self.use_amp: bool = bool(self.tcfg.get("mixed_precision", False))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        es_cfg = self.tcfg.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=int(es_cfg.get("patience", 20)),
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

    def train(self, resume_from: Optional[str] = None) -> Dict[str, Any]:
        """Run the full training loop."""
        if resume_from is not None:
            self._resume(resume_from)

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

            record = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_metrics.get("loss", float("nan")),
                "val_acc": val_acc,
                "lr": self.optimizer.param_groups[0]["lr"],
                "best_val_acc": self.best_val_acc,
                "epoch_time_s": epoch_eta.lap(),
            }
            self.epoch_log.append(record)
            self._log_epoch(record, is_best)
            epoch_eta.step()

            ckpt_cfg = self.tcfg.checkpoint
            if ckpt_cfg.get("save_last", True):
                self._save("last", epoch, val_acc)
            if is_best and ckpt_cfg.get("save_best", True):
                self._save("best", epoch, val_acc)
            n = int(ckpt_cfg.get("save_every_n_epochs", 0))
            if n > 0 and (epoch + 1) % n == 0:
                self._save(f"epoch_{epoch+1:04d}", epoch, val_acc)

            if self.early_stopping is not None:
                if self.early_stopping.step(val_acc):
                    logger.info(
                        f"Early stopping triggered after {epoch + 1} epochs."
                    )
                    break

        self.writer.close()
        return {"best_val_acc": self.best_val_acc, "log": self.epoch_log}

    # ------------------------------------------------------------------
    # Train epoch — standard cross-entropy batches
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
    # Val epoch — episodic NN on novel classes (no classification head)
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
        return {"loss": float("nan"), "accuracy": avg_acc}

    # ------------------------------------------------------------------
    # Logging / checkpointing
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
        logger.info("  BAMBOO FSL -- CLASSICAL TRAINING")
        logger.info(line)
        logger.info(f"  Experiment : {self.cfg.experiment_name}")
        logger.info(f"  Backbone   : {self.cfg.model.backbone}")
        logger.info(f"  Batch size : {self.tcfg.batch_size}")
        logger.info(f"  Epochs     : {self.tcfg.n_epochs}")
        logger.info(f"  LR         : {self.tcfg.optimizer.lr}")
        logger.info(f"  Val        : {self.tcfg.n_way}-way {self.tcfg.k_shot}-shot NN "
                    f"({self.tcfg.val_episodes} episodes)")
        logger.info(f"  Log dir    : {self.log_dir}")
        logger.info(line)

        logger.info("  TRAIN CLASSES (base)")
        dist = self.train_dataset.class_distribution()
        for sp, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            logger.info(f"    {sp:<28} {cnt:>4}")
        logger.info(f"  Total: {sum(dist.values())} images, {len(dist)} classes")

        logger.info("  VAL CLASSES (novel — episodic NN only)")
        vdist = self.val_dataset.class_distribution()
        for sp, cnt in sorted(vdist.items(), key=lambda x: -x[1]):
            logger.info(f"    {sp:<28} {cnt:>4}")
        logger.info(f"  Total: {sum(vdist.values())} images, {len(vdist)} classes")
        logger.info(line)

        config_path = self.log_dir / "resolved_config.yaml"
        with open(config_path, "w") as f:
            f.write(OmegaConf.to_yaml(self.cfg, resolve=True))
        logger.info(f"  Resolved config saved -> {config_path}")
        logger.info(line)

    def _save(self, tag: str, epoch: int, val_acc: float) -> None:
        path = self.checkpoint_dir / f"checkpoint_{tag}.pt"
        save_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            epoch=epoch + 1,
            best_val_acc=self.best_val_acc,
            cfg=OmegaConf.to_container(self.cfg, resolve=True),
            extra={"val_acc": val_acc},
        )

    def _resume(self, path: str) -> None:
        state = load_checkpoint(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            device=self.device,
        )
        self.start_epoch = state["epoch"]
        self.best_val_acc = state.get("best_val_acc", 0.0)
        logger.info(
            f"Resumed from {path} -- epoch {self.start_epoch}, "
            f"best_val_acc={self.best_val_acc:.4f}"
        )
