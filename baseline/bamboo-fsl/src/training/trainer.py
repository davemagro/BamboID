"""Episodic training loop for Prototypical Networks.

Provides full observability:
  - Startup banner with config summary and class distribution table
  - Per-episode running loss/accuracy and ETA
  - Per-epoch summary with best-so-far tracking
  - TensorBoard + JSON structured logging
  - Checkpoint save/restore (model, optimizer, scheduler, RNG, epoch)
  - Mixed precision (AMP) support
  - Early stopping
"""

from __future__ import annotations

import json
import logging
import os
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data.dataset import FewShotDataset
from src.data.sampler import EpisodicSampler, collate_episode
from src.models.prototypical_network import PrototypicalNetwork
from src.training.losses import PrototypicalLoss
from src.training.schedulers import EarlyStopping, build_optimizer, build_scheduler
from src.utils.checkpointing import load_checkpoint, save_checkpoint
from src.utils.seeding import set_seed
from src.utils.timer import ETA

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_dataloader(
    dataset: FewShotDataset,
    n_way: int,
    k_shot: int,
    n_query: int,
    n_episodes: int,
    balanced: bool,
    num_workers: int,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    available = len(dataset.classes)
    if available < n_way:
        logger.warning(
            f"Split '{dataset.split}' has only {available} classes but n_way={n_way} "
            f"was requested. Capping n_way to {available} for this split. "
            f"Consider using a smaller train_split so more classes go to val/test, "
            f"or lower training.n_way in the config."
        )
        n_way = available
    sampler = EpisodicSampler(
        dataset=dataset,
        n_way=n_way,
        k_shot=k_shot,
        n_query=n_query,
        n_episodes=n_episodes,
        balanced=balanced,
        seed=seed,
    )
    # partial is picklable; lambda closures are not (breaks Windows spawn workers)
    collate_fn = partial(collate_episode, n_way=n_way, k_shot=k_shot, n_query=n_query)
    # pin_memory only helps when a CUDA GPU is present
    effective_pin = pin_memory and torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=effective_pin,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )


def _episode_accuracy(logits: torch.Tensor, query_labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == query_labels).float().mean().item()


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class EpisodicTrainer:
    """Manages the full episodic training lifecycle.

    Args:
        model: Prototypical network to train.
        train_dataset: Training split dataset.
        val_dataset: Validation split dataset.
        cfg: Full Hydra config (OmegaConf DictConfig).
        device: Torch device string or object.
    """

    def __init__(
        self,
        model: PrototypicalNetwork,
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

        # Optimizer & scheduler
        self.optimizer = build_optimizer(
            self.model.trainable_parameters(), self.tcfg.optimizer
        )
        self.scheduler = build_scheduler(
            self.optimizer, self.tcfg.scheduler, n_epochs=self.tcfg.n_epochs
        )

        # Loss
        self.criterion = PrototypicalLoss(
            label_smoothing=float(self.tcfg.get("label_smoothing", 0.0))
        )

        # AMP
        self.use_amp: bool = bool(self.tcfg.get("mixed_precision", False))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Early stopping
        es_cfg = self.tcfg.get("early_stopping", {})
        self.early_stopping = EarlyStopping(
            patience=int(es_cfg.get("patience", 20)),
            min_delta=float(es_cfg.get("min_delta", 0.001)),
            mode="max",
        ) if es_cfg.get("enabled", True) else None

        # Paths
        self.log_dir = Path(cfg.log_dir)
        self.checkpoint_dir = Path(cfg.checkpoint_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))

        # Structured JSON log
        self._json_log_path = self.log_dir / "metrics.jsonl"

        # State
        self.start_epoch: int = 0
        self.best_val_acc: float = 0.0
        self.epoch_log: List[Dict[str, Any]] = []

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def train(self, resume_from: Optional[str] = None) -> Dict[str, Any]:
        """Run the full training loop.

        Args:
            resume_from: Path to a checkpoint to resume from.

        Returns:
            Dict with final best_val_acc and log history.
        """
        if resume_from is not None:
            self._resume(resume_from)

        self._print_banner()

        train_loader = _make_dataloader(
            self.train_dataset,
            n_way=self.tcfg.n_way,
            k_shot=self.tcfg.k_shot,
            n_query=self.tcfg.n_query,
            n_episodes=self.tcfg.episodes_per_epoch,
            balanced=bool(self.tcfg.sampling.get("balanced", True)),
            num_workers=int(self.dcfg.get("num_workers", 4)),
            pin_memory=bool(self.dcfg.get("pin_memory", True)),
            seed=self.cfg.seed,
        )
        val_loader = _make_dataloader(
            self.val_dataset,
            n_way=self.tcfg.n_way,
            k_shot=self.tcfg.k_shot,
            n_query=self.tcfg.n_query,
            n_episodes=self.tcfg.val_episodes,
            balanced=True,
            num_workers=int(self.dcfg.get("num_workers", 4)),
            pin_memory=bool(self.dcfg.get("pin_memory", True)),
            seed=self.cfg.seed + 1,
        )

        epoch_eta = ETA(total=self.tcfg.n_epochs - self.start_epoch)

        for epoch in range(self.start_epoch, self.tcfg.n_epochs):
            # ── Training epoch ──────────────────────────────────────────
            train_metrics = self._run_epoch(train_loader, epoch, training=True)

            # ── Validation ──────────────────────────────────────────────
            val_metrics: Dict[str, float] = {}
            if (epoch + 1) % self.tcfg.val_frequency == 0:
                val_metrics = self._run_epoch(val_loader, epoch, training=False)

            # ── Scheduler step ──────────────────────────────────────────
            val_acc = val_metrics.get("accuracy", 0.0)
            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(val_acc)
                else:
                    self.scheduler.step()

            # ── Track best ──────────────────────────────────────────────
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc

            # ── Epoch summary ────────────────────────────────────────────
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "train_acc": train_metrics["accuracy"],
                "val_loss": val_metrics.get("loss", float("nan")),
                "val_acc": val_acc,
                "lr": self.optimizer.param_groups[0]["lr"],
                "best_val_acc": self.best_val_acc,
                "epoch_time_s": epoch_eta.lap(),
            }
            self.epoch_log.append(epoch_record)
            self._log_epoch(epoch_record, is_best)
            epoch_eta.step()

            # ── Checkpointing ────────────────────────────────────────────
            ckpt_cfg = self.tcfg.checkpoint
            if ckpt_cfg.get("save_last", True):
                self._save("last", epoch, val_acc)
            if is_best and ckpt_cfg.get("save_best", True):
                self._save("best", epoch, val_acc)
            n = int(ckpt_cfg.get("save_every_n_epochs", 0))
            if n > 0 and (epoch + 1) % n == 0:
                self._save(f"epoch_{epoch+1:04d}", epoch, val_acc)

            # ── Early stopping ───────────────────────────────────────────
            if self.early_stopping is not None:
                if self.early_stopping.step(val_acc):
                    logger.info(
                        f"Early stopping triggered after {epoch + 1} epochs "
                        f"(patience={self.early_stopping.patience})."
                    )
                    break

        self.writer.close()
        return {"best_val_acc": self.best_val_acc, "log": self.epoch_log}

    # ─────────────────────────────────────────────────────────────────────
    # Epoch loop
    # ─────────────────────────────────────────────────────────────────────

    def _run_epoch(
        self,
        loader: DataLoader,
        epoch: int,
        training: bool,
    ) -> Dict[str, float]:
        """Run one epoch of episodic training or evaluation.

        Args:
            loader: Episodic DataLoader.
            epoch: Current epoch index (0-based).
            training: If True, backprop is performed.

        Returns:
            Dict with 'loss' and 'accuracy' keys.
        """
        phase = "train" if training else "val"
        self.model.train(training)

        total_loss = 0.0
        total_acc = 0.0
        n_episodes = len(loader)

        episode_eta = ETA(total=n_episodes)
        t_start = time.time()

        for ep_idx, (sup_imgs, sup_labels, qry_imgs, qry_labels) in enumerate(loader):
            sup_imgs = sup_imgs.to(self.device, non_blocking=True)
            sup_labels = sup_labels.to(self.device, non_blocking=True)
            qry_imgs = qry_imgs.to(self.device, non_blocking=True)
            qry_labels = qry_labels.to(self.device, non_blocking=True)

            with torch.set_grad_enabled(training):
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    logits, loss = self.model(
                        sup_imgs, sup_labels, qry_imgs, qry_labels
                    )

            if training:
                self.optimizer.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()

                clip = self.tcfg.get("gradient_clip", None)
                if clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(clip)
                    )

                self.scaler.step(self.optimizer)
                self.scaler.update()

            ep_loss = loss.item()
            ep_acc = _episode_accuracy(logits, qry_labels)

            total_loss += ep_loss
            total_acc += ep_acc
            episode_eta.step()

            # ── Inline episode progress ──────────────────────────────────
            if (ep_idx + 1) % max(1, n_episodes // 10) == 0 or ep_idx == n_episodes - 1:
                elapsed = time.time() - t_start
                avg_loss = total_loss / (ep_idx + 1)
                avg_acc = total_acc / (ep_idx + 1)
                eta_s = episode_eta.remaining_seconds()
                logger.info(
                    f"  [{phase}] ep {ep_idx+1:>4}/{n_episodes}  "
                    f"loss={avg_loss:.4f}  acc={avg_acc:.4f}  "
                    f"elapsed={elapsed:.1f}s  ETA={eta_s:.0f}s"
                )

        avg_loss = total_loss / n_episodes
        avg_acc = total_acc / n_episodes

        # Log to TensorBoard
        self.writer.add_scalar(f"{phase}/loss", avg_loss, epoch)
        self.writer.add_scalar(f"{phase}/accuracy", avg_acc, epoch)

        return {"loss": avg_loss, "accuracy": avg_acc}

    # ─────────────────────────────────────────────────────────────────────
    # Logging
    # ─────────────────────────────────────────────────────────────────────

    def _log_epoch(self, record: Dict[str, Any], is_best: bool) -> None:
        """Print epoch summary and append to JSON log."""
        best_marker = " <-- BEST" if is_best else ""
        logger.info(
            f"Epoch {record['epoch']:>3}/{self.tcfg.n_epochs}  "
            f"train_loss={record['train_loss']:.4f}  train_acc={record['train_acc']:.4f}  "
            f"val_loss={record['val_loss']:.4f}  val_acc={record['val_acc']:.4f}  "
            f"lr={record['lr']:.2e}  "
            f"best={record['best_val_acc']:.4f}{best_marker}"
        )
        with open(self._json_log_path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _print_banner(self) -> None:
        """Print startup banner with config summary and class distribution."""
        line = "-" * 70
        logger.info(line)
        logger.info("  BAMBOO FEW-SHOT LEARNING -- TRAINING START")
        logger.info(line)
        logger.info(f"  Experiment : {self.cfg.experiment_name}")
        logger.info(f"  Seed       : {self.cfg.seed}")
        logger.info(f"  Device     : {self.device}")
        logger.info(f"  Backbone   : {self.cfg.model.backbone}")
        logger.info(f"  Distance   : {self.cfg.model.distance_metric}")
        logger.info(
            f"  Episode    : {self.tcfg.n_way}-way  "
            f"{self.tcfg.k_shot}-shot  {self.tcfg.n_query}-query"
        )
        logger.info(f"  Epochs     : {self.tcfg.n_epochs}")
        logger.info(f"  Eps/epoch  : train={self.tcfg.episodes_per_epoch}  "
                    f"val={self.tcfg.val_episodes}")
        logger.info(f"  LR         : {self.tcfg.optimizer.lr}")
        logger.info(f"  AMP        : {self.use_amp}")
        logger.info(f"  Log dir    : {self.log_dir}")
        logger.info(f"  Ckpt dir   : {self.checkpoint_dir}")
        logger.info(line)

        logger.info("  TRAIN CLASSES")
        dist = self.train_dataset.class_distribution()
        for species, count in sorted(dist.items(), key=lambda x: -x[1]):
            bar = "#" * min(30, count // 4)
            logger.info(f"    {species:<28} {count:>4}  {bar}")
        logger.info(f"  Total train images: {sum(dist.values())}")
        logger.info(f"  Total train classes: {len(dist)}")
        logger.info(line)

        logger.info("  VAL CLASSES")
        vdist = self.val_dataset.class_distribution()
        for species, count in sorted(vdist.items(), key=lambda x: -x[1]):
            logger.info(f"    {species:<28} {count:>4}")
        logger.info(f"  Total val classes: {len(vdist)}")
        logger.info(line)

        # Save resolved config
        config_path = self.log_dir / "resolved_config.yaml"
        with open(config_path, "w") as f:
            f.write(OmegaConf.to_yaml(self.cfg, resolve=True))
        logger.info(f"  Resolved config saved -> {config_path}")
        logger.info(line)

    # ─────────────────────────────────────────────────────────────────────
    # Checkpointing
    # ─────────────────────────────────────────────────────────────────────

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
            extra={
                "val_acc": val_acc,
                "early_stopping": (
                    self.early_stopping.state_dict()
                    if self.early_stopping else None
                ),
            },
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
        if self.early_stopping and state.get("extra", {}).get("early_stopping"):
            self.early_stopping.load_state_dict(state["extra"]["early_stopping"])
        logger.info(
            f"Resumed from {path} -- epoch {self.start_epoch}, "
            f"best_val_acc={self.best_val_acc:.4f}"
        )
