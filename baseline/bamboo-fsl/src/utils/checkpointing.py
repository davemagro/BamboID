"""Checkpoint save and load utilities.

Stores full training state: model weights, optimizer, scheduler, epoch,
best metric, config, and RNG states for perfect resumability.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim

from src.utils.seeding import get_rng_state, restore_rng_state

logger = logging.getLogger(__name__)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Optional[Any],
    epoch: int,
    best_val_acc: float,
    cfg: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save full training state to a .pt file.

    Args:
        path: Destination path (parent dirs created automatically).
        model: Model whose state_dict is saved.
        optimizer: Optimizer whose state_dict is saved.
        scheduler: LR scheduler (may be None).
        epoch: Last completed epoch index (1-based for readability).
        best_val_acc: Best validation accuracy seen so far.
        cfg: Resolved experiment config (for reference).
        extra: Additional keys to include in the checkpoint dict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    state: Dict[str, Any] = {
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "rng_state": get_rng_state(),
        "cfg": cfg,
    }
    if extra:
        state["extra"] = extra

    torch.save(state, path)
    logger.info(f"Checkpoint saved -> {path}  (epoch={epoch}, best_val_acc={best_val_acc:.4f})")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load training state from a checkpoint file.

    Args:
        path: Path to the .pt checkpoint file.
        model: Model to load weights into.
        optimizer: If provided, optimizer state is restored.
        scheduler: If provided, scheduler state is restored.
        device: Device to map tensors onto.
        strict: Passed to model.load_state_dict().

    Returns:
        The full checkpoint dict (includes 'epoch', 'best_val_acc', 'cfg', etc.).

    Raises:
        FileNotFoundError: If checkpoint file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    state = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(state["model_state_dict"], strict=strict)
    logger.info(
        f"Model weights loaded from {path} "
        f"(epoch={state.get('epoch', '?')}, "
        f"best_val_acc={state.get('best_val_acc', '?')})"
    )

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        logger.debug("Optimizer state restored.")

    if scheduler is not None and state.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(state["scheduler_state_dict"])
        logger.debug("Scheduler state restored.")

    if "rng_state" in state:
        try:
            restore_rng_state(state["rng_state"])
            logger.debug("RNG state restored.")
        except Exception as exc:
            logger.warning(f"Could not restore RNG state: {exc}")

    return state


def load_model_weights_only(
    path: str | Path,
    model: nn.Module,
    device: str | torch.device = "cpu",
    strict: bool = True,
) -> None:
    """Load only model weights from a checkpoint (ignores optimizer/scheduler).

    Useful for inference-only loading.

    Args:
        path: Path to checkpoint file.
        model: Target model.
        device: Device to map tensors onto.
        strict: Passed to model.load_state_dict().
    """
    path = Path(path)
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"], strict=strict)
    logger.info(f"Model weights loaded (inference-only) from {path}")
