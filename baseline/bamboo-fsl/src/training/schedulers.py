"""Learning rate scheduler factory."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.optim as optim
from omegaconf import DictConfig


def build_optimizer(
    parameters,
    cfg: DictConfig,
) -> optim.Optimizer:
    """Instantiate optimizer from config.

    Args:
        parameters: Model parameters (or param groups) to optimize.
        cfg: Optimizer config with keys: name, lr, weight_decay, etc.

    Returns:
        Configured optimizer.

    Raises:
        ValueError: Unknown optimizer name.
    """
    name = cfg.name.lower()
    lr = float(cfg.lr)
    wd = float(cfg.get("weight_decay", 0.0))

    if name == "adam":
        betas = tuple(cfg.get("betas", [0.9, 0.999]))
        return optim.Adam(parameters, lr=lr, weight_decay=wd, betas=betas)
    elif name == "adamw":
        betas = tuple(cfg.get("betas", [0.9, 0.999]))
        return optim.AdamW(parameters, lr=lr, weight_decay=wd, betas=betas)
    elif name == "sgd":
        momentum = float(cfg.get("momentum", 0.9))
        return optim.SGD(
            parameters, lr=lr, weight_decay=wd, momentum=momentum, nesterov=True
        )
    else:
        raise ValueError(f"Unknown optimizer '{name}'. Choose: adam, adamw, sgd.")


def build_scheduler(
    optimizer: optim.Optimizer,
    cfg: DictConfig,
    n_epochs: Optional[int] = None,
) -> Optional[optim.lr_scheduler._LRScheduler]:
    """Instantiate learning rate scheduler from config.

    Args:
        optimizer: The optimizer to schedule.
        cfg: Scheduler config with key ``name``. Other keys depend on scheduler.
        n_epochs: Total training epochs (used by cosine annealing).

    Returns:
        Configured scheduler, or ``None`` if ``cfg.name == 'none'``.

    Raises:
        ValueError: Unknown scheduler name.
    """
    name = cfg.name.lower()

    if name == "none":
        return None
    elif name == "step":
        return optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(cfg.step_size),
            gamma=float(cfg.gamma),
        )
    elif name == "cosine":
        t_max = n_epochs or int(cfg.get("T_max", 100))
        return optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(cfg.get("min_lr", 1e-6)),
        )
    elif name == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",  # monitoring accuracy
            patience=int(cfg.patience),
            factor=float(cfg.factor),
            min_lr=float(cfg.get("min_lr", 1e-6)),
        )
    elif name == "warmup_cosine":
        # Linear warmup then cosine decay
        warmup_epochs = int(cfg.get("warmup_epochs", 5))
        t_max = n_epochs or int(cfg.get("T_max", 100))

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            progress = (epoch - warmup_epochs) / max(1, t_max - warmup_epochs)
            import math
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    else:
        raise ValueError(
            f"Unknown scheduler '{name}'. Choose: none, step, cosine, plateau, warmup_cosine."
        )


class EarlyStopping:
    """Stops training when a monitored metric stops improving.

    Args:
        patience: Epochs to wait without improvement before stopping.
        min_delta: Minimum change to count as an improvement.
        mode: 'max' if higher metric is better, 'min' otherwise.
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 0.001,
        mode: str = "max",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode

        self.best_value: Optional[float] = None
        self.counter: int = 0
        self.should_stop: bool = False

    def step(self, value: float) -> bool:
        """Update state with a new metric value.

        Args:
            value: Current epoch metric value.

        Returns:
            True if training should stop now.
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "max":
            improved = value > self.best_value + self.min_delta
        else:
            improved = value < self.best_value - self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1

        if self.counter >= self.patience:
            self.should_stop = True

        return self.should_stop

    def state_dict(self) -> Dict[str, Any]:
        return {
            "best_value": self.best_value,
            "counter": self.counter,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_value = state["best_value"]
        self.counter = state["counter"]
        self.should_stop = state["should_stop"]
