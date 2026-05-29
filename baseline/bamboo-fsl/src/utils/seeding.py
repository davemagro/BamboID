"""Global RNG seed control for full reproducibility."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set all RNG seeds for reproducible experiments.

    Covers: Python random, NumPy, PyTorch (CPU + CUDA), and CuDNN flags.

    Args:
        seed: Integer seed value.
        deterministic: When True, sets ``torch.backends.cudnn.deterministic``
            and disables benchmarking. Slightly slower but fully reproducible.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # Multi-GPU safety

    os.environ["PYTHONHASHSEED"] = str(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # PyTorch >= 1.8 deterministic ops flag
        try:
            torch.use_deterministic_algorithms(True)
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        except AttributeError:
            pass  # Older PyTorch

    logger.debug(f"Global seed set to {seed} (deterministic={deterministic}).")


def get_rng_state() -> dict:
    """Capture current RNG state for all sources.

    Returns:
        Dict with keys: python, numpy, torch, cuda (list per GPU).
    """
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict) -> None:
    """Restore RNG state captured by ``get_rng_state``.

    Args:
        state: State dict from ``get_rng_state``.
    """
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
