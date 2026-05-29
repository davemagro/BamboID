"""Visualization utilities: t-SNE/PCA embeddings, confusion matrix, training curves."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/Pi environments

import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import torch

logger = logging.getLogger(__name__)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str | Path,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    figsize: Tuple[int, int] = (12, 10),
) -> None:
    """Plot and save a confusion matrix as PNG.

    Args:
        cm: Square confusion matrix of shape ``(C, C)``.
        class_names: List of class name strings (length C).
        save_path: Destination PNG file path.
        title: Figure title.
        normalize: If True, normalize rows to sum to 1.
        figsize: Matplotlib figure size in inches.
    """
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True).astype(float)
        cm_plot = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)
        fmt = ".2f"
    else:
        cm_plot = cm.astype(float)
        fmt = "d"

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_plot, interpolation="nearest", cmap="Blues", vmin=0, vmax=1 if normalize else None)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = cm_plot.max() / 2.0
    for i in range(cm_plot.shape[0]):
        for j in range(cm_plot.shape[1]):
            val = cm_plot[i, j]
            text = f"{val:.2f}" if normalize else f"{int(val)}"
            ax.text(
                j, i, text,
                ha="center", va="center",
                color="white" if val > thresh else "black",
                fontsize=7,
            )

    ax.set_title(title, fontsize=13, pad=15)
    ax.set_ylabel("True label", fontsize=11)
    ax.set_xlabel("Predicted label", fontsize=11)
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Confusion matrix saved -> {save_path}")


def plot_embedding_projection(
    embeddings: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    save_path: str | Path,
    method: str = "tsne",
    title: str = "Embedding Space",
    figsize: Tuple[int, int] = (12, 10),
    perplexity: float = 30.0,
    seed: int = 42,
) -> None:
    """Project high-dimensional embeddings to 2D and save as PNG.

    Args:
        embeddings: ``(N, D)`` float array of embeddings.
        labels: ``(N,)`` integer class indices.
        class_names: Mapping from label index to name string.
        save_path: Destination PNG path.
        method: ``'tsne'`` or ``'pca'``.
        title: Figure title.
        figsize: Figure size in inches.
        perplexity: t-SNE perplexity (ignored for PCA).
        seed: Random state for t-SNE/PCA.
    """
    method = method.lower()

    if method == "tsne":
        try:
            from sklearn.manifold import TSNE
        except ImportError:
            logger.error("scikit-learn is required for t-SNE. Run: pip install scikit-learn")
            return
        projector = TSNE(n_components=2, perplexity=perplexity, random_state=seed, n_iter=1000)
        projected = projector.fit_transform(embeddings)
    elif method == "pca":
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            logger.error("scikit-learn is required for PCA.")
            return
        projector = PCA(n_components=2, random_state=seed)
        projected = projector.fit_transform(embeddings)
    else:
        raise ValueError(f"Unknown projection method '{method}'. Use 'tsne' or 'pca'.")

    n_classes = len(class_names)
    colors = cm.tab20(np.linspace(0, 1, n_classes))

    fig, ax = plt.subplots(figsize=figsize)
    for cls_idx, cls_name in enumerate(class_names):
        mask = labels == cls_idx
        if mask.sum() == 0:
            continue
        ax.scatter(
            projected[mask, 0],
            projected[mask, 1],
            c=[colors[cls_idx]],
            label=cls_name,
            alpha=0.7,
            s=30,
            edgecolors="none",
        )

    ax.legend(
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        fontsize=8,
        markerscale=1.5,
    )
    ax.set_title(f"{title} ({method.upper()})", fontsize=13)
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Embedding projection ({method}) saved -> {save_path}")


def plot_training_curves(
    log_path: str | Path,
    save_path: str | Path,
    figsize: Tuple[int, int] = (14, 5),
) -> None:
    """Read a JSONL training log and plot loss/accuracy curves.

    Args:
        log_path: Path to the ``metrics.jsonl`` log file.
        save_path: Destination PNG path.
        figsize: Figure size in inches.
    """
    import json

    log_path = Path(log_path)
    if not log_path.exists():
        logger.warning(f"Log file not found: {log_path}")
        return

    records = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        logger.warning("Log file is empty -- no curves to plot.")
        return

    epochs = [r["epoch"] for r in records]
    train_loss = [r.get("train_loss", float("nan")) for r in records]
    val_loss = [r.get("val_loss", float("nan")) for r in records]
    train_acc = [r.get("train_acc", float("nan")) for r in records]
    val_acc = [r.get("val_acc", float("nan")) for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    ax1.plot(epochs, train_loss, label="Train loss", color="#2196F3")
    ax1.plot(epochs, val_loss, label="Val loss", color="#F44336", linestyle="--")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Episode Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, label="Train acc", color="#4CAF50")
    ax2.plot(epochs, val_acc, label="Val acc", color="#FF9800", linestyle="--")
    best_epoch = max(records, key=lambda r: r.get("val_acc", 0))
    ax2.axvline(x=best_epoch["epoch"], color="gray", linestyle=":", alpha=0.7, label="Best epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Episode Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Training Progress", fontsize=13, y=1.01)
    plt.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Training curves saved -> {save_path}")


def extract_embeddings(
    model,
    dataset,
    device: torch.device,
    max_samples: int = 2000,
    num_workers: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract embeddings from a dataset using the model's embedding net.

    Args:
        model: PrototypicalNetwork (uses model.embedding_net).
        dataset: FewShotDataset.
        device: Torch device.
        max_samples: Maximum total samples to embed (for speed).
        num_workers: DataLoader workers.

    Returns:
        Tuple of (embeddings array (N, D), labels array (N,)).
    """
    from torch.utils.data import DataLoader, Subset
    import random

    if len(dataset) > max_samples:
        indices = random.sample(range(len(dataset)), max_samples)
        dataset = Subset(dataset, indices)

    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=num_workers)

    model.eval()
    all_embeds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            embs = model.embedding_net(imgs).cpu().numpy()
            all_embeds.append(embs)
            all_labels.append(labels.numpy())

    return np.concatenate(all_embeds, axis=0), np.concatenate(all_labels, axis=0)
