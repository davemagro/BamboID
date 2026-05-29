"""Prototypical Network for few-shot bamboo species identification.

Reference: Snell et al., "Prototypical Networks for Few-shot Learning" (NeurIPS 2017).

The network computes per-class prototype embeddings (mean of support embeddings),
then classifies query images by their distance to each prototype.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbone import EmbeddingNet
from src.models.distance_metrics import DistanceFn, euclidean_distance


class PrototypicalNetwork(nn.Module):
    """Few-shot classifier based on prototype embeddings.

    Combines an EmbeddingNet backbone with a pluggable distance function
    and exposes a clean episodic forward API.

    Args:
        embedding_net: Trained or pre-trained embedding network.
        distance_fn: Callable ``(queries, prototypes) → (N, C)`` distances.
            Defaults to squared Euclidean distance.

    Example::

        model = PrototypicalNetwork(EmbeddingNet())
        logits, loss = model(support_imgs, support_labels, query_imgs, query_labels)
    """

    def __init__(
        self,
        embedding_net: EmbeddingNet,
        distance_fn: Optional[DistanceFn] = None,
    ) -> None:
        super().__init__()
        self.embedding_net = embedding_net
        self.distance_fn: DistanceFn = distance_fn or euclidean_distance

        # Register learned metric as a submodule if it is an nn.Module
        if isinstance(self.distance_fn, nn.Module):
            self.add_module("distance_metric", self.distance_fn)

    # ------------------------------------------------------------------
    # Core episodic forward
    # ------------------------------------------------------------------

    def forward(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
        query_images: torch.Tensor,
        query_labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run one few-shot episode.

        Args:
            support_images: ``(n_way, k_shot, C, H, W)`` or ``(n_support, C, H, W)``.
            support_labels: Episode-local labels ``(n_way, k_shot)`` or ``(n_support,)``.
            query_images: ``(n_queries, C, H, W)``.
            query_labels: Episode-local labels ``(n_queries,)``. When provided,
                cross-entropy loss is computed and returned.

        Returns:
            Tuple of:
                logits: ``(n_queries, n_way)`` — negative distances as logits.
                loss: Scalar cross-entropy loss, or ``None`` if query_labels
                    were not provided.
        """
        # Flatten support images if 5-D (n_way, k_shot, C, H, W)
        if support_images.dim() == 5:
            n_way, k_shot = support_images.shape[:2]
            support_images = support_images.reshape(n_way * k_shot, *support_images.shape[2:])
            support_labels = support_labels.reshape(-1)

        support_embeddings = self.embedding_net(support_images)   # (n_support, D)
        query_embeddings = self.embedding_net(query_images)       # (n_query, D)

        prototypes = self._compute_prototypes(support_embeddings, support_labels)  # (C, D)

        distances = self.distance_fn(query_embeddings, prototypes)  # (n_query, C)
        logits = -distances  # Higher logit = closer = more likely

        loss = None
        if query_labels is not None:
            loss = F.cross_entropy(logits, query_labels)

        return logits, loss

    # ------------------------------------------------------------------
    # Prototype helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_prototypes(
        embeddings: torch.Tensor, labels: torch.Tensor
    ) -> torch.Tensor:
        """Mean-aggregate support embeddings into class prototypes.

        Args:
            embeddings: Support embeddings ``(n_support, D)``.
            labels: Episode-local class indices ``(n_support,)``.

        Returns:
            Prototype tensor ``(n_classes, D)`` sorted by class index.
        """
        classes = labels.unique(sorted=True)
        prototypes = torch.stack(
            [embeddings[labels == c].mean(dim=0) for c in classes]
        )
        return prototypes

    def compute_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a batch of images to embeddings (no gradient by default).

        Args:
            images: ``(B, C, H, W)`` image tensor.

        Returns:
            ``(B, D)`` embedding tensor.
        """
        return self.embedding_net(images)

    def predict(
        self,
        query_images: torch.Tensor,
        prototypes: torch.Tensor,
        return_probabilities: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Classify query images against precomputed prototypes.

        Args:
            query_images: ``(N, C, H, W)`` images.
            prototypes: ``(n_classes, D)`` prototype embeddings.
            return_probabilities: If True, also return softmax probabilities.

        Returns:
            Tuple of (predictions, probabilities) where predictions are
            class indices ``(N,)`` and probabilities are ``(N, n_classes)``.
        """
        query_embeddings = self.embedding_net(query_images)
        distances = self.distance_fn(query_embeddings, prototypes)
        logits = -distances
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        return preds, probs

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return all parameters that require gradients."""
        return [p for p in self.parameters() if p.requires_grad]

    def __repr__(self) -> str:
        return (
            f"PrototypicalNetwork(\n"
            f"  embedding_net={self.embedding_net},\n"
            f"  distance_fn={self.distance_fn.__class__.__name__}\n"
            f")"
        )
