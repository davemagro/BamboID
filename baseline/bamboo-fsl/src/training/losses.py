"""Loss functions for episodic few-shot training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypicalLoss(nn.Module):
    """Cross-entropy over negative distances to prototypes.

    This is the standard prototypical loss from Snell et al. (2017).
    The loss is identical to ``F.cross_entropy(-distances, query_labels)``.

    Args:
        label_smoothing: Label smoothing factor in [0, 1). 0 disables it.
    """

    def __init__(self, label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> torch.Tensor:
        """Compute prototypical loss.

        Args:
            logits: ``(N, C)`` tensor of negative distances (raw logits).
            query_labels: ``(N,)`` episode-local class indices.

        Returns:
            Scalar loss.
        """
        return F.cross_entropy(
            logits,
            query_labels,
            label_smoothing=self.label_smoothing,
        )


class TripletPrototypicalLoss(nn.Module):
    """Combines prototypical loss with an auxiliary triplet margin loss.

    The triplet term encourages query embeddings to be closer to their
    correct prototype than any other prototype by at least ``margin``.

    Args:
        margin: Triplet loss margin.
        triplet_weight: Weight applied to the triplet term.
        label_smoothing: Label smoothing for the cross-entropy term.
    """

    def __init__(
        self,
        margin: float = 1.0,
        triplet_weight: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.triplet_weight = triplet_weight
        self.ce_loss = PrototypicalLoss(label_smoothing)
        self.triplet_loss = nn.TripletMarginLoss(margin=margin, reduction="mean")

    def forward(
        self,
        logits: torch.Tensor,
        query_labels: torch.Tensor,
        query_embeddings: torch.Tensor,
        prototypes: torch.Tensor,
    ) -> torch.Tensor:
        """Compute combined prototypical + triplet loss.

        Args:
            logits: ``(N, C)`` negative-distance logits.
            query_labels: ``(N,)`` episode-local class labels.
            query_embeddings: ``(N, D)`` query feature vectors.
            prototypes: ``(C, D)`` class prototypes.

        Returns:
            Combined scalar loss.
        """
        ce = self.ce_loss(logits, query_labels)

        # Build triplet: anchor=query, positive=correct prototype, negative=hardest
        anchors = query_embeddings                           # (N, D)
        positives = prototypes[query_labels]                 # (N, D)

        # Hard negative: closest wrong prototype per query
        distances = -logits  # restore positive distances
        # Mask out correct class so we find the hardest wrong class
        mask = torch.full_like(distances, float("inf"))
        for i in range(len(query_labels)):
            mask[i] = distances[i].clone()
            mask[i, query_labels[i]] = float("inf")
        hard_neg_idx = mask.argmin(dim=1)                    # (N,)
        negatives = prototypes[hard_neg_idx]                 # (N, D)

        triplet = self.triplet_loss(anchors, positives, negatives)
        return ce + self.triplet_weight * triplet
