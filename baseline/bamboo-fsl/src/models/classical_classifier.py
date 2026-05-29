"""Classical (non-episodic) classifier for bamboo species identification.

Wraps an EmbeddingNet backbone with a linear classification head for standard
cross-entropy training over all base classes. The encode() method exposes the
L2-normalized embeddings for downstream FSL evaluation.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from src.models.backbone import EmbeddingNet


class ClassicalClassifier(nn.Module):
    """EmbeddingNet + linear head for standard cross-entropy classification.

    Args:
        embedding_net: Backbone + projection that outputs L2-normalized embeddings.
        n_classes: Number of base training classes.
    """

    def __init__(self, embedding_net: EmbeddingNet, n_classes: int) -> None:
        super().__init__()
        self.embedding_net = embedding_net
        self.classifier = nn.Linear(embedding_net.embedding_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits over base classes.

        Args:
            x: Image batch ``(B, C, H, W)``.

        Returns:
            Logits ``(B, n_classes)``.
        """
        return self.classifier(self.embedding_net(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return L2-normalized embeddings (no classification head).

        Used during FSL validation: compute prototypes and nearest-neighbor
        classify on novel (val) classes without the base-class head.

        Args:
            x: Image batch ``(B, C, H, W)``.

        Returns:
            Embeddings ``(B, embedding_dim)``, L2-normalized.
        """
        return self.embedding_net(x)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_count(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def __repr__(self) -> str:
        counts = self.parameter_count()
        return (
            f"ClassicalClassifier("
            f"embedding_net={self.embedding_net.backbone_name}, "
            f"embedding_dim={self.embedding_net.embedding_dim}, "
            f"n_classes={self.classifier.out_features}, "
            f"params={counts['total']:,}, trainable={counts['trainable']:,})"
        )
