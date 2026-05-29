"""Per-task linear probe classifier for few-shot learning.

Reference: Tian et al., "Rethinking Few-Shot Image Classification: a Good
Embedding Is All You Need?" (ECCV 2020).

For each episode, a small linear classifier is trained on the L2-normalized
support embeddings via cross-entropy. The backbone is always frozen.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearProbeClassifier:
    """Few-shot classifier: frozen backbone → L2 norm → trained linear head.

    A new linear head is created and trained from scratch for every episode.
    The backbone is never updated.

    Args:
        backbone: Frozen feature extractor. forward(x) must return (B, D) tensors.
        device: Torch device.
        n_steps: Gradient steps to train the linear head on the support set.
        lr: Learning rate for the per-episode linear head optimizer.
        weight_decay: L2 regularization for the linear head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        device: torch.device | str,
        n_steps: int = 100,
        lr: float = 0.01,
        weight_decay: float = 1e-3,
    ) -> None:
        self.backbone = backbone
        self.device = torch.device(device)
        self.backbone.to(self.device)
        self.backbone.eval()

        self.n_steps = n_steps
        self.lr = lr
        self.weight_decay = weight_decay

        self._head: nn.Linear | None = None

    # ------------------------------------------------------------------
    # Per-episode interface
    # ------------------------------------------------------------------

    def fit(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
    ) -> None:
        """Train a linear head on the support set embeddings.

        Args:
            support_images: ``(n_support, C, H, W)`` — already flattened.
            support_labels: Episode-local class indices ``(n_support,)``.
        """
        # Extract frozen support embeddings once
        with torch.no_grad():
            sup_emb = self._extract(support_images.to(self.device))  # (n_support, D)

        n_way = int(support_labels.max().item()) + 1
        feat_dim = sup_emb.shape[1]

        self._head = nn.Linear(feat_dim, n_way).to(self.device)
        nn.init.xavier_uniform_(self._head.weight)
        nn.init.zeros_(self._head.bias)

        optimizer = torch.optim.Adam(
            self._head.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        labels = support_labels.to(self.device)
        self._head.train()
        for _ in range(self.n_steps):
            optimizer.zero_grad(set_to_none=True)
            logits = self._head(sup_emb)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

        self._head.eval()

    def predict(self, query_images: torch.Tensor) -> torch.Tensor:
        """Classify query images with the episode-trained linear head.

        Args:
            query_images: ``(n_query, C, H, W)``.

        Returns:
            Logits ``(n_query, n_way)``.

        Raises:
            RuntimeError: If fit() has not been called first.
        """
        if self._head is None:
            raise RuntimeError("Call fit() before predict().")

        with torch.no_grad():
            emb = self._extract(query_images.to(self.device))  # (n_query, D)
            return self._head(emb)

    def predict_aggregated(
        self, query_images: torch.Tensor, n_way: int, n_query: int
    ) -> torch.Tensor:
        """Classify query images after averaging embeddings per class group.

        Groups the n_way * n_query query images into n_way groups of n_query
        images each (ordered by class), averages their embeddings, then applies
        the episode-trained linear head.

        Args:
            query_images: ``(n_way * n_query, C, H, W)`` ordered by class.
            n_way: Number of query classes.
            n_query: Number of query images per class.

        Returns:
            Logits ``(n_way, n_way)`` — one prediction per class group.

        Raises:
            RuntimeError: If fit() has not been called first.
        """
        if self._head is None:
            raise RuntimeError("Call fit() before predict_aggregated().")

        with torch.no_grad():
            emb = self._extract(query_images.to(self.device))  # (n_way * n_query, D)
            emb = emb.view(n_way, n_query, -1).mean(dim=1)    # (n_way, D)
            emb = F.normalize(emb, p=2, dim=1)                 # re-normalize
            return self._head(emb)                              # (n_way, n_way)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract(self, images: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalized embeddings from the frozen backbone."""
        raw = self.backbone(images)
        return F.normalize(raw, p=2, dim=1)
