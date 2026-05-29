"""SimpleShot nearest-neighbor classifier for few-shot learning.

Reference: Wang et al., "SimpleShot: Revisiting Nearest-Neighbor Classification
for Few-Shot Learning" (2019).

Feature pipeline per image:
    raw = backbone(x)           # raw (non-normalized) backbone features
    centered = raw - center     # subtract mean of all base-class raw features
    f = L2_normalize(centered)  # unit vector used for NN

The classifier is stateless between tasks (no gradient updates). fit() computes
per-class prototypes from the support set; predict() does nearest-neighbor.

IMPORTANT: backbone passed to this class must return RAW (non-L2-normalized)
feature vectors. Pass embedding_net.backbone, not the EmbeddingNet itself.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleShotClassifier:
    """Few-shot nearest-neighbor classifier using pretrained backbone embeddings.

    Protocol:
        1. (Optional, once) Call compute_center_from_dataset() or set_center()
           to enable feature centering.
        2. For each episode: call fit() on support images, then predict() on queries.

    Args:
        backbone: Frozen feature extractor returning RAW (non-normalized) features.
                  Pass embedding_net.backbone, not EmbeddingNet directly.
        device: Torch device.
    """

    def __init__(self, backbone: nn.Module, device: torch.device | str) -> None:
        self.backbone = backbone
        self.device = torch.device(device)
        self.backbone.to(self.device)
        self.backbone.eval()

        self._center: Optional[torch.Tensor] = None  # (D,) mean of raw training features
        self._prototypes: Optional[torch.Tensor] = None  # (n_way, D) L2-normalized

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def set_center(self, center: torch.Tensor) -> None:
        """Store the mean raw feature vector of all base-class training images.

        Args:
            center: Mean of raw (non-normalized) backbone features ``(D,)``.
        """
        self._center = center.to(self.device)

    def compute_center_from_dataset(
        self, dataset, batch_size: int = 64, num_workers: int = 0
    ) -> torch.Tensor:
        """Compute and store the centering vector from a base-class dataset.

        Extracts RAW backbone features (no L2 normalization) from all images
        and accumulates their sum on-device, then averages. Following the
        SimpleShot paper exactly.

        Args:
            dataset: Dataset yielding (image_tensor, label) pairs.
            batch_size: Batch size for extraction.
            num_workers: DataLoader worker count (caller sizes per the
                num_workers / MAX_JOBS sizing rule).

        Returns:
            Centering vector ``(D,)`` on CPU (also stored internally via set_center).
        """
        from torch.utils.data import DataLoader

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        )

        running_sum: Optional[torch.Tensor] = None
        n_total = 0
        with torch.no_grad():
            for images, _ in loader:
                raw = self.backbone(images.to(self.device))  # raw, not normalized
                batch_sum = raw.sum(dim=0)
                if running_sum is None:
                    running_sum = batch_sum
                else:
                    running_sum = running_sum + batch_sum
                n_total += raw.shape[0]

        if running_sum is None or n_total == 0:
            raise RuntimeError("compute_center_from_dataset: dataset produced 0 samples.")

        center = (running_sum / n_total).cpu()
        self.set_center(center)
        return center

    # ------------------------------------------------------------------
    # Per-episode interface
    # ------------------------------------------------------------------

    def fit(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
    ) -> None:
        """Compute class prototypes from support images.

        Extracts embeddings via _extract (center → normalize), then averages
        per class. The mean of unit vectors is re-normalized to unit length.

        Args:
            support_images: ``(n_support, C, H, W)`` — already flattened from
                the (n_way, k_shot, ...) episode layout.
            support_labels: Episode-local class indices ``(n_support,)``.
        """
        with torch.no_grad():
            emb = self._extract(support_images.to(self.device))  # (n_support, D)

        classes = support_labels.unique(sorted=True)
        prototypes = torch.stack(
            [emb[support_labels == c].mean(dim=0) for c in classes]
        )  # (n_way, D) — mean of unit vectors, not necessarily unit length
        self._prototypes = F.normalize(prototypes, p=2, dim=1)

    def predict(self, query_images: torch.Tensor) -> torch.Tensor:
        """Classify query images via nearest-neighbor to stored prototypes.

        Args:
            query_images: ``(n_query, C, H, W)``.

        Returns:
            Logits ``(n_query, n_way)`` — negative squared Euclidean distances.
                On L2-normalized vectors: ||q-p||^2 = 2 - 2*(q·p).

        Raises:
            RuntimeError: If fit() has not been called first.
        """
        if self._prototypes is None:
            raise RuntimeError("Call fit() before predict().")

        with torch.no_grad():
            emb = self._extract(query_images.to(self.device))  # (n_query, D)

        # Both emb and prototypes are L2-normalized, so ||q-p||^2 = 2(1 - q·p)
        logits = -(2 - 2 * (emb @ self._prototypes.t()))  # (n_query, n_way)
        return logits

    def predict_aggregated(
        self, query_images: torch.Tensor, n_way: int, n_query: int
    ) -> torch.Tensor:
        """Classify query images after averaging embeddings per class group.

        Groups the n_way * n_query query images into n_way groups of n_query
        images each (ordered by class), averages their embeddings, then does
        nearest-neighbor against the support prototypes.

        Args:
            query_images: ``(n_way * n_query, C, H, W)`` ordered by class.
            n_way: Number of query classes.
            n_query: Number of query images per class.

        Returns:
            Logits ``(n_way, n_way)`` — one prediction per class group.

        Raises:
            RuntimeError: If fit() has not been called first.
        """
        if self._prototypes is None:
            raise RuntimeError("Call fit() before predict_aggregated().")

        with torch.no_grad():
            emb = self._extract(query_images.to(self.device))  # (n_way * n_query, D)

        emb = emb.view(n_way, n_query, -1).mean(dim=1)  # (n_way, D)
        emb = F.normalize(emb, p=2, dim=1)              # re-normalize after averaging
        logits = -(2 - 2 * (emb @ self._prototypes.t()))  # (n_way, n_way)
        return logits

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract(self, images: torch.Tensor) -> torch.Tensor:
        """Raw → center → L2-normalize pipeline for one batch."""
        raw = self.backbone(images)
        if self._center is not None:
            raw = raw - self._center
        return F.normalize(raw, p=2, dim=1)
