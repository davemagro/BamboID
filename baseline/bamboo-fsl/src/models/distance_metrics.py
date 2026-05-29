"""Pluggable distance functions for prototype classification.

All functions implement the same signature::

    fn(queries, prototypes) -> distances  # shape (n_queries, n_classes)

Lower distance = higher similarity (used with argmin for prediction).
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# Type alias for distance callables
DistanceFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def euclidean_distance(
    queries: torch.Tensor, prototypes: torch.Tensor
) -> torch.Tensor:
    """Squared Euclidean distance between each query and each prototype.

    Args:
        queries: Query embeddings of shape ``(N, D)``.
        prototypes: Class prototypes of shape ``(C, D)``.

    Returns:
        Distance matrix of shape ``(N, C)``.
    """
    # Efficient expansion: ||q - p||^2 = ||q||^2 + ||p||^2 - 2 q·p
    q_sq = (queries ** 2).sum(dim=1, keepdim=True)   # (N, 1)
    p_sq = (prototypes ** 2).sum(dim=1).unsqueeze(0)  # (1, C)
    qp = queries @ prototypes.t()                      # (N, C)
    return (q_sq + p_sq - 2 * qp).clamp(min=0)


def cosine_distance(
    queries: torch.Tensor, prototypes: torch.Tensor
) -> torch.Tensor:
    """Cosine distance (1 - cosine_similarity).

    Args:
        queries: Query embeddings of shape ``(N, D)``.
        prototypes: Class prototypes of shape ``(C, D)``.

    Returns:
        Distance matrix of shape ``(N, C)``.
    """
    q_norm = F.normalize(queries, p=2, dim=1)
    p_norm = F.normalize(prototypes, p=2, dim=1)
    cosine_sim = q_norm @ p_norm.t()  # (N, C)
    return 1.0 - cosine_sim


def mahalanobis_distance(
    queries: torch.Tensor,
    prototypes: torch.Tensor,
    covariance_inv: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mahalanobis distance between each query and each prototype.

    When ``covariance_inv`` is None, falls back to Euclidean distance
    (identity covariance matrix). Covariance is expected to be computed
    across the support set embeddings within each episode.

    Args:
        queries: Query embeddings of shape ``(N, D)``.
        prototypes: Class prototypes of shape ``(C, D)``.
        covariance_inv: Inverse covariance matrix of shape ``(D, D)``.

    Returns:
        Distance matrix of shape ``(N, C)``.
    """
    if covariance_inv is None:
        return euclidean_distance(queries, prototypes)

    N, D = queries.shape
    C = prototypes.shape[0]

    diff = queries.unsqueeze(1) - prototypes.unsqueeze(0)  # (N, C, D)
    # (N, C, D) @ (D, D) → (N, C, D); then element-wise with diff → (N, C)
    transformed = diff @ covariance_inv                    # (N, C, D)
    dist = (transformed * diff).sum(dim=-1)                # (N, C)
    return dist.clamp(min=0)


class LearnedMetric(nn.Module):
    """Small MLP that learns a distance function from concatenated embeddings.

    The network takes ``[query, prototype, |query - prototype|, query * prototype]``
    as input and outputs a scalar distance. Lower output = closer.

    Args:
        embedding_dim: Dimensionality of query/prototype embeddings.
        hidden_dim: Hidden layer width in the MLP.
        n_layers: Number of hidden layers.
    """

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        input_dim = embedding_dim * 4  # concat, diff, element-wise product, original

        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True)]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self, queries: torch.Tensor, prototypes: torch.Tensor
    ) -> torch.Tensor:
        """Compute learned distances.

        Args:
            queries: ``(N, D)``
            prototypes: ``(C, D)``

        Returns:
            Distance matrix ``(N, C)``.
        """
        N, D = queries.shape
        C = prototypes.shape[0]

        q_exp = queries.unsqueeze(1).expand(N, C, D)       # (N, C, D)
        p_exp = prototypes.unsqueeze(0).expand(N, C, D)    # (N, C, D)

        diff = q_exp - p_exp
        prod = q_exp * p_exp
        combined = torch.cat([q_exp, p_exp, diff, prod], dim=-1)  # (N, C, 4D)

        flat = combined.view(N * C, -1)
        dist = self.mlp(flat).view(N, C)
        return dist


def get_distance_fn(
    metric: str,
    embedding_dim: Optional[int] = None,
    hidden_dim: int = 256,
    n_layers: int = 2,
) -> DistanceFn | LearnedMetric:
    """Return the distance function (or module) for a given metric name.

    Args:
        metric: One of ``'euclidean'``, ``'cosine'``, ``'mahalanobis'``,
            ``'learned'``.
        embedding_dim: Required when ``metric='learned'``.
        hidden_dim: LearnedMetric hidden width.
        n_layers: LearnedMetric depth.

    Returns:
        Callable matching the ``DistanceFn`` signature. For ``'learned'``,
        returns a ``LearnedMetric`` nn.Module (which is also callable).

    Raises:
        ValueError: Unknown metric or missing embedding_dim for 'learned'.
    """
    if metric == "euclidean":
        return euclidean_distance
    elif metric == "cosine":
        return cosine_distance
    elif metric == "mahalanobis":
        return mahalanobis_distance
    elif metric == "learned":
        if embedding_dim is None:
            raise ValueError("embedding_dim must be provided for 'learned' metric.")
        return LearnedMetric(embedding_dim, hidden_dim=hidden_dim, n_layers=n_layers)
    else:
        supported = ["euclidean", "cosine", "mahalanobis", "learned"]
        raise ValueError(f"Unknown metric '{metric}'. Supported: {supported}")
