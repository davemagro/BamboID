"""Prototype registry for runtime species registration.

Stores class prototype embeddings that survive across inference calls.
Supports adding novel species post-deployment without retraining.

This is the backbone of the user-facing novel species registration workflow.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


@dataclass
class SpeciesEntry:
    """Registry entry for one species.

    Attributes:
        name: Human-readable species name.
        label_idx: Integer label used during training (None for novel species).
        prototype: Mean embedding vector as a list (for JSON serialization).
        n_support: Number of support images used to compute this prototype.
        is_novel: True if registered post-deployment by an end user.
        notes: Optional free-text notes about this entry.
    """

    name: str
    label_idx: Optional[int]
    prototype: List[float]
    n_support: int
    is_novel: bool = False
    notes: str = ""


class PrototypeRegistry:
    """In-memory registry of species prototype embeddings.

    Supports:
    - Adding pre-trained species prototypes from a checkpoint.
    - Registering novel species from support images at runtime.
    - Removing species.
    - Persisting / loading from JSON for offline backup.
    - Classifying a query embedding against all registered species.

    Args:
        embedding_dim: Dimensionality of all prototype vectors.
        device: Torch device for prototype tensors.

    Example::

        registry = PrototypeRegistry(embedding_dim=512)
        registry.add_pretrained("bangto", label_idx=0, prototype_tensor)
        registry.register_novel("new-species", support_embeddings)
        pred, conf = registry.classify(query_embedding)
    """

    def __init__(
        self,
        embedding_dim: int,
        device: str | torch.device = "cpu",
    ) -> None:
        self.embedding_dim = embedding_dim
        self.device = torch.device(device)
        self._entries: Dict[str, SpeciesEntry] = {}

    # ------------------------------------------------------------------
    # Adding / removing species
    # ------------------------------------------------------------------

    def add_pretrained(
        self,
        name: str,
        label_idx: int,
        prototype: torch.Tensor,
        n_support: int = 0,
        notes: str = "",
    ) -> None:
        """Register a species with a prototype from a trained checkpoint.

        Args:
            name: Species name.
            label_idx: Training label index.
            prototype: ``(D,)`` embedding tensor.
            n_support: Number of support images (informational).
            notes: Optional annotation.
        """
        if prototype.shape != (self.embedding_dim,):
            raise ValueError(
                f"Expected prototype shape ({self.embedding_dim},), "
                f"got {tuple(prototype.shape)}."
            )
        proto_norm = F.normalize(prototype.float().to(self.device), p=2, dim=0)
        self._entries[name] = SpeciesEntry(
            name=name,
            label_idx=label_idx,
            prototype=proto_norm.tolist(),
            n_support=n_support,
            is_novel=False,
            notes=notes,
        )
        logger.debug(f"Registered pre-trained species '{name}' (label={label_idx}).")

    def register_novel(
        self,
        name: str,
        support_embeddings: torch.Tensor,
        notes: str = "",
    ) -> torch.Tensor:
        """Register a novel species from support embeddings.

        Computes the mean of provided embeddings as the prototype.
        Assigns a new label index (max existing + 1).

        Args:
            name: Species name for the new class.
            support_embeddings: ``(K, D)`` embedding tensor from K support images.
            notes: Optional annotation.

        Returns:
            The computed prototype tensor ``(D,)``.

        Raises:
            ValueError: If ``name`` already exists in the registry.
        """
        if name in self._entries:
            raise ValueError(
                f"Species '{name}' already exists. "
                "Use update_novel() to add more support images."
            )
        if support_embeddings.dim() != 2 or support_embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected support_embeddings shape (K, {self.embedding_dim}), "
                f"got {tuple(support_embeddings.shape)}."
            )

        prototype = support_embeddings.float().to(self.device).mean(dim=0)
        prototype = F.normalize(prototype, p=2, dim=0)

        next_label = max(
            (e.label_idx for e in self._entries.values() if e.label_idx is not None),
            default=-1,
        ) + 1

        self._entries[name] = SpeciesEntry(
            name=name,
            label_idx=next_label,
            prototype=prototype.tolist(),
            n_support=len(support_embeddings),
            is_novel=True,
            notes=notes,
        )
        logger.info(
            f"Registered novel species '{name}' "
            f"(label={next_label}, n_support={len(support_embeddings)})."
        )
        return prototype

    def update_novel(
        self,
        name: str,
        additional_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """Incrementally update a novel species prototype with new support images.

        Uses a running mean to incorporate new embeddings without storing all
        previous embeddings.

        Args:
            name: Existing novel species name.
            additional_embeddings: ``(K, D)`` new support embeddings.

        Returns:
            Updated prototype tensor ``(D,)``.

        Raises:
            KeyError: If ``name`` is not in the registry.
            ValueError: If the species is not novel (pre-trained prototypes
                should not be updated this way).
        """
        if name not in self._entries:
            raise KeyError(f"Species '{name}' not found. Use register_novel() first.")
        entry = self._entries[name]
        if not entry.is_novel:
            raise ValueError(
                f"Species '{name}' is a pre-trained species. "
                "Its prototype should not be overwritten at runtime."
            )

        old_proto = torch.tensor(entry.prototype, device=self.device)
        new_embeds = additional_embeddings.float().to(self.device)
        n_old = entry.n_support
        n_new = len(new_embeds)

        # Running mean update
        new_proto = (old_proto * n_old + new_embeds.sum(dim=0)) / (n_old + n_new)
        new_proto = F.normalize(new_proto, p=2, dim=0)

        entry.prototype = new_proto.tolist()
        entry.n_support = n_old + n_new
        logger.info(
            f"Updated novel species '{name}' prototype "
            f"(total support: {entry.n_support})."
        )
        return new_proto

    def remove(self, name: str) -> None:
        """Remove a species from the registry.

        Args:
            name: Species name to remove.

        Raises:
            KeyError: If the species is not found.
        """
        if name not in self._entries:
            raise KeyError(f"Species '{name}' not found in registry.")
        del self._entries[name]
        logger.info(f"Removed species '{name}' from registry.")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def classify(
        self,
        query_embedding: torch.Tensor,
        confidence_threshold: float = 0.0,
        top_k: int = 1,
    ) -> Tuple[List[str], torch.Tensor]:
        """Classify a single query embedding against all registered species.

        Args:
            query_embedding: ``(D,)`` embedding tensor.
            confidence_threshold: Minimum softmax probability for a prediction
                to be accepted. If max probability < threshold, returns
                [``'__unknown__'``].
            top_k: Number of top predictions to return.

        Returns:
            Tuple of (species_names, probabilities) for the top-k predictions.
            Species names and probabilities are sorted by descending probability.
        """
        if not self._entries:
            raise RuntimeError("Registry is empty. Add species before classifying.")

        names = list(self._entries)
        prototypes = torch.stack(
            [torch.tensor(self._entries[n].prototype, device=self.device) for n in names]
        )  # (C, D)

        q = F.normalize(query_embedding.float().to(self.device), p=2, dim=0)
        similarities = q @ prototypes.t()      # (C,)
        probs = torch.softmax(similarities, dim=0)

        top_k_actual = min(top_k, len(names))
        top_probs, top_indices = probs.topk(top_k_actual)
        top_names = [names[i] for i in top_indices.tolist()]

        if top_probs[0].item() < confidence_threshold:
            return ["__unknown__"], top_probs

        return top_names, top_probs

    # ------------------------------------------------------------------
    # Bulk tensor access
    # ------------------------------------------------------------------

    def get_prototypes_tensor(self) -> Tuple[List[str], torch.Tensor]:
        """Return all prototypes as a single stacked tensor.

        Returns:
            Tuple of (class_names_list, prototype_tensor of shape (C, D)).
        """
        names = list(self._entries)
        tensor = torch.stack(
            [torch.tensor(self._entries[n].prototype, device=self.device) for n in names]
        )
        return names, tensor

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """Serialize registry to JSON.

        Args:
            path: Destination file path (created with parent dirs).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "embedding_dim": self.embedding_dim,
            "entries": {name: asdict(entry) for name, entry in self._entries.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Registry saved -> {path} ({len(self._entries)} species).")

    @classmethod
    def load(
        cls, path: str | Path, device: str | torch.device = "cpu"
    ) -> "PrototypeRegistry":
        """Load a registry from a JSON file.

        Args:
            path: Path to the saved JSON file.
            device: Device to place loaded tensors on.

        Returns:
            Populated PrototypeRegistry instance.
        """
        with open(path) as f:
            data = json.load(f)

        registry = cls(embedding_dim=data["embedding_dim"], device=device)
        for name, entry_dict in data["entries"].items():
            registry._entries[name] = SpeciesEntry(**entry_dict)

        logger.info(f"Registry loaded <- {path} ({len(registry._entries)} species).")
        return registry

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Human-readable registry summary string."""
        lines = [f"PrototypeRegistry ({len(self._entries)} species):"]
        for name, entry in self._entries.items():
            tag = "[novel]" if entry.is_novel else "[pre-trained]"
            lines.append(
                f"  {tag} {name:<30} label={entry.label_idx}, n_support={entry.n_support}"
            )
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def __repr__(self) -> str:
        return f"PrototypeRegistry(n_species={len(self)}, embedding_dim={self.embedding_dim})"
