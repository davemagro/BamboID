"""Shared FSL evaluation loop for non-meta-learning baselines.

Runs episodic evaluation on novel (val or test) classes using any classifier
that implements the fit() / predict() interface (SimpleShotClassifier or
LinearProbeClassifier). Reports mean accuracy ± 95% confidence interval.
"""

from __future__ import annotations

import json
import logging
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Protocol, runtime_checkable

import torch
from torch.utils.data import DataLoader

from src.data.dataset import FewShotDataset
from src.data.sampler import EpisodicSampler, collate_episode
from src.evaluation.metrics import bootstrap_ci

logger = logging.getLogger(__name__)


@runtime_checkable
class FewShotClassifier(Protocol):
    """Interface that SimpleShot and LinearProbe classifiers must satisfy."""

    def fit(
        self,
        support_images: torch.Tensor,
        support_labels: torch.Tensor,
    ) -> None: ...

    def predict(self, query_images: torch.Tensor) -> torch.Tensor: ...

    def predict_aggregated(
        self, query_images: torch.Tensor, n_way: int, n_query: int
    ) -> torch.Tensor: ...


class FSLEvaluator:
    """Episodic evaluation loop for non-meta-learning FSL classifiers.

    Samples N episodes from a novel-class dataset, runs fit()+predict() for
    each episode, and aggregates accuracy with a 95% bootstrap CI.

    Args:
        dataset: Novel-class dataset (val or test split).
        classifier: Any object implementing FewShotClassifier protocol.
        n_way: Classes per episode.
        k_shot: Support images per class.
        n_query: Query images per class.
        n_episodes: Total episodes to evaluate.
        seed: RNG seed for reproducible episode sampling.
        device: Torch device (images are moved here before passing to classifier).
    """

    def __init__(
        self,
        dataset: FewShotDataset,
        classifier: FewShotClassifier,
        n_way: int,
        k_shot: int,
        n_query: int,
        n_episodes: int = 600,
        seed: int = 42,
        device: torch.device | str = "cpu",
        aggregate_query: bool = False,
        num_workers: int = 0,
        pin_memory: bool = True,
    ) -> None:
        self.dataset = dataset
        self.classifier = classifier
        self.device = torch.device(device)

        n_way = min(n_way, len(dataset.classes))
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.n_episodes = n_episodes
        self.aggregate_query = aggregate_query

        sampler = EpisodicSampler(
            dataset=dataset,
            n_way=n_way,
            k_shot=k_shot,
            n_query=n_query,
            n_episodes=n_episodes,
            balanced=True,
            seed=seed,
        )
        collate_fn = partial(
            collate_episode, n_way=n_way, k_shot=k_shot, n_query=n_query
        )
        self._loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self) -> Dict[str, Any]:
        """Run all episodes and return aggregated metrics.

        Returns:
            Dict with keys:
                - ``accuracy_mean``: Mean top-1 accuracy over all episodes.
                - ``accuracy_ci_lo`` / ``accuracy_ci_hi``: 95% bootstrap CI bounds.
                - ``n_episodes``, ``n_way``, ``k_shot``, ``n_query``.
                - ``per_episode_acc``: List of per-episode accuracies.
        """
        per_episode_acc: List[float] = []
        t_start = time.time()
        log_every = max(1, self.n_episodes // 10)

        for ep_idx, (sup_imgs, sup_labels, qry_imgs, qry_labels) in enumerate(
            self._loader
        ):
            # Flatten 5-D support (n_way, k_shot, C, H, W) → (n_support, C, H, W)
            n_way, k_shot = sup_imgs.shape[:2]
            flat_sup = sup_imgs.reshape(n_way * k_shot, *sup_imgs.shape[2:])
            flat_labels = sup_labels.reshape(-1)

            self.classifier.fit(flat_sup, flat_labels)

            if self.aggregate_query:
                logits = self.classifier.predict_aggregated(
                    qry_imgs, n_way, self.n_query
                )
                preds = logits.argmax(dim=1).cpu()
                acc = (preds == torch.arange(n_way)).float().mean().item()
            else:
                logits = self.classifier.predict(qry_imgs)
                preds = logits.argmax(dim=1).cpu()
                acc = (preds == qry_labels).float().mean().item()
            per_episode_acc.append(acc)

            if (ep_idx + 1) % log_every == 0 or ep_idx == self.n_episodes - 1:
                running_mean = sum(per_episode_acc) / len(per_episode_acc)
                elapsed = time.time() - t_start
                logger.info(
                    f"  Episode {ep_idx+1:>4}/{self.n_episodes}  "
                    f"running_acc={running_mean:.4f}  "
                    f"elapsed={elapsed:.1f}s"
                )

        mean_acc, ci_lo, ci_hi = bootstrap_ci(per_episode_acc)
        elapsed_total = time.time() - t_start

        agg_tag = " aggregated-query" if self.aggregate_query else ""
        logger.info(
            f"\n  Results ({self.n_way}-way {self.k_shot}-shot{agg_tag}, {self.n_episodes} episodes):"
        )
        logger.info(
            f"  Accuracy: {mean_acc:.4f}  [{ci_lo:.4f}, {ci_hi:.4f}] (95% CI)"
        )
        logger.info(f"  Evaluation time: {elapsed_total:.1f}s")

        return {
            "accuracy_mean": mean_acc,
            "accuracy_ci_lo": ci_lo,
            "accuracy_ci_hi": ci_hi,
            "n_episodes": self.n_episodes,
            "n_way": self.n_way,
            "k_shot": self.k_shot,
            "n_query": self.n_query,
            "aggregate_query": self.aggregate_query,
            "per_episode_acc": per_episode_acc,
            "elapsed_s": elapsed_total,
        }

    def save_results(self, results: Dict[str, Any], path: str | Path) -> None:
        """Save evaluation results to JSON (excludes per_episode_acc list).

        Args:
            results: Output from evaluate().
            path: Output JSON file path.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = dict(results)
        serializable["per_episode_acc_mean"] = results["accuracy_mean"]
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
        logger.info(f"Results saved -> {path}")
