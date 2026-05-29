"""Validation strategy implementations.

Each strategy controls how the dataset is split into support/query for
evaluation, enabling different robustness assessments.

Implemented:
    - RandomSplitValidator: Standard random episodic evaluation.
    - LOLOValidator: Leave-One-Location-Out — test generalization across sites.

Stubs (interfaces ready, full implementation pending metadata):
    - CameraStratifiedValidator: Requires per-image camera metadata.
    - CompositionStratifiedValidator: Requires per-image shot-type labels.
"""

from __future__ import annotations

import logging
import random
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from src.data.dataset import FewShotDataset
from src.data.sampler import EpisodicSampler, collate_episode
from src.evaluation.metrics import EpisodeMetricsAggregator
from src.models.prototypical_network import PrototypicalNetwork

logger = logging.getLogger(__name__)


class BaseValidator(ABC):
    """Abstract base class for evaluation strategies.

    Args:
        model: Trained PrototypicalNetwork.
        device: Torch device.
        n_way: Classes per episode.
        k_shot: Support images per class.
        n_query: Query images per class.
        n_episodes: Total evaluation episodes.
        n_bootstrap: Bootstrap samples for CI.
        confidence_threshold: OOD rejection threshold.
    """

    def __init__(
        self,
        model: PrototypicalNetwork,
        device: torch.device,
        n_way: int = 5,
        k_shot: int = 5,
        n_query: int = 15,
        n_episodes: int = 600,
        n_bootstrap: int = 1000,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.model = model
        self.device = device
        self.n_way = n_way
        self.k_shot = k_shot
        self.n_query = n_query
        self.n_episodes = n_episodes
        self.n_bootstrap = n_bootstrap
        self.confidence_threshold = confidence_threshold

    @abstractmethod
    def evaluate(self, dataset: FewShotDataset) -> Dict[str, Any]:
        """Run the validation strategy and return a metrics dict.

        Args:
            dataset: Dataset for evaluation.

        Returns:
            Metrics dict from EpisodeMetricsAggregator.compute().
        """

    def _run_episodes(
        self, loader: DataLoader, class_names: Optional[List[str]] = None
    ) -> EpisodeMetricsAggregator:
        """Shared episode-evaluation loop.

        Args:
            loader: DataLoader yielding episodic batches.
            class_names: For per-class labeling in metrics.

        Returns:
            Aggregator populated with all episode results.
        """
        self.model.eval()
        agg = EpisodeMetricsAggregator(
            class_names=class_names,
            n_bootstrap=self.n_bootstrap,
            confidence_threshold=self.confidence_threshold,
        )

        with torch.no_grad():
            for sup_imgs, sup_labels, qry_imgs, qry_labels in loader:
                sup_imgs = sup_imgs.to(self.device)
                sup_labels = sup_labels.to(self.device)
                qry_imgs = qry_imgs.to(self.device)
                qry_labels = qry_labels.to(self.device)

                logits, _ = self.model(sup_imgs, sup_labels, qry_imgs, qry_labels)
                agg.update(logits, qry_labels)

        return agg


class RandomSplitValidator(BaseValidator):
    """Standard random episodic evaluation.

    Classes in the dataset are sampled uniformly across episodes.
    This is the baseline validation strategy.
    """

    def evaluate(self, dataset: FewShotDataset) -> Dict[str, Any]:
        """Run random-split episodic evaluation.

        Args:
            dataset: Test-split FewShotDataset.

        Returns:
            Aggregated metrics dict.
        """
        logger.info(
            f"RandomSplitValidator: {self.n_episodes} episodes, "
            f"{self.n_way}-way {self.k_shot}-shot {self.n_query}-query"
        )

        sampler = EpisodicSampler(
            dataset=dataset,
            n_way=self.n_way,
            k_shot=self.k_shot,
            n_query=self.n_query,
            n_episodes=self.n_episodes,
            balanced=True,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=lambda b: collate_episode(b, self.n_way, self.k_shot, self.n_query),
            num_workers=4,
        )

        agg = self._run_episodes(loader, class_names=dataset.classes)
        result = agg.compute()
        logger.info(
            f"RandomSplit -> top1={result['top1_mean']:.4f} "
            f"[{result['top1_ci_lo']:.4f}, {result['top1_ci_hi']:.4f}]  "
            f"mAP={result['mAP']:.4f}  ECE={result['ECE']:.4f}"
        )
        return result


class LOLOValidator(BaseValidator):
    """Leave-One-Location-Out (LOLO) validation.

    For each location in the dataset:
      - Support: images from all *other* locations.
      - Query: images from the held-out location.

    Tests whether the model generalizes to unseen geographic sites —
    the most realistic deployment scenario.

    Note: For single-location species (bayug, bagacay, golden-bamboo,
    unknown-species-1), this strategy will skip them if no alternate
    location exists for support.
    """

    def evaluate(self, dataset: FewShotDataset) -> Dict[str, Any]:
        """Run LOLO evaluation across all locations.

        Args:
            dataset: Full or test-split dataset (needs location metadata).

        Returns:
            Aggregated metrics dict with per-location breakdown.
        """
        locations = dataset.get_locations()
        logger.info(f"LOLOValidator: {len(locations)} locations")

        all_top1: List[float] = []
        per_location_results: Dict[str, Dict[str, float]] = {}

        for held_out_loc in locations:
            query_indices = dataset.get_location_indices(held_out_loc)
            support_indices = [
                i for i in range(len(dataset))
                if i not in set(query_indices)
            ]

            if len(query_indices) == 0 or len(support_indices) == 0:
                logger.warning(f"  Skipping location '{held_out_loc}' (insufficient data).")
                continue

            # Build per-class support/query splits
            result = self._evaluate_location_split(
                dataset, support_indices, query_indices, held_out_loc
            )
            per_location_results[held_out_loc] = result
            all_top1.extend([result["top1_mean"]])
            logger.info(
                f"  Location '{held_out_loc}': top1={result['top1_mean']:.4f}"
            )

        # Macro-average across locations
        mean_top1 = float(sum(all_top1) / len(all_top1)) if all_top1 else float("nan")
        logger.info(f"LOLO macro-avg top1: {mean_top1:.4f}")

        return {
            "strategy": "lolo",
            "macro_top1": mean_top1,
            "per_location": per_location_results,
        }

    def _evaluate_location_split(
        self,
        dataset: FewShotDataset,
        support_indices: List[int],
        query_indices: List[int],
        location: str,
    ) -> Dict[str, float]:
        """Evaluate one held-out location using random episodic sampling."""
        from torch.utils.data import Subset

        query_subset = Subset(dataset, query_indices)

        # Find classes that appear in both support and query
        support_classes = {dataset.samples[i][1] for i in support_indices}
        query_classes = {dataset.samples[i][1] for i in query_indices}
        shared_classes = list(support_classes & query_classes)

        if len(shared_classes) < self.n_way:
            n_way = max(2, len(shared_classes))
        else:
            n_way = self.n_way

        if len(shared_classes) < 2:
            return {"top1_mean": float("nan"), "n_shared_classes": 0}

        # Episode-level sampling from support set for prototypes
        rng = random.Random(42)
        top1_list: List[float] = []
        self.model.eval()

        with torch.no_grad():
            for _ in range(min(self.n_episodes, 100)):
                ep_classes = rng.sample(shared_classes, min(n_way, len(shared_classes)))

                sup_imgs_list, qry_imgs_list, qry_lbl_list = [], [], []
                for ep_label, cls_idx in enumerate(ep_classes):
                    cls_sup = [i for i in support_indices if dataset.samples[i][1] == cls_idx]
                    cls_qry = [i for i in query_indices if dataset.samples[i][1] == cls_idx]

                    if len(cls_sup) < self.k_shot or len(cls_qry) < 1:
                        break

                    sup_chosen = rng.sample(cls_sup, self.k_shot)
                    qry_chosen = rng.sample(cls_qry, min(self.n_query, len(cls_qry)))

                    for idx in sup_chosen:
                        img, _ = dataset[idx]
                        sup_imgs_list.append(img)
                    for idx in qry_chosen:
                        img, _ = dataset[idx]
                        qry_imgs_list.append(img)
                        qry_lbl_list.append(ep_label)
                else:
                    if not sup_imgs_list or not qry_imgs_list:
                        continue

                    sup_t = torch.stack(sup_imgs_list).to(self.device)
                    qry_t = torch.stack(qry_imgs_list).to(self.device)
                    actual_n_way = len(ep_classes)
                    sup_labels = torch.arange(actual_n_way).repeat_interleave(self.k_shot).to(self.device)
                    qry_labels = torch.tensor(qry_lbl_list, device=self.device)

                    logits, _ = self.model(sup_t, sup_labels, qry_t, qry_labels)
                    preds = logits.argmax(dim=1)
                    top1_list.append((preds == qry_labels).float().mean().item())

        mean_top1 = float(sum(top1_list) / len(top1_list)) if top1_list else float("nan")
        return {
            "top1_mean": mean_top1,
            "n_episodes": len(top1_list),
            "n_shared_classes": len(shared_classes),
        }


class CameraStratifiedValidator(BaseValidator):
    """Camera-stratified evaluation placeholder.

    Full implementation requires per-image camera model metadata.
    When camera labels are available, this validator will:
      - Group images by camera model.
      - Ensure support and query come from different camera models.
      - Test cross-camera domain generalization.

    Args:
        model: Trained model.
        device: Torch device.
        **kwargs: Passed to BaseValidator.
    """

    def evaluate(self, dataset: FewShotDataset) -> Dict[str, Any]:
        """Placeholder — camera metadata not yet available."""
        logger.warning(
            "CameraStratifiedValidator: camera metadata not available. "
            "Falling back to RandomSplitValidator."
        )
        fallback = RandomSplitValidator(
            model=self.model,
            device=self.device,
            n_way=self.n_way,
            k_shot=self.k_shot,
            n_query=self.n_query,
            n_episodes=self.n_episodes,
        )
        result = fallback.evaluate(dataset)
        result["strategy"] = "camera_stratified_fallback"
        return result


class CompositionStratifiedValidator(BaseValidator):
    """Composition (shot-type) stratified evaluation placeholder.

    Full implementation requires per-image shot-type labels
    (culm close-up, leaf close-up, sheath, medium, wide).
    When available, this validator will:
      - Use specific shot types for support and query.
      - Measure cross-composition generalization (e.g., train on culm, test on leaf).
    """

    def evaluate(self, dataset: FewShotDataset) -> Dict[str, Any]:
        """Placeholder — shot-type metadata not yet available."""
        logger.warning(
            "CompositionStratifiedValidator: shot-type metadata not available. "
            "Falling back to RandomSplitValidator."
        )
        fallback = RandomSplitValidator(
            model=self.model,
            device=self.device,
            n_way=self.n_way,
            k_shot=self.k_shot,
            n_query=self.n_query,
            n_episodes=self.n_episodes,
        )
        result = fallback.evaluate(dataset)
        result["strategy"] = "composition_stratified_fallback"
        return result


STRATEGY_REGISTRY: Dict[str, type] = {
    "random_split": RandomSplitValidator,
    "lolo": LOLOValidator,
    "camera_stratified": CameraStratifiedValidator,
    "composition_stratified": CompositionStratifiedValidator,
}


def get_validator(
    strategy: str,
    model: PrototypicalNetwork,
    device: torch.device,
    **kwargs: Any,
) -> BaseValidator:
    """Factory function to get a validator by strategy name.

    Args:
        strategy: Strategy name (see STRATEGY_REGISTRY).
        model: Trained model.
        device: Torch device.
        **kwargs: Forwarded to the validator constructor.

    Returns:
        Instantiated validator.

    Raises:
        ValueError: Unknown strategy.
    """
    if strategy not in STRATEGY_REGISTRY:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Available: {sorted(STRATEGY_REGISTRY)}"
        )
    return STRATEGY_REGISTRY[strategy](model=model, device=device, **kwargs)
