"""Evaluation metrics for few-shot classification.

Computes per-episode and aggregated metrics across episodes:
    - Top-1 / Top-3 / Top-5 accuracy
    - Per-class precision, recall, F1
    - Confusion matrix
    - Mean Average Precision (mAP)
    - Expected Calibration Error (ECE)
    - 95% bootstrap confidence intervals
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_topk_accuracy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    k_values: Tuple[int, ...] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute top-k accuracy for multiple k values.

    Args:
        logits: ``(N, C)`` class logits or negative distances.
        labels: ``(N,)`` ground-truth episode-local class indices.
        k_values: Which k values to compute.

    Returns:
        Dict mapping ``'top1'``, ``'top3'``, ``'top5'`` etc. to accuracy floats.
    """
    results: Dict[str, float] = {}
    max_k = min(max(k_values), logits.shape[1])

    _, top_k_preds = logits.topk(max_k, dim=1)  # (N, max_k)
    correct = top_k_preds == labels.unsqueeze(1)  # (N, max_k)

    for k in k_values:
        actual_k = min(k, max_k)
        acc = correct[:, :actual_k].any(dim=1).float().mean().item()
        results[f"top{k}"] = acc

    return results


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Args:
        probs: ``(N, C)`` softmax probability array.
        labels: ``(N,)`` ground-truth class indices.
        n_bins: Number of confidence bins.

    Returns:
        ECE scalar in [0, 1].
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(labels)

    for lo, hi in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        ece += mask.sum() / n * abs(bin_conf - bin_acc)

    return float(ece)


def bootstrap_ci(
    values: List[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval.

    Args:
        values: Per-episode metric values.
        n_bootstrap: Number of bootstrap samples.
        ci: Confidence level (e.g. 0.95 for 95% CI).
        seed: RNG seed.

    Returns:
        Tuple of (mean, lower_bound, upper_bound).
    """
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    means = [
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_bootstrap)
    ]
    alpha = (1 - ci) / 2
    lo = float(np.percentile(means, alpha * 100))
    hi = float(np.percentile(means, (1 - alpha) * 100))
    return float(arr.mean()), lo, hi


def compute_episode_metrics(
    logits: torch.Tensor,
    query_labels: torch.Tensor,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float | np.ndarray]:
    """Compute all metrics for a single episode.

    Args:
        logits: ``(N, C)`` logit tensor.
        query_labels: ``(N,)`` ground-truth labels.
        class_names: Optional list of class names for per-class metrics.

    Returns:
        Dict with keys: top1, top3, top5, probs (ndarray), preds (ndarray),
        labels (ndarray).
    """
    probs = F.softmax(logits, dim=1).detach().cpu().numpy()
    labels_np = query_labels.detach().cpu().numpy()
    logits_t = logits.detach().cpu()

    topk = compute_topk_accuracy(logits_t, query_labels.cpu(), k_values=(1, 3, 5))

    return {
        **topk,
        "probs": probs,
        "preds": probs.argmax(axis=1),
        "labels": labels_np,
    }


class EpisodeMetricsAggregator:
    """Accumulates per-episode results and computes aggregate statistics.

    Usage::

        agg = EpisodeMetricsAggregator(class_names=dataset.classes)
        for logits, labels in episodes:
            agg.update(logits, labels)
        summary = agg.compute()
    """

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        n_bootstrap: int = 1000,
        confidence_threshold: float = 0.0,
    ) -> None:
        self.class_names = class_names
        self.n_bootstrap = n_bootstrap
        self.confidence_threshold = confidence_threshold

        self._top1_list: List[float] = []
        self._top3_list: List[float] = []
        self._top5_list: List[float] = []
        self._all_probs: List[np.ndarray] = []
        self._all_preds: List[np.ndarray] = []
        self._all_labels: List[np.ndarray] = []

    def update(
        self,
        logits: torch.Tensor,
        query_labels: torch.Tensor,
    ) -> None:
        """Add one episode's results.

        Args:
            logits: ``(N, C)`` logits.
            query_labels: ``(N,)`` ground-truth labels.
        """
        ep = compute_episode_metrics(logits, query_labels, self.class_names)
        self._top1_list.append(ep["top1"])
        self._top3_list.append(ep["top3"])
        self._top5_list.append(ep["top5"])
        self._all_probs.append(ep["probs"])
        self._all_preds.append(ep["preds"])
        self._all_labels.append(ep["labels"])

    def compute(self) -> Dict[str, any]:
        """Aggregate all collected episodes and return full metrics dict.

        Returns:
            Dict with top-k accuracies (mean ± CI), per-class metrics,
            confusion matrix, mAP, ECE.
        """
        all_probs = np.concatenate(self._all_probs, axis=0)
        all_preds = np.concatenate(self._all_preds, axis=0)
        all_labels = np.concatenate(self._all_labels, axis=0)

        # Top-k with bootstrap CI
        mean1, lo1, hi1 = bootstrap_ci(self._top1_list, self.n_bootstrap)
        mean3, lo3, hi3 = bootstrap_ci(self._top3_list, self.n_bootstrap)
        mean5, lo5, hi5 = bootstrap_ci(self._top5_list, self.n_bootstrap)

        # Per-class P/R/F1
        prec, rec, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, zero_division=0
        )
        macro_f1 = f1.mean()

        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)

        # mAP (one-vs-rest)
        n_classes = all_probs.shape[1]
        try:
            map_score = average_precision_score(
                np.eye(n_classes)[all_labels], all_probs, average="macro"
            )
        except ValueError:
            map_score = float("nan")

        # ECE
        ece = compute_ece(all_probs, all_labels)

        result: Dict[str, any] = {
            "top1_mean": mean1,
            "top1_ci_lo": lo1,
            "top1_ci_hi": hi1,
            "top3_mean": mean3,
            "top3_ci_lo": lo3,
            "top3_ci_hi": hi3,
            "top5_mean": mean5,
            "top5_ci_lo": lo5,
            "top5_ci_hi": hi5,
            "macro_f1": float(macro_f1),
            "mAP": float(map_score),
            "ECE": float(ece),
            "confusion_matrix": cm,
            "per_class": {
                "precision": prec.tolist(),
                "recall": rec.tolist(),
                "f1": f1.tolist(),
                "support": support.tolist(),
            },
            "n_episodes": len(self._top1_list),
            "n_queries": len(all_labels),
        }

        if self.class_names is not None:
            result["class_names"] = self.class_names

        return result

    def save_json(self, path: str | Path, result: Optional[Dict] = None) -> None:
        """Save metrics to JSON (confusion matrix excluded — too large).

        Args:
            path: Output JSON path.
            result: Pre-computed result dict. If None, calls compute().
        """
        if result is None:
            result = self.compute()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in result.items()
            if k != "confusion_matrix"
        }
        with open(path, "w") as f:
            json.dump(serializable, f, indent=2)
