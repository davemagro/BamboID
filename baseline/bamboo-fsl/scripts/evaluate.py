"""Evaluate a checkpoint on a given validation strategy.

Usage::

    # Random-split evaluation (default)
    python scripts/evaluate.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo \\
        --strategy random_split

    # Leave-One-Location-Out
    python scripts/evaluate.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo \\
        --strategy lolo

    # Custom episode config
    python scripts/evaluate.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo \\
        --n-way 5 --k-shot 5 --n-query 15 --n-episodes 1000
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.sampler import build_class_split
from src.data.transforms import get_eval_transform
from src.evaluation.strategies import get_validator
from src.models.backbone import EmbeddingNet
from src.models.distance_metrics import get_distance_fn
from src.models.prototypical_network import PrototypicalNetwork
from src.utils.checkpointing import load_checkpoint
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed
from src.utils.visualization import plot_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a Prototypical Network checkpoint.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint.")
    parser.add_argument("--root", required=True, help="Dataset root directory.")
    parser.add_argument(
        "--strategy",
        default="random_split",
        choices=["random_split", "lolo", "camera_stratified", "composition_stratified"],
        help="Validation strategy.",
    )
    parser.add_argument("--n-way", type=int, default=5)
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=15)
    parser.add_argument("--n-episodes", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "val", "test"],
        help="Which dataset split to evaluate on.",
    )
    parser.add_argument("--out-dir", default="results/evaluation")
    parser.add_argument("--no-confusion-matrix", action="store_true")
    parser.add_argument("--device", default=None, help="Force device (cpu/cuda/mps).")

    args = parser.parse_args()

    logger = setup_logger("bamboo_fsl", level=logging.INFO)
    set_seed(args.seed)

    # ── Device ─────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    logger.info(f"Device: {device}")

    # ── Load checkpoint & reconstruct model ────────────────────────────
    state = torch.load(args.checkpoint, map_location="cpu")
    saved_cfg = state.get("cfg", {})

    model_cfg = saved_cfg.get("model", {})
    backbone_name = model_cfg.get("backbone", "resnet18")
    embedding_dim = model_cfg.get("embedding_dim", 512)
    distance_metric = model_cfg.get("distance_metric", "euclidean")

    embedding_net = EmbeddingNet(
        backbone_name=backbone_name,
        embedding_dim=embedding_dim,
        pretrained=False,
    )
    distance_fn = get_distance_fn(metric=distance_metric, embedding_dim=embedding_dim)
    model = PrototypicalNetwork(embedding_net, distance_fn=distance_fn)

    load_checkpoint(
        path=args.checkpoint,
        model=model,
        device=device,
    )
    model.to(device).eval()
    logger.info(f"Loaded: {args.checkpoint}")
    logger.info(f"Backbone: {backbone_name} | Distance: {distance_metric}")

    # ── Dataset ────────────────────────────────────────────────────────
    probe_ds = FewShotDataset(
        root=args.root,
        transform=get_eval_transform(args.image_size),
    )
    class_split = build_class_split(
        classes=probe_ds.classes,
        train_frac=saved_cfg.get("dataset", {}).get("train_split", 0.70),
        val_frac=saved_cfg.get("dataset", {}).get("val_split", 0.15),
        seed=args.seed,
    )

    eval_ds = FewShotDataset(
        root=args.root,
        transform=get_eval_transform(args.image_size),
        split=args.split,
        class_split=class_split,
    )
    logger.info(f"Eval dataset ({args.split}): {eval_ds}")

    # ── Evaluate ───────────────────────────────────────────────────────
    validator = get_validator(
        strategy=args.strategy,
        model=model,
        device=device,
        n_way=args.n_way,
        k_shot=args.k_shot,
        n_query=args.n_query,
        n_episodes=args.n_episodes,
    )

    result = validator.evaluate(eval_ds)

    # ── Output ─────────────────────────────────────────────────────────
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Print summary
    if "top1_mean" in result:
        print("\n" + "─" * 55)
        print(f"  Strategy  : {args.strategy}")
        print(f"  Checkpoint: {Path(args.checkpoint).name}")
        print(f"  Split     : {args.split}")
        print(f"  N-way/K-shot/Q-query : {args.n_way}/{args.k_shot}/{args.n_query}")
        print(f"  Episodes  : {args.n_episodes}")
        print("─" * 55)
        print(f"  Top-1 Accuracy : {result['top1_mean']:.4f}  "
              f"[{result['top1_ci_lo']:.4f}, {result['top1_ci_hi']:.4f}]")
        print(f"  Top-3 Accuracy : {result['top3_mean']:.4f}")
        print(f"  Top-5 Accuracy : {result['top5_mean']:.4f}")
        print(f"  Macro F1       : {result['macro_f1']:.4f}")
        print(f"  mAP            : {result['mAP']:.4f}")
        print(f"  ECE            : {result['ECE']:.4f}")
        print("─" * 55)

    # Save JSON
    json_path = out_dir / f"metrics_{args.strategy}.json"
    serializable = {
        k: v.tolist() if hasattr(v, "tolist") else v
        for k, v in result.items()
        if k != "confusion_matrix"
    }
    with open(json_path, "w") as f:
        json.dump(serializable, f, indent=2)
    logger.info(f"Metrics saved → {json_path}")

    # Confusion matrix
    if not args.no_confusion_matrix and "confusion_matrix" in result:
        cm_path = out_dir / f"confusion_matrix_{args.strategy}.png"
        plot_confusion_matrix(
            cm=result["confusion_matrix"],
            class_names=result.get("class_names", [str(i) for i in range(result["confusion_matrix"].shape[0])]),
            save_path=cm_path,
            title=f"Confusion Matrix — {args.strategy}",
        )


if __name__ == "__main__":
    main()
