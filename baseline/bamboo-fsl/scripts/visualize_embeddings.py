"""Generate t-SNE / PCA plots of the learned embedding space.

Useful for qualitatively assessing how well the model separates bamboo species.

Usage::

    # t-SNE (default)
    python scripts/visualize_embeddings.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo

    # PCA on a specific split
    python scripts/visualize_embeddings.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo \\
        --method pca --split test --max-samples 3000

    # Save to custom path
    python scripts/visualize_embeddings.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --root data/bamboo \\
        --out results/embeddings_tsne.png
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.sampler import build_class_split
from src.data.transforms import get_eval_transform
from src.models.backbone import EmbeddingNet
from src.models.prototypical_network import PrototypicalNetwork
from src.utils.checkpointing import load_checkpoint
from src.utils.logging import setup_logger
from src.utils.visualization import extract_embeddings, plot_embedding_projection


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize learned embedding space via t-SNE or PCA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--method", default="tsne", choices=["tsne", "pca"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--out", default=None)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    logger = setup_logger("bamboo_fsl", level=logging.INFO)

    # ── Load model ─────────────────────────────────────────────────────
    state = torch.load(args.checkpoint, map_location="cpu")
    saved_cfg = state.get("cfg", {})
    model_cfg = saved_cfg.get("model", {})

    embedding_net = EmbeddingNet(
        backbone_name=model_cfg.get("backbone", "resnet18"),
        embedding_dim=model_cfg.get("embedding_dim", 512),
        pretrained=False,
    )
    model = PrototypicalNetwork(embedding_net)
    load_checkpoint(path=args.checkpoint, model=model, device=args.device)
    model.to(args.device).eval()

    # ── Dataset ────────────────────────────────────────────────────────
    transform = get_eval_transform(model_cfg.get("image_size", 224))

    if args.split == "all":
        dataset = FewShotDataset(root=args.root, transform=transform)
    else:
        probe_ds = FewShotDataset(root=args.root, transform=transform)
        class_split = build_class_split(
            classes=probe_ds.classes,
            train_frac=saved_cfg.get("dataset", {}).get("train_split", 0.70),
            val_frac=saved_cfg.get("dataset", {}).get("val_split", 0.15),
            seed=args.seed,
        )
        dataset = FewShotDataset(
            root=args.root,
            transform=transform,
            split=args.split,
            class_split=class_split,
        )

    logger.info(f"Extracting embeddings from {len(dataset)} images ...")

    embeddings, labels = extract_embeddings(
        model=model,
        dataset=dataset,
        device=torch.device(args.device),
        max_samples=args.max_samples,
    )

    logger.info(f"Embeddings shape: {embeddings.shape}")

    # ── Plot ───────────────────────────────────────────────────────────
    out_path = args.out or f"results/embeddings_{args.method}_{args.split}.png"

    plot_embedding_projection(
        embeddings=embeddings,
        labels=labels,
        class_names=dataset.classes,
        save_path=out_path,
        method=args.method,
        title=f"Bamboo Embeddings — {Path(args.checkpoint).stem}",
        perplexity=args.perplexity,
        seed=args.seed,
    )

    print(f"Embedding visualization saved → {out_path}")


if __name__ == "__main__":
    main()
