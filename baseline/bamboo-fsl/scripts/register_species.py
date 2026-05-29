"""Novel species registration workflow.

Demonstrates how an end user can register a new bamboo species post-deployment
without any retraining. The workflow:

  1. Point to a directory of support images for the new species.
  2. Load the existing prototype registry.
  3. Compute embeddings and add the prototype.
  4. Save the updated registry.
  5. Immediately verify via a test query image.

Usage::

    python scripts/register_species.py \\
        --checkpoint checkpoints/baseline/checkpoint_best.pt \\
        --registry results/registry.json \\
        --species-name "new-bamboo" \\
        --support-dir data/new_species/support \\
        --test-image data/new_species/test.jpg
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.pipeline import BambooInferencePipeline
from src.utils.logging import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Register a novel bamboo species into the prototype registry.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint.")
    parser.add_argument(
        "--registry",
        default="results/registry.json",
        help="Path to existing registry JSON (created if missing).",
    )
    parser.add_argument("--species-name", required=True, help="Name for the new species.")
    parser.add_argument(
        "--support-dir",
        required=True,
        help="Directory containing support images for the new species.",
    )
    parser.add_argument(
        "--test-image",
        default=None,
        help="Optional test image path to verify registration.",
    )
    parser.add_argument("--notes", default="", help="Optional annotation for this entry.")
    parser.add_argument(
        "--confidence-threshold", type=float, default=0.5,
        help="Minimum confidence to accept a prediction.",
    )
    parser.add_argument("--device", default="cpu")

    args = parser.parse_args()

    logger = setup_logger("bamboo_fsl", level=logging.INFO)

    # ── Load pipeline ─────────────────────────────────────────────────
    registry_path = Path(args.registry)
    pipeline = BambooInferencePipeline(
        checkpoint_path=args.checkpoint,
        registry_path=registry_path if registry_path.exists() else None,
        device=args.device,
        confidence_threshold=args.confidence_threshold,
    )

    print(f"\nCurrent registry:\n{pipeline.registry.summary()}\n")

    # ── Load support images ───────────────────────────────────────────
    support_dir = Path(args.support_dir)
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    support_paths = [
        p for p in sorted(support_dir.iterdir())
        if p.is_file() and p.suffix.lower() in supported_exts
    ]

    if not support_paths:
        print(f"ERROR: No images found in {support_dir}")
        sys.exit(1)

    print(f"Loading {len(support_paths)} support images from {support_dir} ...")
    support_images = [Image.open(p).convert("RGB") for p in support_paths]

    # ── Register ──────────────────────────────────────────────────────
    pipeline.register_species(
        species_name=args.species_name,
        support_images=support_images,
        notes=args.notes or f"Registered from {support_dir}",
    )

    print(f"\nUpdated registry:\n{pipeline.registry.summary()}\n")

    # ── Save registry ─────────────────────────────────────────────────
    pipeline.save_registry(args.registry)
    print(f"Registry saved → {args.registry}")

    # ── Optional test prediction ──────────────────────────────────────
    if args.test_image:
        print(f"\nTesting prediction on: {args.test_image}")
        names, confidences, elapsed = pipeline.predict_from_path(
            args.test_image, top_k=3
        )
        print(f"Inference time: {elapsed*1000:.1f} ms")
        print("Top predictions:")
        for name, conf in zip(names, confidences):
            print(f"  {name:<30} {conf:.4f}")


if __name__ == "__main__":
    main()
