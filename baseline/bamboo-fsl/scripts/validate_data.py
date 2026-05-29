"""Dataset validation entry point.

Scans the dataset, flags corrupted/oversized/too-small images,
and emits a JSON manifest with per-image metadata.

Usage::

    python scripts/validate_data.py --root data/bamboo --out results/dataset_manifest.json
    python scripts/validate_data.py --root data/bamboo --quiet
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.validate_dataset import save_manifest, validate_dataset
from src.utils.logging import setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate bamboo dataset and generate image manifest.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--root", required=True, help="Dataset root directory path.")
    parser.add_argument(
        "--out",
        default="results/dataset_manifest.json",
        help="Output manifest JSON file path.",
    )
    parser.add_argument(
        "--max-pixels",
        type=int,
        default=89_478_485,
        help="Maximum image pixel count before flagging.",
    )
    parser.add_argument(
        "--min-dim", type=int, default=32, help="Minimum image width/height in pixels."
    )
    parser.add_argument(
        "--min-bytes", type=int, default=1024, help="Minimum file size in bytes."
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    parser.add_argument("--log-file", default=None, help="Optional log file path.")

    args = parser.parse_args()

    logger = setup_logger(
        name="bamboo_fsl",
        log_file=args.log_file,
        level=logging.WARNING if args.quiet else logging.INFO,
    )

    manifest = validate_dataset(
        root=args.root,
        max_pixels=args.max_pixels,
        min_dimension=args.min_dim,
        min_file_bytes=args.min_bytes,
        verbose=not args.quiet,
    )

    save_manifest(manifest, args.out)

    # Print species summary
    print(f"\n{'Species':<30} {'Images':>7}")
    print("─" * 40)
    for species, count in sorted(manifest.species_counts.items(), key=lambda x: -x[1]):
        print(f"{species:<30} {count:>7}")
    print("─" * 40)
    total_valid = manifest.total_images - manifest.flagged_count
    print(f"{'TOTAL (valid)':<30} {total_valid:>7}")
    print(f"{'Flagged':<30} {manifest.flagged_count:>7}")
    print(f"{'Total scanned':<30} {manifest.total_images:>7}")


if __name__ == "__main__":
    main()
