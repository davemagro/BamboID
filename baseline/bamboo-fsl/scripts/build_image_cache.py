"""One-shot disk cache builder for evaluation images.

Walks the dataset, runs the deterministic eval transform on every image,
and saves a single `.pt` containing pre-transformed tensors plus invalidation
metadata. Eval scripts then load this file (mmap) instead of decoding +
transforming on every run.

Usage::

    python scripts/build_image_cache.py dataset.root=data/bamboo
    python scripts/build_image_cache.py dataset.root=data/bamboo +rebuild=true

Output: ``<dataset.root>/.cache/eval_tensors_<image_size>_v1.pt``

The cache is invalidated automatically when the discovered file list or the
transform definition changes. To force a rebuild, pass ``+rebuild=true``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.transforms import EVAL_TRANSFORM_VERSION, get_eval_transform
from src.utils.logging import setup_logger


def _cache_path(root: Path, image_size: int) -> Path:
    return root / ".cache" / f"eval_tensors_{image_size}_v1.pt"


def _hash_paths(paths: list[str]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _discover_all_paths(cfg: DictConfig) -> list[Path]:
    """Discover every image in the dataset, ignoring any class_split filtering.

    Reuses FewShotDataset._discover_species so the build sees exactly what the
    runtime dataset will see (manifest-flagged images excluded, etc.).
    """
    ds = FewShotDataset(
        root=cfg.dataset.root,
        transform=None,
        manifest_path=cfg.dataset.validation.get("manifest_path", None),
        split=None,
        class_split=None,
        cache_in_memory=False,
    )
    return [path for path, _, _, _ in ds.samples]


@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_fsl")
def main(cfg: DictConfig) -> None:
    logger = setup_logger(name="build_image_cache", level=logging.INFO)

    image_size = int(cfg.dataset.image_size)
    root = Path(cfg.dataset.root).resolve()
    out_path = _cache_path(root, image_size)
    rebuild = bool(cfg.get("rebuild", False))

    logger.info(f"Dataset root:  {root}")
    logger.info(f"Cache target:  {out_path}")
    logger.info(f"Image size:    {image_size}")
    logger.info(f"Transform:     {EVAL_TRANSFORM_VERSION}")

    paths = [str(p.resolve()) for p in _discover_all_paths(cfg)]
    if not paths:
        raise RuntimeError(f"No images discovered under {root}")
    n = len(paths)
    dataset_hash = _hash_paths(paths)
    logger.info(f"Discovered:    {n} images (hash {dataset_hash[:12]}…)")

    # ── Skip if already current ──────────────────────────────────────────
    if out_path.exists() and not rebuild:
        try:
            existing = torch.load(out_path, map_location="cpu", weights_only=False)
            if (
                existing.get("transform_version") == EVAL_TRANSFORM_VERSION
                and existing.get("dataset_hash") == dataset_hash
                and existing.get("image_size") == image_size
                and existing["images"].shape[0] == n
            ):
                logger.info("Existing cache is current — nothing to do.")
                logger.info("(Pass +rebuild=true to force.)")
                return
            logger.info("Existing cache is stale; rebuilding.")
        except Exception as e:
            logger.warning(f"Could not read existing cache ({e}); rebuilding.")

    # ── Build ────────────────────────────────────────────────────────────
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transform = get_eval_transform(image_size)

    # One-shot batch job: parallelize aggressively but cap at 8 threads.
    n_workers = int(cfg.dataset.get("num_workers", 0)) or min(8, os.cpu_count() or 4)
    logger.info(f"Workers:       {n_workers}")

    images_tensor = torch.empty((n, 3, image_size, image_size), dtype=torch.float32)
    log_every = max(1, n // 20)

    def _process_one(idx: int, path: str) -> tuple[int, torch.Tensor]:
        with Image.open(path) as src:
            img = src.convert("RGB")
        tensor = transform(img)  # (3, H, W) fp32
        return idx, tensor

    t0 = time.time()
    done = 0
    logger.info("Decoding + transforming...")
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_process_one, i, p): i for i, p in enumerate(paths)}
        for fut in as_completed(futures):
            idx, tensor = fut.result()
            images_tensor[idx] = tensor
            done += 1
            if done % log_every == 0 or done == n:
                elapsed = time.time() - t0
                logger.info(
                    f"  [{done:>5}/{n}]  {done / max(elapsed, 1e-3):.1f} img/s"
                )

    # ── Save ─────────────────────────────────────────────────────────────
    cache = {
        "images": images_tensor,
        "paths": paths,
        "image_size": image_size,
        "transform_version": EVAL_TRANSFORM_VERSION,
        "dataset_hash": dataset_hash,
    }
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(cache, tmp_path)
    tmp_path.replace(out_path)

    size_mb = out_path.stat().st_size / 1024 / 1024
    logger.info(f"Wrote {out_path}  ({size_mb:.1f} MB, {time.time() - t0:.1f}s total)")


if __name__ == "__main__":
    main()
