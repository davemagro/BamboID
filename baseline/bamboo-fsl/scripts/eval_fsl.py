"""FSL evaluation entry point for non-meta-learning baselines.

Evaluates a frozen backbone using either SimpleShot (nearest-neighbor) or
linear probe (Tian et al.) on novel classes. The backbone can be:
  - Off-the-shelf: pretrained only, no bamboo fine-tuning (backbone_checkpoint=null)
  - Fine-tuned: saved by train_transfer.py (backbone_checkpoint=<path>)

Results are saved to results/<experiment_name>/eval_results.json.

Usage::

    # ResNet-50 off-the-shelf + SimpleShot
    python scripts/eval_fsl.py

    # ResNet-50 off-the-shelf + linear probe
    python scripts/eval_fsl.py evaluation=linear_probe experiment_name=eval_resnet50_lp

    # DINO ViT-S off-the-shelf + SimpleShot
    python scripts/eval_fsl.py model=dino_vits experiment_name=eval_dino_simpleshot

    # DINO ViT-S fine-tuned + SimpleShot
    python scripts/eval_fsl.py \\
        model=dino_vits \\
        backbone_checkpoint=checkpoints/transfer_dino_vits/backbone_best.pt \\
        experiment_name=eval_dino_finetuned_simpleshot

    # Evaluate on test split instead of val
    python scripts/eval_fsl.py evaluation.eval_split=test

    # 1-shot evaluation
    python scripts/eval_fsl.py evaluation.k_shot=1
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.dataset import FewShotDataset
from src.data.transforms import get_eval_transform, get_train_transform
from src.evaluation.fsl_evaluator import FSLEvaluator
from src.models.backbone import EmbeddingNet
from src.models.linear_probe import LinearProbeClassifier
from src.models.simpleshot import SimpleShotClassifier
from src.utils.logging import setup_logger
from src.utils.seeding import set_seed


def _load_backbone(cfg: DictConfig, device: torch.device) -> EmbeddingNet:
    """Instantiate backbone and optionally load fine-tuned weights."""
    mcfg = cfg.model
    embedding_net = EmbeddingNet(
        backbone_name=mcfg.backbone,
        pretrained=mcfg.pretrained,
        dropout=0.0,
        freeze_backbone=True,   # always frozen during evaluation
        use_projection_head=mcfg.get("use_projection_head", False),
        embedding_dim=mcfg.get("embedding_dim", 256),
    )

    checkpoint_path = cfg.get("backbone_checkpoint", None)
    if checkpoint_path is not None:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Backbone checkpoint not found: {path}")
        state = torch.load(path, map_location=device, weights_only=False)
        embedding_net.load_state_dict(state["backbone_state_dict"], strict=True)
        logging.getLogger(__name__).info(
            f"Loaded fine-tuned backbone from {path}"
        )
    else:
        logging.getLogger(__name__).info(
            f"Using off-the-shelf pretrained backbone ({mcfg.backbone})"
        )

    embedding_net.to(device)
    embedding_net.eval()
    for p in embedding_net.parameters():
        p.requires_grad_(False)

    return embedding_net


@hydra.main(version_base=None, config_path="../configs", config_name="config_eval_fsl")
def main(cfg: DictConfig) -> None:
    log_dir = Path(cfg.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(
        name="bamboo_eval_fsl",
        log_file=log_dir / "eval_fsl.log",
        level=logging.INFO,
    )
    logger.info("Resolved config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    set_seed(cfg.seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────
    manifest = cfg.dataset.validation.get("manifest_path", None)
    class_split = {k: list(v) for k, v in cfg.dataset.class_split.items()}
    eval_split = cfg.evaluation.get("eval_split", "val")
    precomputed_cache = cfg.dataset.get("precomputed_cache", None)
    num_workers = int(cfg.dataset.get("num_workers", 0))
    exclude_cells = list(cfg.dataset.get("exclude_cells", None) or [])

    eval_ds = FewShotDataset(
        root=cfg.dataset.root,
        transform=get_eval_transform(cfg.dataset.image_size),
        manifest_path=manifest,
        split=eval_split,
        class_split=class_split,
        cache_in_memory=cfg.dataset.get("cache_in_memory", False),
        cache_resize=cfg.dataset.get("cache_resize", 256),
        num_workers=num_workers,
        precomputed_cache=precomputed_cache,
        exclude_cells=exclude_cells,
    )
    logger.info(f"Eval dataset ({eval_split}): {eval_ds}")

    # ── Backbone ─────────────────────────────────────────────────────────
    backbone = _load_backbone(cfg, device)
    logger.info(f"Backbone: {backbone}")

    # ── Classifier ───────────────────────────────────────────────────────
    ecfg = cfg.evaluation
    classifier_type = ecfg.classifier

    if classifier_type == "simpleshot":
        # SimpleShotClassifier needs RAW (non-normalized) backbone features.
        # backbone is EmbeddingNet which L2-normalizes — use backbone.backbone instead.
        raw_backbone = backbone.backbone
        classifier = SimpleShotClassifier(backbone=raw_backbone, device=device)

        if ecfg.get("use_centering", True):
            center_split = eval_split if eval_split == "all" else "train"
            logger.info(f"Computing feature center from '{center_split}' split images...")
            # Reuse eval_ds when the centering split matches — avoids a second
            # FewShotDataset construction (and a second cache build under the
            # PIL-cache path).
            if center_split == eval_split:
                logger.info("Reusing eval dataset for centering (same split).")
                center_ds = eval_ds
            else:
                center_ds = FewShotDataset(
                    root=cfg.dataset.root,
                    transform=get_eval_transform(cfg.dataset.image_size),
                    manifest_path=manifest,
                    split=center_split,
                    class_split=class_split,
                    cache_in_memory=cfg.dataset.get("cache_in_memory", False),
                    cache_resize=cfg.dataset.get("cache_resize", 256),
                    num_workers=num_workers,
                    precomputed_cache=precomputed_cache,
                    exclude_cells=exclude_cells,
                )
            center = classifier.compute_center_from_dataset(
                center_ds, batch_size=64, num_workers=num_workers
            )
            logger.info(f"Center computed: shape={tuple(center.shape)}, norm={center.norm():.4f}")
        else:
            logger.info("Feature centering disabled.")

    elif classifier_type == "linear_probe":
        # LinearProbeClassifier works fine with L2-normalized EmbeddingNet output.
        classifier = LinearProbeClassifier(
            backbone=backbone,
            device=device,
            n_steps=int(ecfg.get("probe_n_steps", 100)),
            lr=float(ecfg.get("probe_lr", 0.01)),
            weight_decay=float(ecfg.get("probe_weight_decay", 1e-3)),
        )
    else:
        raise ValueError(
            f"Unknown classifier '{classifier_type}'. Choose: simpleshot, linear_probe."
        )

    logger.info(f"Classifier: {classifier_type}")

    # ── Evaluate ─────────────────────────────────────────────────────────
    aggregate_query = ecfg.get("aggregate_query", False)
    agg_str = " aggregated" if aggregate_query else ""
    logger.info(
        f"\nRunning {ecfg.n_episodes} episodes "
        f"({ecfg.n_way}-way {ecfg.k_shot}-shot {ecfg.n_query}-query{agg_str}) "
        f"on {eval_split} split..."
    )

    evaluator = FSLEvaluator(
        dataset=eval_ds,
        classifier=classifier,
        n_way=ecfg.n_way,
        k_shot=ecfg.k_shot,
        n_query=ecfg.n_query,
        n_episodes=ecfg.n_episodes,
        seed=cfg.seed,
        device=device,
        aggregate_query=aggregate_query,
        num_workers=num_workers,
    )
    results = evaluator.evaluate()

    # ── Save ─────────────────────────────────────────────────────────────
    results["experiment_name"] = cfg.experiment_name
    results["backbone"] = cfg.model.backbone
    results["backbone_checkpoint"] = str(cfg.get("backbone_checkpoint", "off-the-shelf"))
    results["classifier"] = classifier_type
    results["eval_split"] = eval_split

    out_dir = Path(cfg.output_dir)
    evaluator.save_results(results, out_dir / "eval_results.json")

    logger.info(
        f"\nFinal: {results['accuracy_mean']:.4f} "
        f"[{results['accuracy_ci_lo']:.4f}, {results['accuracy_ci_hi']:.4f}] "
        f"(backbone={cfg.model.backbone}, classifier={classifier_type}, "
        f"checkpoint={'finetuned' if cfg.get('backbone_checkpoint') else 'off-the-shelf'})"
    )


if __name__ == "__main__":
    main()
