"""Smoke test: end-to-end episode on synthetic dummy data.

Verifies the full pipeline works without real images:
  - FewShotDataset loads from a temp directory
  - EpisodicSampler produces correctly shaped batches
  - EmbeddingNet encodes images
  - PrototypicalNetwork computes logits and loss
  - Trainer runs one epoch without error
  - Metrics are computed
  - Checkpoint save/load round-trips correctly

Run with::

    python -m pytest tests/test_smoke.py -v
    # or directly:
    python tests/test_smoke.py
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _create_dummy_dataset(
    root: Path,
    n_classes: int = 4,
    n_images_per_class: int = 10,
    image_size: int = 64,
) -> None:
    """Write synthetic RGB images to a flat species/image layout."""
    rng = np.random.default_rng(42)
    for cls_idx in range(n_classes):
        species_dir = root / f"species_{cls_idx:02d}"
        species_dir.mkdir(parents=True)
        for img_idx in range(n_images_per_class):
            arr = rng.integers(0, 255, (image_size, image_size, 3), dtype=np.uint8)
            img = Image.fromarray(arr, mode="RGB")
            img.save(species_dir / f"img_{img_idx:03d}.jpg")


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestFewShotDataset:
    def test_loads_images(self, tmp_path: Path) -> None:
        from src.data.dataset import FewShotDataset
        from src.data.transforms import get_eval_transform

        _create_dummy_dataset(tmp_path, n_classes=3, n_images_per_class=5)
        ds = FewShotDataset(root=tmp_path, transform=get_eval_transform(64))
        assert len(ds.classes) == 3
        assert len(ds) == 15

    def test_class_indices(self, tmp_path: Path) -> None:
        from src.data.dataset import FewShotDataset
        from src.data.transforms import get_eval_transform

        _create_dummy_dataset(tmp_path, n_classes=2, n_images_per_class=6)
        ds = FewShotDataset(root=tmp_path, transform=get_eval_transform(64))
        for cls_idx in range(len(ds.classes)):
            indices = ds.get_class_indices(cls_idx)
            assert len(indices) == 6

    def test_getitem_returns_tensor(self, tmp_path: Path) -> None:
        from src.data.dataset import FewShotDataset
        from src.data.transforms import get_eval_transform

        _create_dummy_dataset(tmp_path, n_classes=2, n_images_per_class=3)
        ds = FewShotDataset(root=tmp_path, transform=get_eval_transform(64))
        img, label = ds[0]
        assert isinstance(img, torch.Tensor)
        assert img.shape == (3, 64, 64)
        assert isinstance(label, int)


class TestEpisodicSampler:
    def test_episode_length(self, tmp_path: Path) -> None:
        from src.data.dataset import FewShotDataset
        from src.data.sampler import EpisodicSampler
        from src.data.transforms import get_eval_transform

        _create_dummy_dataset(tmp_path, n_classes=4, n_images_per_class=10)
        ds = FewShotDataset(root=tmp_path, transform=get_eval_transform(64))
        sampler = EpisodicSampler(ds, n_way=2, k_shot=2, n_query=3, n_episodes=5)
        for episode_indices in sampler:
            # 2-way * (2-shot + 3-query) = 10 indices per episode
            assert len(episode_indices) == 2 * (2 + 3)

    def test_n_episodes(self, tmp_path: Path) -> None:
        from src.data.dataset import FewShotDataset
        from src.data.sampler import EpisodicSampler
        from src.data.transforms import get_eval_transform

        _create_dummy_dataset(tmp_path, n_classes=4, n_images_per_class=10)
        ds = FewShotDataset(root=tmp_path, transform=get_eval_transform(64))
        sampler = EpisodicSampler(ds, n_way=2, k_shot=1, n_query=2, n_episodes=7)
        assert len(list(sampler)) == 7


class TestEmbeddingNet:
    def test_forward_shape(self) -> None:
        from src.models.backbone import EmbeddingNet

        model = EmbeddingNet(backbone_name="resnet18", embedding_dim=128, pretrained=False)
        model.eval()
        x = torch.randn(4, 3, 64, 64)
        with torch.no_grad():
            emb = model(x)
        assert emb.shape == (4, 128)

    def test_output_normalized(self) -> None:
        from src.models.backbone import EmbeddingNet

        model = EmbeddingNet(backbone_name="resnet18", embedding_dim=64, pretrained=False)
        model.eval()
        x = torch.randn(3, 3, 64, 64)
        with torch.no_grad():
            emb = model(x)
        norms = emb.norm(dim=1)
        assert torch.allclose(norms, torch.ones(3), atol=1e-5)


class TestDistanceMetrics:
    def test_euclidean_shape(self) -> None:
        from src.models.distance_metrics import euclidean_distance

        q = torch.randn(5, 32)
        p = torch.randn(3, 32)
        d = euclidean_distance(q, p)
        assert d.shape == (5, 3)

    def test_cosine_shape(self) -> None:
        from src.models.distance_metrics import cosine_distance

        q = torch.randn(5, 32)
        p = torch.randn(3, 32)
        d = cosine_distance(q, p)
        assert d.shape == (5, 3)
        assert (d >= 0).all() and (d <= 2).all()

    def test_learned_metric_shape(self) -> None:
        from src.models.distance_metrics import LearnedMetric

        metric = LearnedMetric(embedding_dim=32, hidden_dim=16, n_layers=1)
        q = torch.randn(4, 32)
        p = torch.randn(3, 32)
        d = metric(q, p)
        assert d.shape == (4, 3)


class TestPrototypicalNetwork:
    def test_forward_returns_logits_and_loss(self, tmp_path: Path) -> None:
        from src.models.backbone import EmbeddingNet
        from src.models.prototypical_network import PrototypicalNetwork

        n_way, k_shot, n_query = 2, 2, 3
        emb_net = EmbeddingNet("resnet18", embedding_dim=64, pretrained=False)
        model = PrototypicalNetwork(emb_net)
        model.eval()

        sup = torch.randn(n_way, k_shot, 3, 64, 64)
        sup_labels = torch.arange(n_way).unsqueeze(1).expand(n_way, k_shot)
        qry = torch.randn(n_way * n_query, 3, 64, 64)
        qry_labels = torch.arange(n_way).unsqueeze(1).expand(n_way, n_query).reshape(-1)

        with torch.no_grad():
            logits, loss = model(sup, sup_labels, qry, qry_labels)

        assert logits.shape == (n_way * n_query, n_way)
        assert loss is not None
        assert loss.item() >= 0

    def test_forward_without_labels_no_loss(self) -> None:
        from src.models.backbone import EmbeddingNet
        from src.models.prototypical_network import PrototypicalNetwork

        emb_net = EmbeddingNet("resnet18", embedding_dim=64, pretrained=False)
        model = PrototypicalNetwork(emb_net)
        model.eval()

        sup = torch.randn(2, 1, 3, 64, 64)
        sup_labels = torch.arange(2).unsqueeze(1)
        qry = torch.randn(4, 3, 64, 64)

        with torch.no_grad():
            logits, loss = model(sup, sup_labels, qry, query_labels=None)

        assert logits.shape == (4, 2)
        assert loss is None


class TestPrototypeRegistry:
    def test_add_and_classify(self, tmp_path: Path) -> None:
        from src.models.prototype_registry import PrototypeRegistry

        registry = PrototypeRegistry(embedding_dim=16)
        proto_a = torch.randn(16)
        proto_b = torch.randn(16)
        registry.add_pretrained("species_a", label_idx=0, prototype=proto_a)
        registry.add_pretrained("species_b", label_idx=1, prototype=proto_b)

        query = proto_a.clone() + torch.randn(16) * 0.01
        names, probs = registry.classify(query, top_k=1)
        assert names[0] == "species_a"

    def test_register_novel(self) -> None:
        from src.models.prototype_registry import PrototypeRegistry

        registry = PrototypeRegistry(embedding_dim=16)
        support = torch.randn(5, 16)
        proto = registry.register_novel("new_species", support)
        assert "new_species" in registry
        assert proto.shape == (16,)

    def test_save_load(self, tmp_path: Path) -> None:
        from src.models.prototype_registry import PrototypeRegistry

        registry = PrototypeRegistry(embedding_dim=8)
        registry.add_pretrained("a", 0, torch.randn(8))
        registry.register_novel("b", torch.randn(3, 8))

        save_path = tmp_path / "registry.json"
        registry.save(save_path)

        loaded = PrototypeRegistry.load(save_path)
        assert len(loaded) == 2
        assert "a" in loaded and "b" in loaded


class TestCheckpointing:
    def test_save_and_load(self, tmp_path: Path) -> None:
        from src.models.backbone import EmbeddingNet
        from src.models.prototypical_network import PrototypicalNetwork
        from src.utils.checkpointing import load_checkpoint, save_checkpoint

        import torch.optim as optim

        emb_net = EmbeddingNet("resnet18", embedding_dim=64, pretrained=False)
        model = PrototypicalNetwork(emb_net)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        ckpt_path = tmp_path / "test_checkpoint.pt"
        save_checkpoint(
            path=ckpt_path,
            model=model,
            optimizer=optimizer,
            scheduler=None,
            epoch=5,
            best_val_acc=0.85,
        )

        model2 = PrototypicalNetwork(
            EmbeddingNet("resnet18", embedding_dim=64, pretrained=False)
        )
        state = load_checkpoint(ckpt_path, model2, optimizer)
        assert state["epoch"] == 5
        assert abs(state["best_val_acc"] - 0.85) < 1e-6


class TestMetrics:
    def test_topk_accuracy(self) -> None:
        from src.evaluation.metrics import compute_topk_accuracy

        logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]])
        labels = torch.tensor([0, 1])
        result = compute_topk_accuracy(logits, labels, k_values=(1, 2))
        assert result["top1"] == 1.0
        assert result["top2"] == 1.0

    def test_ece(self) -> None:
        from src.evaluation.metrics import compute_ece

        probs = np.array([[0.9, 0.1], [0.2, 0.8]])
        labels = np.array([0, 1])
        ece = compute_ece(probs, labels)
        assert 0.0 <= ece <= 1.0

    def test_aggregator(self) -> None:
        from src.evaluation.metrics import EpisodeMetricsAggregator

        agg = EpisodeMetricsAggregator(n_bootstrap=10)
        for _ in range(5):
            logits = torch.randn(10, 3)
            labels = torch.randint(0, 3, (10,))
            agg.update(logits, labels)
        result = agg.compute()
        assert "top1_mean" in result
        assert "mAP" in result
        assert "ECE" in result


class TestSmokeEndToEnd:
    """Full pipeline smoke test: 2-way 1-shot, 1 episode, 1 epoch."""

    def test_full_pipeline(self, tmp_path: Path) -> None:
        """Tiny episodic training + eval without error."""
        from omegaconf import OmegaConf

        from src.data.dataset import FewShotDataset
        from src.data.sampler import build_class_split
        from src.data.transforms import get_eval_transform, get_train_transform
        from src.models.backbone import EmbeddingNet
        from src.models.prototypical_network import PrototypicalNetwork
        from src.training.trainer import EpisodicTrainer
        from src.utils.seeding import set_seed

        set_seed(0)

        # 6 species so val split (0.25) yields ≥2 classes needed for n_way=2
        _create_dummy_dataset(tmp_path / "data", n_classes=6, n_images_per_class=6)

        log_dir = tmp_path / "logs" / "smoke"
        ckpt_dir = tmp_path / "checkpoints" / "smoke"

        cfg = OmegaConf.create(
            {
                "project_name": "smoke",
                "experiment_name": "smoke",
                "seed": 0,
                "log_dir": str(log_dir),
                "checkpoint_dir": str(ckpt_dir),
                "dataset": {
                    "root": str(tmp_path / "data"),
                    "image_size": 64,
                    "train_split": 0.5,
                    "val_split": 0.25,
                    "num_workers": 0,
                    "pin_memory": False,
                    "validation": {"manifest_path": None},
                },
                "model": {
                    "backbone": "resnet18",
                    "embedding_dim": 64,
                    "pretrained": False,
                    "dropout": 0.0,
                    "freeze_backbone": False,
                    "distance_metric": "euclidean",
                    "learned_metric": {"hidden_dim": 32, "n_layers": 1},
                },
                "training": {
                    "n_way": 2,
                    "k_shot": 1,
                    "n_query": 2,
                    "episodes_per_epoch": 2,
                    "n_epochs": 1,
                    "val_episodes": 2,
                    "val_frequency": 1,
                    "label_smoothing": 0.0,
                    "mixed_precision": False,
                    "gradient_clip": None,
                    "resume_from": None,
                    "optimizer": {
                        "name": "adam",
                        "lr": 0.001,
                        "weight_decay": 0.0,
                        "betas": [0.9, 0.999],
                    },
                    "scheduler": {"name": "none"},
                    "early_stopping": {"enabled": False, "patience": 5, "min_delta": 0.001},
                    "checkpoint": {
                        "save_best": True,
                        "save_last": True,
                        "save_every_n_epochs": 0,
                    },
                    "sampling": {"balanced": True},
                },
                "evaluation": {
                    "strategy": "random_split",
                    "n_way": 2,
                    "k_shot": 1,
                    "n_query": 2,
                    "n_episodes": 2,
                    "confidence_threshold": 0.0,
                    "bootstrap_samples": 10,
                    "bootstrap_ci": 0.95,
                },
            }
        )

        # Build class split
        probe_ds = FewShotDataset(
            root=str(tmp_path / "data"),
            transform=get_eval_transform(64),
        )
        class_split = build_class_split(
            classes=probe_ds.classes,
            train_frac=cfg.dataset.train_split,
            val_frac=cfg.dataset.val_split,
            seed=0,
        )

        train_ds = FewShotDataset(
            root=str(tmp_path / "data"),
            transform=get_train_transform(64),
            split="train",
            class_split=class_split,
        )
        val_ds = FewShotDataset(
            root=str(tmp_path / "data"),
            transform=get_eval_transform(64),
            split="val",
            class_split=class_split,
        )

        emb_net = EmbeddingNet("resnet18", embedding_dim=64, pretrained=False)
        model = PrototypicalNetwork(emb_net)

        trainer = EpisodicTrainer(
            model=model,
            train_dataset=train_ds,
            val_dataset=val_ds,
            cfg=cfg,
            device="cpu",
        )
        results = trainer.train()

        assert "best_val_acc" in results
        assert 0.0 <= results["best_val_acc"] <= 1.0
        # Verify checkpoint was written
        assert (ckpt_dir / "checkpoint_last.pt").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Direct run
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "pytest", __file__, "-v", "--tb=short"],
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    sys.exit(result.returncode)
