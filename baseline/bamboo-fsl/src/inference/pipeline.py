"""Inference pipeline for bamboo species identification.

Designed for deployment on Raspberry Pi CM5 with Camera Module 3.
Pi-specific camera capture is stubbed out; the rest of the pipeline is
fully functional on any platform.

Target: ≤30 second total inference time on Pi CM5.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from src.data.transforms import get_eval_transform
from src.models.prototypical_network import PrototypicalNetwork
from src.models.prototype_registry import PrototypeRegistry
from src.utils.checkpointing import load_model_weights_only

logger = logging.getLogger(__name__)


class BambooInferencePipeline:
    """End-to-end inference pipeline for bamboo species identification.

    Wraps:
      - Model loading from checkpoint
      - Image preprocessing
      - Prototype registry for pre-trained and novel species
      - Classification with confidence thresholding
      - Novel species registration from support images

    Args:
        checkpoint_path: Path to .pt checkpoint file.
        registry_path: Path to species prototype registry JSON.
            If None, starts with empty registry.
        model: Pre-initialized model (skips checkpoint loading if provided).
        device: Inference device ('cpu', 'cuda', or 'mps').
        confidence_threshold: Min softmax probability to accept a prediction.
            Below this, the image is classified as '__unknown__'.
        image_size: Input image size expected by the model.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        registry_path: Optional[str | Path] = None,
        model: Optional[PrototypicalNetwork] = None,
        device: str = "cpu",
        confidence_threshold: float = 0.7,
        image_size: int = 224,
    ) -> None:
        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold
        self.transform = get_eval_transform(image_size)

        # Load or accept model
        if model is not None:
            self.model = model.to(self.device).eval()
        elif checkpoint_path is not None:
            from src.models.backbone import EmbeddingNet
            emb_net = EmbeddingNet()
            self.model = PrototypicalNetwork(emb_net)
            load_model_weights_only(checkpoint_path, self.model, device=device)
            self.model.to(self.device).eval()
        else:
            raise ValueError("Either model or checkpoint_path must be provided.")

        embedding_dim = self.model.embedding_net.embedding_dim

        # Load or create registry
        if registry_path is not None and Path(registry_path).exists():
            self.registry = PrototypeRegistry.load(registry_path, device=device)
        else:
            self.registry = PrototypeRegistry(
                embedding_dim=embedding_dim, device=device
            )
        logger.info(
            f"Pipeline ready: {len(self.registry)} species, "
            f"device={device}, threshold={confidence_threshold}"
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_from_image(
        self,
        image: Image.Image,
        top_k: int = 3,
    ) -> Tuple[List[str], List[float], float]:
        """Classify a single PIL image.

        Args:
            image: RGB PIL Image.
            top_k: Number of top predictions to return.

        Returns:
            Tuple of (species_names, confidences, inference_time_seconds).
        """
        if not self.registry:
            raise RuntimeError("Registry is empty. Add species before predicting.")

        t0 = time.perf_counter()

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            embedding = self.model.embedding_net(tensor).squeeze(0)

        names, probs = self.registry.classify(
            embedding,
            confidence_threshold=self.confidence_threshold,
            top_k=top_k,
        )
        elapsed = time.perf_counter() - t0

        return names, [float(p) for p in probs], elapsed

    def predict_from_path(
        self,
        image_path: str | Path,
        top_k: int = 3,
    ) -> Tuple[List[str], List[float], float]:
        """Classify an image from file path.

        Args:
            image_path: Path to image file.
            top_k: Number of top predictions.

        Returns:
            Tuple of (species_names, confidences, inference_time_seconds).
        """
        image = Image.open(image_path).convert("RGB")
        return self.predict_from_image(image, top_k=top_k)

    # ------------------------------------------------------------------
    # Novel species registration
    # ------------------------------------------------------------------

    def register_species(
        self,
        species_name: str,
        support_images: List[Image.Image],
        notes: str = "",
    ) -> None:
        """Register a new species from support images.

        Embeddings are computed and averaged into a prototype, then stored
        in the registry. No retraining required.

        Args:
            species_name: Name for the new species.
            support_images: List of PIL Images (recommend 5–20 diverse images).
            notes: Optional annotation (location, collector, date, etc.).
        """
        if len(support_images) < 1:
            raise ValueError("At least one support image is required.")

        embeddings = []
        with torch.no_grad():
            for img in support_images:
                tensor = self.transform(img).unsqueeze(0).to(self.device)
                emb = self.model.embedding_net(tensor).squeeze(0)
                embeddings.append(emb)

        support_tensor = torch.stack(embeddings)

        if species_name in self.registry:
            self.registry.update_novel(species_name, support_tensor)
            logger.info(
                f"Updated existing novel species '{species_name}' "
                f"with {len(support_images)} additional images."
            )
        else:
            self.registry.register_novel(species_name, support_tensor, notes=notes)
            logger.info(
                f"Registered new species '{species_name}' "
                f"with {len(support_images)} support images."
            )

    def save_registry(self, path: str | Path) -> None:
        """Persist the current registry to disk.

        Args:
            path: Destination JSON path.
        """
        self.registry.save(path)

    # ------------------------------------------------------------------
    # Pi Camera stub
    # ------------------------------------------------------------------

    def capture_and_predict(self, top_k: int = 3) -> Tuple[List[str], List[float], float]:
        """Capture an image from the Raspberry Pi Camera Module 3 and classify.

        **Stub implementation.** Replace the capture logic below with actual
        picamera2 code when deploying to Pi CM5.

        Example Pi implementation::

            from picamera2 import Picamera2
            cam = Picamera2()
            cam.configure(cam.create_still_configuration())
            cam.start()
            array = cam.capture_array()
            cam.stop()
            image = Image.fromarray(array).convert("RGB")

        Returns:
            Tuple of (species_names, confidences, inference_time_seconds).
        """
        raise NotImplementedError(
            "Pi camera capture is not implemented in this environment. "
            "Use predict_from_image() or predict_from_path() instead."
        )

    # ------------------------------------------------------------------
    # Info
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"BambooInferencePipeline("
            f"n_species={len(self.registry)}, "
            f"device={self.device}, "
            f"threshold={self.confidence_threshold})"
        )
