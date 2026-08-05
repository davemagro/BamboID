"""Backbone factory and EmbeddingNet wrapper.

Backbones are swappable via the ``backbone`` config key. The output is always
a fixed-dimensional embedding vector, ready for prototype computation.

Supported backbones (Week 1-2 benchmarking targets):
    - resnet18
    - resnet34
    - resnet50
    - mobilenet_v3_large
    - efficientnet_b0
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torchvision.models as tvm


_BACKBONE_FEATURE_DIMS: Dict[str, int] = {
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "mobilenet_v3_large": 960,
    "efficientnet_b0": 1280,
    "dino_vits16": 384,
    "dino_vitb16": 768,
    "dinov2_vits14": 384,
    "dinov3_vitb16": 768,
    "dinov3_vits16": 384,
}


class _HFViTWrapper(nn.Module):
    """Thin wrapper that makes a HuggingFace ViT model accept a plain image
    tensor (B, C, H, W) and return a 384/768-dim feature vector.

    Two pooling modes:
    - CLS (default): returns last_hidden_state[:, 0] — the global CLS token.
    - Attention pooling: weighted average of patch tokens using the CLS→patch
      attention from the last transformer block, averaged across heads.  Patch
      tokens get higher weight when they are salient (foreground), reducing the
      influence of background on the embedding.  Requires output_attentions=True
      which adds a small overhead (~5–10 ms on CPU).
    """

    def __init__(self, hf_model: nn.Module, attention_pooling: bool = False) -> None:
        super().__init__()
        self.model = hf_model
        self.attention_pooling = attention_pooling
        # DINOv3 prepends register tokens between CLS and patch tokens.
        cfg = getattr(hf_model, "config", None)
        self._n_registers: int = int(getattr(cfg, "num_register_tokens", 0)) if cfg else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.attention_pooling:
            return self.model(pixel_values=x).last_hidden_state[:, 0]

        out = self.model(pixel_values=x, output_attentions=True)
        # Token layout: [CLS(0), reg_1..reg_R, patch_1..patch_N]
        patch_start = 1 + self._n_registers
        patch_feats = out.last_hidden_state[:, patch_start:, :]   # (B, N, D)

        # Last-layer CLS→patch attention averaged across heads → softmax weights
        attn = out.attentions[-1]                                  # (B, heads, T, T)
        attn_weights = attn[:, :, 0, patch_start:].mean(dim=1)    # (B, N)
        attn_weights = attn_weights.softmax(dim=-1).unsqueeze(-1)  # (B, N, 1)

        return (attn_weights * patch_feats).sum(dim=1)             # (B, D)


def build_backbone(
    name: str,
    pretrained: bool = True,
    attention_pooling: bool = False,
) -> tuple[nn.Module, int]:
    """Instantiate a backbone and return (backbone, feature_dim).

    The backbone's classification head is removed; output is a feature
    vector from the global average-pooled penultimate layer.

    Args:
        name: Backbone identifier (see module docstring for options).
        pretrained: Load ImageNet-1k weights when True.
        attention_pooling: For HuggingFace ViT backbones (dinov3_*), use
            attention-weighted patch pooling instead of the plain CLS token.
            Ignored for CNN and torch.hub ViT backbones.

    Returns:
        Tuple of (backbone_module, output_feature_dim).

    Raises:
        ValueError: If ``name`` is not a supported backbone.
    """
    weights_arg = "DEFAULT" if pretrained else None

    if name == "resnet18":
        model = tvm.resnet18(weights=weights_arg)
        model.fc = nn.Identity()
        feat_dim = 512
    elif name == "resnet34":
        model = tvm.resnet34(weights=weights_arg)
        model.fc = nn.Identity()
        feat_dim = 512
    elif name == "resnet50":
        model = tvm.resnet50(weights=weights_arg)
        model.fc = nn.Identity()
        feat_dim = 2048
    elif name == "mobilenet_v3_large":
        model = tvm.mobilenet_v3_large(weights=weights_arg)
        # MobileNetV3 classifier: [Linear(960,1280), Hardswish, Dropout, Linear]
        model.classifier = nn.Identity()
        feat_dim = 960
    elif name == "efficientnet_b0":
        model = tvm.efficientnet_b0(weights=weights_arg)
        model.classifier = nn.Identity()
        feat_dim = 1280
    elif name == "dino_vits16":
        # Self-supervised ViT-S/16 from DINO (Facebook Research).
        # Outputs 384-dim CLS token; no classification head by default.
        model = torch.hub.load(
            "facebookresearch/dino:main",
            "dino_vits16",
            pretrained=pretrained,
            verbose=False,
        )
        feat_dim = 384
    elif name == "dino_vitb16":
        # DINO v1 ViT-B/16 (Facebook Research). Base variant of the DINO family;
        # 768-dim CLS token, patch size 16 — twice the capacity of ViT-S/16.
        model = torch.hub.load(
            "facebookresearch/dino:main",
            "dino_vitb16",
            pretrained=pretrained,
            verbose=False,
        )
        feat_dim = 768
    elif name == "dinov2_vits14":
        # DINOv2 ViT-S/14 (Facebook Research). Stronger self-supervised features
        # than DINO v1; same 384-dim CLS token output, patch size 14 instead of 16.
        model = torch.hub.load(
            "facebookresearch/dinov2",
            "dinov2_vits14",
            pretrained=pretrained,
            verbose=False,
        )
        feat_dim = 384
    elif name == "dinov3_vitb16":
        # DINOv3 ViT-B/16 (Facebook Research). 768-dim CLS token, patch size 16,
        # 4 register tokens. Loaded from HuggingFace; pixel_values accepts standard
        # ImageNet-normalized tensors (same stats as the rest of this pipeline).
        from transformers import AutoModel  # type: ignore[import]

        attn_impl = "eager" if attention_pooling else "sdpa"
        hf_model = AutoModel.from_pretrained(
            "facebook/dinov3-vitb16-pretrain-lvd1689m",
            attn_implementation=attn_impl,
        )
        if not pretrained:
            hf_model.init_weights()

        model = _HFViTWrapper(hf_model, attention_pooling=attention_pooling)
        feat_dim = 768
    elif name == "dinov3_vits16":
        # DINOv3 ViT-S+/16 (Facebook Research). 384-dim CLS token, patch size 16,
        # 4 register tokens. Small variant of the DINOv3 family.
        from transformers import AutoModel  # type: ignore[import]

        # sdpa (default) doesn't return attention weights; eager does.
        attn_impl = "eager" if attention_pooling else "sdpa"
        hf_model = AutoModel.from_pretrained(
            "facebook/dinov3-vits16-pretrain-lvd1689m",
            attn_implementation=attn_impl,
        )
        if not pretrained:
            hf_model.init_weights()

        model = _HFViTWrapper(hf_model, attention_pooling=attention_pooling)
        feat_dim = 384
    else:
        supported = sorted(_BACKBONE_FEATURE_DIMS)
        raise ValueError(
            f"Unknown backbone '{name}'. Supported: {supported}"
        )

    return model, feat_dim


class EmbeddingNet(nn.Module):
    """Backbone + optional projection head that outputs L2-normalized embeddings.

    Args:
        backbone_name: Backbone identifier passed to ``build_backbone``.
        embedding_dim: Dimensionality of the output embedding space.
        pretrained: Load pretrained backbone weights.
        dropout: Dropout rate applied before the projection linear layer.
        freeze_backbone: If True, backbone weights are frozen (only projection
            head is trained). Useful for linear probing baselines.
        use_projection_head: If False, skip the projection and return the raw
            backbone feature (embedding_dim is ignored; actual dim is returned).

    Forward input:
        x: ``(B, C, H, W)`` image tensor.

    Forward output:
        Embedding tensor ``(B, embedding_dim)``, L2-normalized.
    """

    def __init__(
        self,
        backbone_name: str = "resnet18",
        embedding_dim: int = 512,
        pretrained: bool = True,
        dropout: float = 0.1,
        freeze_backbone: bool = False,
        use_projection_head: bool = True,
        attention_pooling: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.embedding_dim = embedding_dim

        self.backbone, feat_dim = build_backbone(
            backbone_name, pretrained, attention_pooling=attention_pooling
        )

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        if use_projection_head:
            self.head: nn.Module = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(feat_dim, embedding_dim),
                nn.BatchNorm1d(embedding_dim),
                nn.ReLU(inplace=True),
                nn.Linear(embedding_dim, embedding_dim),
            )
        else:
            self.head = nn.Identity()
            self.embedding_dim = feat_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode images to L2-normalized embeddings.

        Args:
            x: Image batch of shape ``(B, C, H, W)``.

        Returns:
            Normalized embeddings of shape ``(B, embedding_dim)``.
        """
        features = self.backbone(x)
        embeddings = self.head(features)
        return nn.functional.normalize(embeddings, p=2, dim=1)

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return only the parameters that require gradients."""
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_count(self) -> Dict[str, int]:
        """Return dict with total and trainable parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def __repr__(self) -> str:
        counts = self.parameter_count()
        return (
            f"EmbeddingNet(backbone={self.backbone_name!r}, "
            f"embedding_dim={self.embedding_dim}, "
            f"params={counts['total']:,}, "
            f"trainable={counts['trainable']:,})"
        )
