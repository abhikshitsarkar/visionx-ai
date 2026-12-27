"""The VisionX AI v2 network: a pretrained image backbone with a one-logit head.

The default backbone is SigLIP ViT-B/16 (Apache-2.0 weights). Models built on CLIP/SigLIP-style
features generalise to unseen image generators much better than small CNNs trained from scratch,
which is the main weakness of the v1 baseline.
"""

from __future__ import annotations

import torch
from torch import nn

DEFAULT_BACKBONE = "vit_base_patch16_siglip_224.webli"


class VisionXNet(nn.Module):
    def __init__(self, backbone: str = DEFAULT_BACKBONE, pretrained: bool = True, dropout: float = 0.1):
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        width = self.backbone.num_features
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1))
        # Calibration: score = sigmoid(logit / temperature). Learned after training.
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(images)).squeeze(1)

    def data_config(self) -> dict:
        import timm

        cfg = timm.data.resolve_model_data_config(self.backbone)
        return {"mean": list(cfg["mean"]), "std": list(cfg["std"]), "size": int(cfg["input_size"][-1])}

    def freeze_backbone(self, trainable_blocks: int = 0) -> None:
        """Freeze the backbone, leaving the last `trainable_blocks` transformer/conv stages free."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        if trainable_blocks <= 0:
            return
        blocks = getattr(self.backbone, "blocks", None) or getattr(self.backbone, "stages", None)
        if blocks is None:
            for p in self.backbone.parameters():
                p.requires_grad = True
            return
        for block in list(blocks)[-trainable_blocks:]:
            for p in block.parameters():
                p.requires_grad = True
        for name in ("norm", "fc_norm", "attn_pool", "head_drop"):
            module = getattr(self.backbone, name, None)
            if isinstance(module, nn.Module):
                for p in module.parameters():
                    p.requires_grad = True
