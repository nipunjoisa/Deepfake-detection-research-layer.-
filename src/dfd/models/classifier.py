"""Video classifier: CLIP ViT-B/16 vision tower + linear head, logits mean-pooled over a clip's 8 frames.

The temporal module is TBD (decided in Phase 2); mean-pooling of per-frame logits is the neutral placeholder the
harness uses. Head init is all zeros, so the initial loss is exactly ln 2 and does not depend on a seed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dfd.models.clip_backbone import build_visual
from dfd.models.peft import apply_peft


class VideoClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, embed_dim: int = 512):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(embed_dim, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """clips [B, T, 3, 224, 224] -> video logits [B] (fake = positive)."""
        b, t = clips.shape[:2]
        emb = self.backbone(clips.flatten(0, 1))                       # [B*T, 512]
        return self.head(emb).view(b, t).mean(dim=1)

    def set_grad_checkpointing(self, on: bool) -> None:
        self.backbone.set_grad_checkpointing(on)


def build_classifier(model_cfg: dict | None = None):
    """-> (model, peft_report). model_cfg keys: contiguous_attn (True), pretrained ('openai' or null), peft ('layernorm'),
    grad_checkpointing (False), peft_kwargs ({}: options of the PEFT mode, e.g. effort_svd residual_rank, devfd n_fake / rank).
    A PEFT mode may attach `model.peft_aux_loss(labels)`; the trainer adds it to the BCE loss."""
    c = {"contiguous_attn": True, "pretrained": "openai", "peft": "layernorm", "grad_checkpointing": False, **(model_cfg or {})}
    backbone = build_visual(contiguous_attn=c["contiguous_attn"], pretrained=c["pretrained"])
    model = VideoClassifier(backbone)
    report = apply_peft(model, backbone, model.head, mode=c["peft"], **(c.get("peft_kwargs") or {}))
    model.set_grad_checkpointing(bool(c["grad_checkpointing"]))
    return model, report
