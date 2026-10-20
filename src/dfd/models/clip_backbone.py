"""CLIP ViT-B/16 vision backbone (open_clip 3.3.0, OpenAI weights) with a contiguous-layout self-attention.

Why: open_clip builds `nn.MultiheadAttention(batch_first=True)`. Outside PyTorch's fused eval fast path (i.e. in
training, under autocast, or whenever a parameter requires grad) MHA transposes the input to (L, N, D) and the QKV
`linear` then runs on a non-contiguous tensor, which becomes a batched matmul over the sequence
(reports/a2-fp16-diagnosis.md, section 4). `ContiguousMHA` computes the same function with contiguous tensors and
`F.scaled_dot_product_attention`, reusing the original parameter tensors (same names, same values), so
checkpoints and state_dicts are interchangeable with stock open_clip.

Mathematically identical to `nn.MultiheadAttention` self-attention without dropout, mask-free (the vision tower
uses no attention mask). Differences are floating-point reordering only (see tests/test_clip_backbone.py).

DEFAULT (ruling 2026-10-20, Prompt 15): `build_visual()` / `dfd.models.build_backbone()` returns the contiguous-attention
backbone. Pass `contiguous_attn=False` to get stock open_clip for comparisons. The MacBook (MPS) uses it now
(reports/m3-attn-layout.md). The ASUS adopts it only after its own CUDA equivalence and speed tests
(tests/test_clip_backbone.py on CUDA, plus the a2 benchmark with this module instead of the scratch script).
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_NAME = "ViT-B-16-quickgelu"   # OpenAI CLIP ViT-B/16 uses QuickGELU
PRETRAINED = "openai"


class ContiguousMHA(nn.Module):
    """Drop-in replacement for a batch_first self-attention `nn.MultiheadAttention` (no dropout, no mask)."""

    def __init__(self, mha: nn.MultiheadAttention):
        super().__init__()
        if not mha.batch_first or not mha._qkv_same_embed_dim or mha.dropout != 0.0:
            raise ValueError("expected batch_first self-attention with packed in_proj and no dropout")
        if mha.bias_k is not None or mha.add_zero_attn:
            raise ValueError("bias_k / add_zero_attn not supported")
        self.embed_dim, self.num_heads = mha.embed_dim, mha.num_heads
        self.head_dim = mha.embed_dim // mha.num_heads
        self.batch_first = True
        self.in_proj_weight = mha.in_proj_weight          # shared Parameter, (3D, D)
        self.in_proj_bias = mha.in_proj_bias              # shared Parameter, (3D,)
        self.out_proj = mha.out_proj                      # shared Linear

    def forward(self, query, key=None, value=None, need_weights=False, attn_mask=None, **_):
        if attn_mask is not None:
            raise ValueError("ContiguousMHA is for the mask-free vision tower")
        if key is not None and key is not query or value is not None and value is not query:
            raise ValueError("self-attention only")
        n, l, d = query.shape
        qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)            # (N, L, 3D), contiguous GEMM
        qkv = qkv.view(n, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)  # (3, N, H, L, hd)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])            # (N, H, L, hd)
        out = out.transpose(1, 2).reshape(n, l, d)
        return self.out_proj(out), None


def patch_attention(visual: nn.Module) -> int:
    """Replace every resblock's MHA in an open_clip VisionTransformer. Returns the number of blocks patched."""
    n = 0
    for blk in visual.transformer.resblocks:
        if isinstance(blk.attn, nn.MultiheadAttention):
            blk.attn = ContiguousMHA(blk.attn)
            n += 1
    return n


def default_cache_dir() -> str:
    root = os.environ.get("DFD_DATA_ROOT")
    if not root:
        cfg = Path(__file__).resolve().parents[3] / "configs" / "paths.yaml"
        for line in cfg.read_text().splitlines():
            if line.strip().startswith("data_root:"):
                root = line.split(":", 1)[1].strip().strip('"')
    return str(Path(root) / "scratch" / "hf_cache")


def build_visual(contiguous_attn: bool = True, pretrained: str | None = PRETRAINED, cache_dir: str | None = None):
    """CLIP ViT-B/16 vision tower (fp32)."""
    import open_clip

    model = open_clip.create_model(MODEL_NAME, pretrained=pretrained, cache_dir=cache_dir or default_cache_dir())
    visual = model.visual
    del model
    if contiguous_attn:
        assert patch_attention(visual) == 12
    return visual


def set_layernorm_trainable(visual: nn.Module) -> int:
    """Freeze everything except LayerNorm parameters (the default PEFT, LOCKED). Returns trainable count."""
    visual.requires_grad_(False)
    for m in visual.modules():
        if isinstance(m, nn.LayerNorm):
            m.requires_grad_(True)
    return sum(p.numel() for p in visual.parameters() if p.requires_grad)
