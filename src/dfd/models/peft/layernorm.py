"""LayerNorm-only PEFT (LOCKED default): freeze everything except LayerNorm gains and biases plus the linear head."""
from __future__ import annotations

import torch.nn as nn


def apply_layernorm_peft(model: nn.Module, backbone: nn.Module, head: nn.Module) -> dict:
    """Freeze all of `model`, then unfreeze every nn.LayerNorm in `backbone` (weight and bias) and all of `head`.

    Returns a report: counts and the sorted parameter names that are trainable.
    """
    model.requires_grad_(False)
    for m in backbone.modules():
        if isinstance(m, nn.LayerNorm):
            m.requires_grad_(True)
    head.requires_grad_(True)
    return trainable_report(model, backbone, head)


def trainable_report(model: nn.Module, backbone: nn.Module, head: nn.Module) -> dict:
    ln_ids = {id(p) for m in backbone.modules() if isinstance(m, nn.LayerNorm) for p in m.parameters()}
    head_ids = {id(p) for p in head.parameters()}
    names = sorted(n for n, p in model.named_parameters() if p.requires_grad)
    train = [p for p in model.parameters() if p.requires_grad]
    return {
        "mode": "layernorm",
        "trainable": sum(p.numel() for p in train),
        "total": sum(p.numel() for p in model.parameters()),
        "layernorm_trainable": sum(p.numel() for p in train if id(p) in ln_ids),
        "head_trainable": sum(p.numel() for p in train if id(p) in head_ids),
        "other_trainable": sum(p.numel() for p in train if id(p) not in ln_ids and id(p) not in head_ids),
        "trainable_names": names,
    }
