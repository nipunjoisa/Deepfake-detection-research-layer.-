"""Parameter-efficient fine-tuning modes. Default and only implemented mode: 'layernorm' (LOCKED)."""
from __future__ import annotations

import torch.nn as nn

from dfd.models.peft.devfd import apply_devfd_peft
from dfd.models.peft.effort_svd import apply_effort_svd_peft
from dfd.models.peft.layernorm import apply_layernorm_peft, trainable_report

PEFT_MODES = {
    "layernorm": apply_layernorm_peft,
    "effort_svd": apply_effort_svd_peft,   # stub: NotImplementedError
    "devfd": apply_devfd_peft,             # stub: NotImplementedError
}


def apply_peft(model: nn.Module, backbone: nn.Module, head: nn.Module, mode: str = "layernorm", **kwargs) -> dict:
    if mode not in PEFT_MODES:
        raise ValueError(f"unknown PEFT mode {mode!r}; choose from {sorted(PEFT_MODES)}")
    return PEFT_MODES[mode](model, backbone, head, **kwargs)


__all__ = ["apply_peft", "trainable_report", "PEFT_MODES", "apply_layernorm_peft", "apply_effort_svd_peft", "apply_devfd_peft"]
