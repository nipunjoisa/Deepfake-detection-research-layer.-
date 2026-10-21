"""DevFD PEFT: ABLATION CANDIDATE, NOT IMPLEMENTED (stub hook)."""
from __future__ import annotations

import torch.nn as nn


def apply_devfd_peft(model: nn.Module, backbone: nn.Module, head: nn.Module, **kwargs) -> dict:
    raise NotImplementedError("DevFD PEFT is an ablation candidate (CLAUDE.md); it is not implemented in the Phase 2 harness yet")
