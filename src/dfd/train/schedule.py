"""Learning-rate schedule: linear warmup then cosine decay, as a pure function of the step (so resume is exact)."""
from __future__ import annotations

import math


def lr_factor(step: int, total_steps: int, warmup_steps: int = 0, min_ratio: float = 0.0, kind: str = "cosine") -> float:
    """Multiplier on the base learning rate for optimizer step `step` (0-based: the update made at step index `step`).

    warmup: factor rises linearly from 1/warmup at step 0 to 1 at step warmup-1; then
    cosine:  factor = min_ratio + (1 - min_ratio) * 0.5 * (1 + cos(pi * t)), t = (step - warmup) / (total - warmup) in [0, 1];
    constant: 1 after warmup.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if kind == "constant" or total_steps <= warmup_steps:
        return 1.0
    t = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))
