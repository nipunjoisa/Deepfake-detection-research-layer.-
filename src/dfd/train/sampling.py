"""Generator- and class-balanced training stream (pure function of (seed, step), so a resumed run is exact).

Each batch of B clips holds B//2 real and B - B//2 fake clips (equal expected real and fake per batch, whatever the
dataset's fake share: GenVidBench is 76.4% fake). Each fake slot first draws a generator uniformly from the training
fake generators, then a clip uniformly within that generator; each real slot draws a real clip uniformly. Draws use
numpy Generator([seed, step, slot]), i.e. sampling with replacement; `epoch` = step // steps_per_epoch (nominal epoch
= len(train) // B steps) is only used for the live-degradation seed.
"""
from __future__ import annotations

import numpy as np
from torch.utils.data import Dataset


class BalancedStream(Dataset):
    def __init__(self, base, batch_clips: int, seed: int, start_step: int, n_steps: int, generator_col: str = "generator_or_method"):
        self.base, self.B, self.seed, self.start, self.n = base, int(batch_clips), int(seed), int(start_step), int(n_steps)
        df = base.df
        lab = df.label.values
        self.real_idx = np.flatnonzero(lab == "real")
        gens = df[generator_col].values
        self.gen_names = sorted({g for g, l in zip(gens, lab) if l == "fake"})
        self.fake_by_gen = [np.flatnonzero((gens == g) & (lab == "fake")) for g in self.gen_names]
        if len(self.real_idx) == 0 or not self.gen_names:
            raise ValueError("balanced sampling needs both real and fake training clips")
        self.spe = max(len(df) // self.B, 1)

    def __len__(self) -> int:
        return self.n * self.B

    def index_of(self, step: int, slot: int) -> int:
        rng = np.random.default_rng([self.seed, step, slot])
        if slot < self.B // 2:
            return int(self.real_idx[rng.integers(len(self.real_idx))])
        pool = self.fake_by_gen[rng.integers(len(self.fake_by_gen))]
        return int(pool[rng.integers(len(pool))])

    def __getitem__(self, j: int) -> dict:
        step, slot = divmod(self.start * self.B + j, self.B)
        epoch = step // self.spe
        item = self.base.get(self.index_of(step, slot), epoch)
        item["step"], item["epoch"] = step, epoch
        return item
