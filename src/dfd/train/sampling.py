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


def domain_key(df) -> "np.ndarray":
    """scene = GenVidBench (full-scene AI video); coco = CoCoVideo-26K (full-scene commercial-model video); face = FF++ originals and
    DF40 face forgeries."""
    if "source_dataset" not in df.columns:                  # single-domain manifests (tests, local slices)
        return np.full(len(df), "scene")
    src = df.source_dataset.values
    return np.where(src == "GenVidBench", "scene", np.where(src == "cocovideo", "coco", "face"))


class MixedStream(Dataset):
    """Fixed per-domain slots per batch (e.g. {"scene": 5, "face": 3}); within a domain each slot is real or fake with
    probability 0.5 and fakes are drawn uniformly over that domain's training generators/methods. Pure function of
    (seed, step, slot), so resume is exact. Slots are ordered by the dict order of `mix`."""

    def __init__(self, base, mix: dict, seed: int, start_step: int, n_steps: int, generator_col: str = "generator_or_method"):
        self.base, self.seed, self.start, self.n = base, int(seed), int(start_step), int(n_steps)
        df = base.df
        dom, lab, gens = domain_key(df), df.label.values, df[generator_col].values
        self.slots = [d for d, k in mix.items() for _ in range(int(k))]
        self.B = len(self.slots)
        self.pools = {}
        for d in mix:
            real = np.flatnonzero((dom == d) & (lab == "real"))
            names = sorted({g for g, l, x in zip(gens, lab, dom) if l == "fake" and x == d})
            fakes = [np.flatnonzero((dom == d) & (gens == g) & (lab == "fake")) for g in names]
            if len(real) == 0 or not names:
                raise ValueError(f"domain {d} needs real and fake training clips")
            self.pools[d] = (real, fakes)
        self.spe = max(len(df) // self.B, 1)

    def __len__(self) -> int:
        return self.n * self.B

    def index_of(self, step: int, slot: int) -> int:
        real, fakes = self.pools[self.slots[slot]]
        rng = np.random.default_rng([self.seed, step, slot])
        if rng.random() < 0.5:
            return int(real[rng.integers(len(real))])
        pool = fakes[rng.integers(len(fakes))]
        return int(pool[rng.integers(len(pool))])

    def __getitem__(self, j: int) -> dict:
        step, slot = divmod(self.start * self.B + j, self.B)
        item = self.base.get(self.index_of(step, slot), step // self.spe)
        item["step"], item["epoch"] = step, step // self.spe
        return item
