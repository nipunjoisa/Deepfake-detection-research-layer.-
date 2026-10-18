"""Real-data CPU cost of the live-degradation dataloader on the S1 pixel master (MacBook; PRELIMINARY).

Mirrors scripts/bench_asus.py cpu: DataLoader, batch 8 clips, persistent workers, epoch 0 warms up, median of 3
timed epochs. Differences: clips are read from the S1 PNG pixel master on disk (PNG decode is part of the cost),
800 clips stratified over the 10 S1 strata (80 each, seed 0), workers 0/2/4/6 (cap 6, overrides).
python scripts/bench_cpu_real.py --out result.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.degrade import DegradeConfig, config_to_dict, degrade_clip, make_seed  # noqa: E402
from dfd.data.sampler import decode_pixels  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


class PixelClips:
    def __init__(self, paths, cfg):
        self.paths, self.cfg, self.epoch = paths, cfg, 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        x = decode_pixels((ROOT / self.paths[i]).read_bytes(), "png")
        if self.cfg is not None:
            x, _ = degrade_clip(x, make_seed(0, self.epoch, i), self.cfg)
        return torch.from_numpy(np.ascontiguousarray(x)), i


def main():
    import torch
    from torch.utils.data import DataLoader
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--per-stratum", type=int, default=80)
    a = ap.parse_args()
    m = pd.read_parquet(ROOT / "manifests" / "s1.parquet")
    sub = m.groupby("generator_or_method", group_keys=False).apply(lambda g: g.sample(a.per_stratum, random_state=0))
    paths = list(sub.pixel_path)
    out = {"clips": len(paths), "logical_cores": os.cpu_count(), "torch_threads": torch.get_num_threads(), "configs": {}}
    cfgs = {"load_only": None, "p0.5_each": DegradeConfig(), "all_four_ops": DegradeConfig.always()}
    for name, cfg in cfgs.items():
        out["configs"][name] = {"cfg": config_to_dict(cfg) if cfg else None, "workers": {}}
        for w in (0, 2, 4, 6):
            ds = PixelClips(paths, cfg)
            dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=w, persistent_workers=w > 0, prefetch_factor=4 if w else None)
            rates = []
            for epoch in range(4):
                ds.epoch = epoch
                t0 = time.perf_counter(); n = 0
                for xb, _ in dl:
                    n += xb.shape[0]
                dt = time.perf_counter() - t0
                if epoch > 0:
                    rates.append(n / dt)
            c = statistics.median(rates)
            out["configs"][name]["workers"][w] = {"clips_per_sec": round(c, 1), "frames_per_sec": round(c * 8, 1),
                                                  "epoch_rates": [round(r, 1) for r in rates]}
            print(name, "workers", w, out["configs"][name]["workers"][w], flush=True)
            del dl
    # single-process per-op cost on 80 clips
    from dfd.data import degrade as dg
    clips = [decode_pixels((ROOT / p).read_bytes(), "png") for p in paths[:: max(1, len(paths) // 80)][:80]]
    cfg = DegradeConfig.always(); op_ms = {}
    t0 = time.perf_counter()
    for p in paths[:80]:
        decode_pixels((ROOT / p).read_bytes(), "png")
    op_ms["png_read_decode"] = round((time.perf_counter() - t0) / 80 * 1000, 2)
    for op, fn in (("blur", lambda c, p: [dg._blur(f, p["blur_sigma"]) for f in c]),
                   ("resize", lambda c, p: [dg._resize(f, p["resize_scale"], p["resize_down"], p["resize_up"]) for f in c]),
                   ("noise", lambda c, p: [dg._noise(f, p["noise_sigma"], np.random.default_rng(1)) for f in c]),
                   ("jpeg", lambda c, p: [dg._jpeg(f, p["jpeg_quality"]) for f in c])):
        t0 = time.perf_counter()
        for i, c in enumerate(clips):
            fn(c, dg.sample_params(i, cfg))
        op_ms[op] = round((time.perf_counter() - t0) / len(clips) * 1000, 2)
    t0 = time.perf_counter()
    for i, c in enumerate(clips):
        degrade_clip(c, i, cfg)
    op_ms["all_four_total"] = round((time.perf_counter() - t0) / len(clips) * 1000, 2)
    out["ms_per_clip_single_process"] = op_ms
    print(op_ms)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
