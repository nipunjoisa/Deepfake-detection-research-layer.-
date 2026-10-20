"""Frozen CLIP ViT-B/16 embeddings of a pixel master (forward only, fp32, MPS). PRELIMINARY.

python scripts/embed_pixels.py --manifest <s1 parquet with pixel_path> --variant N0 [--pixel-root DIR]
Backbone: dfd.models.build_backbone() (contiguous attention, OpenAI weights). Input: the stored uint8 224x224 RGB
frames, /255, CLIP mean/std normalisation (no further resize). Output (not in git):
  $DFD_DATA_ROOT/embeddings/s1_<variant>.npy        float32 (n_videos, 8, 512), rows in manifest order
  $DFD_DATA_ROOT/embeddings/s1_<variant>.ids.json   sample_ids in the same order + timing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.sampler import decode_pixels  # noqa: E402
from dfd.models import build_backbone  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--variant", required=True)
    ap.add_argument("--pixel-root", default=str(ROOT)); ap.add_argument("--videos-per-batch", type=int, default=8)
    a = ap.parse_args()
    m = pd.read_parquet(a.manifest)
    dev = torch.device("mps")
    model = build_backbone().to(dev).eval()
    ids, n = list(m.sample_id), len(m)
    out = np.zeros((n, 8, 512), np.float32)
    root = Path(a.pixel_root)
    load = lambda p: decode_pixels((root / p).read_bytes(), p.rsplit(".", 1)[1])
    t_load = t_fwd = 0.0
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for i in range(0, n, a.videos_per_batch):
            s = time.perf_counter()
            px = np.stack(list(ex.map(load, m.pixel_path.iloc[i:i + a.videos_per_batch])))   # (b, 8, 224, 224, 3)
            t_load += time.perf_counter() - s
            s = time.perf_counter()
            x = torch.from_numpy(px).reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float().div_(255)
            x = ((x - MEAN) / STD).to(dev)
            e = model(x)
            torch.mps.synchronize()
            out[i:i + len(px)] = e.reshape(len(px), 8, 512).cpu().numpy()
            t_fwd += time.perf_counter() - s
    wall = time.time() - t0
    d = ROOT / "embeddings"; d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"s1_{a.variant}.npy", out)
    meta = {"variant": a.variant, "n": n, "sample_ids": ids, "wall_sec": round(wall, 1), "load_sec": round(t_load, 1),
            "forward_sec": round(t_fwd, 1), "ms_per_video": round(wall / n * 1e3, 1), "finite": bool(np.isfinite(out).all())}
    (d / f"s1_{a.variant}.ids.json").write_text(json.dumps(meta))
    print({k: v for k, v in meta.items() if k != "sample_ids"})


if __name__ == "__main__":
    main()
