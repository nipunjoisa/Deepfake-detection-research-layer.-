"""Frozen CLIP ViT-B/16 embedding cache for the whole r1 pixel master (FROZEN-BACKBONE WORK ONLY; Correction C-1:
never train PEFT on these). Resumable and checkpointed.

python scripts/embed_cache.py build          # GenVidBench r1 (labelled + 6.7m) then DF40 r1 (full frame + 256x256)
python scripts/embed_cache.py manifest       # write the shard manifest (in git) from the shard sidecars
r2 / other caches (env overrides): DFD_EMB_MANIFEST=manifests/n2.parquet DFD_EMB_NAME=clip_vitb16_frozen_n2 python scripts/embed_cache.py build

Backbone: dfd.models.build_backbone() (contiguous attention, OpenAI weights), fp32, MPS, eval, no_grad.
Input: stored uint8 224x224 RGB / 255, CLIP mean/std. Output per video: the 8 per-frame image embeddings
(512-d, NOT L2-normalised), stored float16.
Layout ($DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_r1/, not in git):
  shard_NNNNN.npy   float16 (n_videos, 8, 512), rows in sidecar order
  shard_NNNNN.json  {"sample_ids": [...], "sha256": ..., "shape": [...], "dataset": ...}
A shard is skipped on restart only if the .npy exists, its shape matches and its SHA-256 equals the sidecar's.
Shard manifest (in git, gzipped JSON): reports/data/clip_vitb16_frozen_r1_shards.json.gz (shard -> sample_ids, sha256, shape).
"""
from __future__ import annotations

import hashlib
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
NAME = os.environ.get("DFD_EMB_NAME", "clip_vitb16_frozen_r1")
SRC_MANIFEST = os.environ.get("DFD_EMB_MANIFEST")          # one manifest instead of the r1 GenVidBench + DF40 pair
OUT = ROOT / "embeddings" / NAME
REPO_MANIFEST = Path(__file__).resolve().parents[1] / "reports" / "data" / f"{NAME}_shards.json.gz"
SHARD = 2000
BATCH_VIDEOS = 8
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def videos() -> pd.DataFrame:
    if SRC_MANIFEST:
        v = pd.read_parquet(ROOT / SRC_MANIFEST, columns=["sample_id", "pixel_path", "source_dataset"]).rename(columns={"source_dataset": "dataset"})
        return v.sort_values(["dataset", "sample_id"]).reset_index(drop=True)      # fixed order for resumable shards
    g = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet", columns=["sample_id", "pixel_path"]); g["dataset"] = "GenVidBench"
    d = pd.read_parquet(ROOT / "manifests" / "df40_r1.parquet", columns=["sample_id", "pixel_path"]); d["dataset"] = "DF40"
    return pd.concat([g, d], ignore_index=True)       # fixed order: shard k always holds the same videos


def shard_ok(k: int, ids: list[str]) -> bool:
    npy, js = OUT / f"shard_{k:05d}.npy", OUT / f"shard_{k:05d}.json"
    if not (npy.exists() and js.exists()):
        return False
    meta = json.loads(js.read_text())
    if meta["sample_ids"] != ids:
        return False
    arr = np.load(npy, mmap_mode="r")
    return list(arr.shape) == [len(ids), 8, 512] and arr.dtype == np.float16 and sha(npy) == meta["sha256"]


def cmd_build():
    OUT.mkdir(parents=True, exist_ok=True)
    v = videos()
    n_shards = (len(v) + SHARD - 1) // SHARD
    n_img = len(v) * 8
    print(f"videos {len(v):,} ({v.dataset.value_counts().to_dict()}), images {n_img:,}, "
          f"shards {n_shards}; expected cache size {len(v) * 8 * 512 * 2 / 1e9:.2f} GB fp16; at 80-87 img/s about "
          f"{n_img / 87 / 3600:.1f}-{n_img / 80 / 3600:.1f} h", flush=True)
    dev = torch.device("mps")
    model = build_backbone().to(dev).eval()
    load = lambda p: decode_pixels((ROOT / p).read_bytes(), "png")
    t_start = time.time(); last_print = t_start; done_img = 0; skipped = 0
    with ThreadPoolExecutor(6) as ex, torch.no_grad():
        for k in range(n_shards):
            part = v.iloc[k * SHARD:(k + 1) * SHARD]
            ids = list(part.sample_id)
            if shard_ok(k, ids):
                skipped += 1
                continue
            out = np.zeros((len(part), 8, 512), np.float16)
            paths = list(part.pixel_path)
            nxt = ex.submit(lambda ps: list(ex.map(load, ps)), paths[:BATCH_VIDEOS])
            for i in range(0, len(paths), BATCH_VIDEOS):
                px = np.stack(nxt.result())
                if i + BATCH_VIDEOS < len(paths):                     # prefetch the next batch while the GPU works
                    nxt = ex.submit(lambda ps: list(ex.map(load, ps)), paths[i + BATCH_VIDEOS:i + 2 * BATCH_VIDEOS])
                x = torch.from_numpy(px).reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float().div_(255)
                e = model(((x - MEAN) / STD).to(dev)).float().cpu().numpy()
                if not np.isfinite(e).all():
                    raise SystemExit(f"non-finite embedding in shard {k}")
                out[i:i + len(px)] = e.reshape(len(px), 8, 512).astype(np.float16)
                done_img += px.shape[0] * 8
                now = time.time()
                if now - last_print >= 300:
                    el = now - t_start; rate = done_img / el
                    left = (n_img - done_img - skipped * SHARD * 8) / max(rate, 1e-6)
                    print(f"{time.strftime('%F %T')} shard {k}/{n_shards} images {done_img:,} rate {rate:.1f} img/s ETA {left / 3600:.2f} h", flush=True)
                    last_print = now
            npy = OUT / f"shard_{k:05d}.npy"
            tmp = OUT / f"shard_{k:05d}.tmp.npy"
            np.save(tmp, out); os.replace(tmp, npy)
            (OUT / f"shard_{k:05d}.json").write_text(json.dumps({"sample_ids": ids, "sha256": sha(npy), "shape": list(out.shape),
                                                                "dtype": "float16", "dataset": sorted(set(part.dataset))}))
    el = time.time() - t_start
    print(f"DONE {time.strftime('%F %T')} new images {done_img:,} in {el / 3600:.2f} h = {done_img / max(el, 1e-6):.1f} img/s; shards skipped (valid) {skipped}", flush=True)
    cmd_manifest()


def cmd_manifest():
    shards = {}
    for js in sorted(OUT.glob("shard_*.json")):
        m = json.loads(js.read_text())
        shards[js.stem] = {"file": js.stem + ".npy", "sha256": m["sha256"], "shape": m["shape"], "dtype": m["dtype"],
                           "dataset": m["dataset"], "sample_ids": m["sample_ids"]}
    total = sum(s["shape"][0] for s in shards.values())
    size = sum((OUT / s["file"]).stat().st_size for s in shards.values())
    REPO_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    import gzip
    with gzip.open(REPO_MANIFEST, "wt") as fz:
        fz.write(json.dumps({"cache_dir": f"$DFD_DATA_ROOT/embeddings/{NAME}", "source_manifest": SRC_MANIFEST or "genvidbench_r1 + df40_r1", "backbone": "dfd.models.build_backbone() "
                                         "ViT-B-16-quickgelu openai, contiguous attention, fp32 MPS, eval", "embedding": "per-frame image embedding, "
                                         "not L2-normalised, float16", "recipe": "r2" if "n2" in NAME else "r1", "videos": total, "bytes": size, "shards": shards}))
    print("manifest:", len(shards), "shards,", total, "videos,", size, "bytes ->", REPO_MANIFEST)


if __name__ == "__main__":
    {"build": cmd_build, "manifest": cmd_manifest}[sys.argv[1]]()
