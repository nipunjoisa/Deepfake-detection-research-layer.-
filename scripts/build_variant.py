"""Normalisation variants of the S1 pixel master (Prompt 13 Step E; PRELIMINARY; not recipe r1).

N1: before the 224 stretch, scale each frame so its short side is 256 (cv2.INTER_AREA), then PIL bicubic 224x224.
N2: N1 plus a common re-encode of the whole video before sampling:
    ffmpeg -i in -map 0:v:0 -an -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -fps_mode passthrough out.mp4
Same frame-index and timestamp rule as r1 (floor linspace over decoded frames, pts - stream start).
python scripts/build_variant.py --variant N1|N2 [--subset N --seed 0] [--workers 6] [--limit K (timing trial)]
Outputs (not in git): pixels/GenVidBench/<variant>/..., manifests/s1_<variant>.parquet, manifests/s1_<variant>_log.json
Re-encoded videos (N2) go to scratch/extract/s1_reenc/ and are deleted only after the outputs are verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
EXTRACT = ROOT / "scratch" / "extract" / "s1"
REENC = ROOT / "scratch" / "extract" / "s1_reenc"
X264 = ["-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p"]


def h(sid):
    return hashlib.sha1(sid.encode()).hexdigest()


def work(args):
    row, variant = args
    src = EXTRACT / Path(row["archive"]).stem / row["member_path"]
    rec = {"sample_id": row["sample_id"]}
    try:
        t0 = time.perf_counter()
        if variant == "N2":
            REENC.mkdir(parents=True, exist_ok=True)
            enc = REENC / f"{h(row['sample_id'])}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(src), "-map", "0:v:0", "-an", *X264,
                            "-fps_mode", "passthrough", str(enc)], check=True)
            rec["reencode_sec"] = time.perf_counter() - t0
            rec["reenc_bytes"] = enc.stat().st_size
            src = enc
        t1 = time.perf_counter()
        r = sample_video(src, "pyav", pre_short_side=256)
        blob = encode_pixels(r["pixels"], "png")
        out = ROOT / "pixels" / "GenVidBench" / variant / h(row["sample_id"])[:2] / f"{h(row['sample_id'])}.png"
        out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(blob)
        rec.update({"pixel_path": str(out.relative_to(ROOT)), "pixel_bytes": len(blob), "sample_sec": time.perf_counter() - t1,
                    "total_sec": time.perf_counter() - t0, "n_decoded": r["n_decoded"], "frame_indices": r["frame_indices"],
                    "frame_timestamps": r["frame_timestamps"]})
    except Exception as e:  # noqa: BLE001
        rec["error"] = repr(e)[:300]
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True, choices=["N1", "N2"])
    ap.add_argument("--subset", type=int, default=0); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    m = pd.read_parquet(ROOT / "manifests" / "s1.parquet")
    if a.subset:   # seeded, balanced over the 10 strata
        m = m.groupby("generator_or_method", group_keys=False).apply(lambda g: g.sample(a.subset // 10, random_state=a.seed)).reset_index(drop=True)
    if a.limit:
        m = m.sample(a.limit, random_state=a.seed).reset_index(drop=True)
    t0 = time.time()
    with ProcessPoolExecutor(min(a.workers, 6)) as ex:
        res = list(ex.map(work, [(r, a.variant) for r in m.to_dict("records")], chunksize=2))
    wall = time.time() - t0
    R = pd.DataFrame(res)
    errs = R[R.get("error").notna()] if "error" in R else R.iloc[0:0]
    ok = R[R.get("error").isna()] if "error" in R else R
    # verification against r1: same frame indices and timestamps (N1 must match exactly; N2 is a re-encode)
    base = m.set_index("sample_id")
    same_idx = sum(list(base.loc[s, "frame_indices"]) == list(fi) for s, fi in zip(ok.sample_id, ok.frame_indices))
    max_ts = max(float(np.max(np.abs(np.array(base.loc[s, "frame_timestamps"]) - np.array(ft)))) for s, ft in zip(ok.sample_id, ok.frame_timestamps))
    shapes_ok = sum(decode_pixels((ROOT / p).read_bytes(), "png").shape == (8, 224, 224, 3) for p in ok.pixel_path)
    out = m[m.sample_id.isin(ok.sample_id)].drop(columns=["pixel_path", "pixel_bytes"]).merge(ok[["sample_id", "pixel_path", "pixel_bytes"]], on="sample_id")
    out["extraction_recipe_version"] = f"r1+{a.variant}"
    if not a.limit:
        out.to_parquet(ROOT / "manifests" / f"s1_{a.variant}.parquet", index=False)
    log = {"variant": a.variant, "videos": len(m), "ok": len(ok), "errors": errs.to_dict("records")[:10], "workers": min(a.workers, 6),
           "wall_sec": round(wall, 1), "videos_per_sec": round(len(ok) / wall, 2), "x264": X264 if a.variant == "N2" else None,
           "same_frame_indices_as_r1": int(same_idx), "max_abs_timestamp_diff_vs_r1": max_ts, "pixel_shape_ok": int(shapes_ok),
           "pixel_bytes_mean": float(ok.pixel_bytes.mean()), "sample_ms_median": float(ok.sample_sec.median() * 1e3),
           "total_ms_median": float(ok.total_sec.median() * 1e3), "total_worker_sec": float(ok.total_sec.sum())}
    if a.variant == "N2":
        log.update({"reencode_ms_median": float(ok.reencode_sec.median() * 1e3), "reencode_worker_sec": float(ok.reencode_sec.sum()),
                    "reencode_ms_by_stratum": (ok.merge(m[["sample_id", "generator_or_method"]]).groupby("generator_or_method").reencode_sec.median() * 1e3).round(1).to_dict(),
                    "reenc_bytes_total": int(ok.reenc_bytes.sum())})
    name = f"s1_{a.variant}_log{'_trial' if a.limit else ''}.json"
    (ROOT / "manifests" / name).write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps(log, indent=1, default=str))


if __name__ == "__main__":
    main()
