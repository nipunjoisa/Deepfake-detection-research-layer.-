"""Build a STAND-IN dev slice ("LocalV1") in the r1 pixel-master format from the V1 videos on the ASUS.

Why: the real slice S1 (2,800 GenVidBench videos) exists only on the MacBook and cannot be rebuilt here (its source
archives are ~194 GB). The training harness only needs an r1 pixel master plus a manifest, so this slice lets it be
tested on the ASUS with the repo's own sampler and writers. It is NOT S1 and no number from it is a result.

python scripts/build_local_slice.py [--workers 6] [--seed 20261021] [--v1-root <path>]
Writes (under the data root, not in git):
  pixels/LocalV1/r1/<h[:2]>/<h>.png      h = sha1(sample_id)
  manifests/local_v1_slice.parquet       manifest (dfd.data.manifest.SCHEMA), `split` filled (80/10/10 by group)
  manifests/local_v1_slice_log.json      counts, timings, failures
Sources (read-only): Celeb-DF v2 (Celeb-real, YouTube-real, Celeb-synthesis) and FF++ c23 (originals, Deepfakes,
FaceSwap, NeuralTextures). Reals: all of them. Fakes: all FF++ manipulations plus a seeded sample of Celeb-synthesis to match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.manifest import RECIPE_VERSION, to_table  # noqa: E402
from dfd.data.sampler import encode_pixels, sample_video  # noqa: E402
from dfd.utils.config import data_root  # noqa: E402

ROOT = data_root()
PIXELS = ROOT / "pixels" / "LocalV1" / RECIPE_VERSION
MAN = ROOT / "manifests"
DEFAULT_V1 = r"C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project"


def pixel_path(sample_id: str) -> Path:
    h = hashlib.sha1(sample_id.encode()).hexdigest()
    return PIXELS / h[:2] / f"{h}.png"


def group_of(folder: str, stem: str) -> str:
    if folder.startswith("cdf"):
        return "cdf:" + (stem.split("_")[0] if stem.startswith("id") else "yt:" + stem)
    return "ff:" + stem.split("_")[0]


def collect(v1: Path, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    src = [  # (folder tag, path, label, generator_or_method)
        ("cdf_real", v1 / "Celeb-DF-v2" / "Celeb-real", "real", "CelebDF-real"),
        ("cdf_yt", v1 / "Celeb-DF-v2" / "YouTube-real", "real", "CelebDF-YouTube-real"),
        ("ff_orig", v1 / "data" / "original_sequences" / "youtube" / "c23" / "videos", "real", "FF++-original"),
        ("ff_df", v1 / "data" / "manipulated_sequences" / "Deepfakes" / "c23" / "videos", "fake", "FF++-Deepfakes"),
        ("ff_fs", v1 / "data" / "manipulated_sequences" / "FaceSwap" / "c23" / "videos", "fake", "FF++-FaceSwap"),
        ("ff_nt", v1 / "data" / "manipulated_sequences" / "NeuralTextures" / "c23" / "videos", "fake", "FF++-NeuralTextures"),
        ("cdf_syn", v1 / "Celeb-DF-v2" / "Celeb-synthesis", "fake", "CelebDF-synthesis"),
    ]
    rows = []
    for tag, folder, label, gen in src:
        for p in sorted(folder.glob("*.mp4")):
            if " - Copy" in p.name:
                continue
            rows.append({"tag": tag, "path": str(p), "label": label, "generator_or_method": gen, "stem": p.stem,
                         "sample_id": f"localv1:{tag}/{p.name}", "group_id": group_of(tag, p.stem)})
    df = pd.DataFrame(rows)
    n_real = int((df.label == "real").sum())
    syn = df[df.tag == "cdf_syn"]
    n_other_fake = int(((df.label == "fake") & (df.tag != "cdf_syn")).sum())
    keep = rng.choice(syn.index.values, size=max(n_real - n_other_fake, 0), replace=False)
    df = pd.concat([df[df.tag != "cdf_syn"], df.loc[np.sort(keep)]]).reset_index(drop=True)
    sizes = df.groupby("group_id").size()
    order = sizes.index.values[rng.permutation(len(sizes))]
    cum = sizes.loc[order].cumsum() / sizes.sum()
    lab = np.where(cum <= 0.8, "train", np.where(cum <= 0.9, "val", "test"))
    df["split"] = df.group_id.map(dict(zip(order, lab)))
    return df


def work(row: dict):
    try:
        t0 = time.perf_counter()
        r = sample_video(row["path"], "pyav")
        blob = encode_pixels(r["pixels"], "png")
        out = pixel_path(row["sample_id"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
        ts = r["frame_timestamps"]
        px = r["pixels"]
        return {"sample_id": row["sample_id"], "source_dataset": "LocalV1", "domain": "face_forgery", "label": row["label"],
                "generator_or_method": row["generator_or_method"], "pair_id": None, "duration_sec": r["duration_sec"],
                "resolution": f"{r['width']}x{r['height']}", "frame_rate": r["frame_rate"], "codec": r["codec"],
                "split": row["split"], "extraction_recipe_version": RECIPE_VERSION, "degradation_variant": "clean",
                "frame_timestamps": ts, "frame_indices": r["frame_indices"], "width": r["width"], "height": r["height"],
                "video_bitrate_bps": r["video_bitrate_bps"], "container": r["container"], "real_source": row["group_id"],
                "pixel_path": str(out.relative_to(ROOT)).replace("\\", "/"), "pixel_bytes": len(blob),
                "framing": "full_frame", "video_id": Path(row["path"]).stem, "n_frames_decoded": r["n_decoded"],
                "nb_packets": r["nb_packets"], "n_constant_frames": int(sum(1 for f in px if f.min() == f.max())),
                "_sec": time.perf_counter() - t0, "_ts_strict": all(a < b for a, b in zip(ts, ts[1:])) if None not in ts else False}
    except Exception as e:  # noqa: BLE001
        return {"sample_id": row["sample_id"], "_error": repr(e)[:300]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261021)
    ap.add_argument("--v1-root", default=DEFAULT_V1)
    a = ap.parse_args()
    MAN.mkdir(parents=True, exist_ok=True)
    sel = collect(Path(a.v1_root), a.seed)
    print(sel.groupby(["label", "generator_or_method", "split"]).size().unstack(fill_value=0).to_string(), flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, sel.to_dict("records"), chunksize=4))
    wall = time.time() - t0
    ok = [r for r in res if "_error" not in r]
    bad = [r for r in res if "_error" in r]
    strict_bad = [r["sample_id"] for r in ok if not r["_ts_strict"]]
    drop = set(strict_bad)
    keep = [{k: v for k, v in r.items() if not k.startswith("_")} for r in ok if r["sample_id"] not in drop]
    import pyarrow.parquet as pq
    pq.write_table(to_table(keep), MAN / "local_v1_slice.parquet")
    df = pd.DataFrame(keep)
    log = {"selected": len(sel), "ok": len(ok), "kept": len(keep), "errors": bad, "dropped_non_strict_timestamps": strict_bad,
           "wall_sec": round(wall, 1), "workers": a.workers, "pixel_bytes_total": int(df.pixel_bytes.sum()),
           "pixel_bytes_mean": float(df.pixel_bytes.mean()), "by_label": df.label.value_counts().to_dict(),
           "by_split": df.split.value_counts().to_dict(), "seed": a.seed, "NOT_S1": True}
    (MAN / "local_v1_slice_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "errors"}, indent=1), "errors:", len(bad))


if __name__ == "__main__":
    main()
