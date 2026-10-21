"""N2-eval copies (Prompt 20 step 1): re-encode selected videos to a common format, then the UNCHANGED r1 sampler.

N2-eval = ffmpeg -an, fps=24, scale so the short side is 256 (aspect kept, even dimensions),
          libx264 -crf 23 -preset medium -pix_fmt yuv420p; then dfd.data.sampler.sample_video (r1) and the PNG master.
Selection (seed 0, from manifests/genvidbench_r1.parquet + splits/genvidbench_r1_split_iid.csv.gz):
  pika    : 3,000 random Pika fakes (of the 13,484 built; 17 zero-byte members were excluded in r1)
  svd     : 3,000 random SVD fakes
  vript_t : all test-split Vript reals
  hdvg_t  : all test-split HD-VG reals
  sub3k   : balanced random test-split subsample: 1,500 real (750 Vript + 750 HD-VG) + 1,500 fake (187 or 188 per generator)
The original-r1 counterparts of exactly the same sample_ids are the paired comparison.
Output (not in git): $DFD_DATA_ROOT/pixels_n2eval/GenVidBench/<h[:2]>/<h>.png, manifests/n2eval.parquet (metadata of the
RE-ENCODED file in the main columns; orig_* columns keep the original's), manifests/n2eval/failures.csv, n2eval_log.json.
python scripts/build_n2eval.py [--workers 6]       # resumable: videos whose PNG exists and verifies are skipped
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_full_r1 import GVB, extract  # noqa: E402
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
REPO = Path(__file__).resolve().parents[1]
MAN = ROOT / "manifests"
OUTDIR = MAN / "n2eval"
SCRATCH = ROOT / "scratch" / "extract" / "n2eval"
VF = "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'"
X264 = ["-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p"]
CHUNK_BYTES = 8 * 10**9
SEED = 0


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def select() -> pd.DataFrame:
    m = pd.read_parquet(MAN / "genvidbench_r1.parquet")
    s = pd.read_csv(REPO / "splits" / "genvidbench_r1_split_iid.csv.gz", usecols=["sample_id", "split_iid"])
    m = m.merge(s, on="sample_id")
    lab = m[m.pair != "6.7m"]
    sets = {}
    sets["pika"] = lab[lab.generator_or_method == "Pika"].sample(3000, random_state=SEED)
    sets["svd"] = lab[lab.generator_or_method == "SVD"].sample(3000, random_state=SEED)
    sets["vript_t"] = lab[(lab.generator_or_method == "Vript") & (lab.split_iid == "test")]
    sets["hdvg_t"] = lab[(lab.generator_or_method == "HD-VG-130M") & (lab.split_iid == "test")]
    te = lab[lab.split_iid == "test"]
    parts = [te[te.generator_or_method == "Vript"].sample(750, random_state=SEED), te[te.generator_or_method == "HD-VG-130M"].sample(750, random_state=SEED)]
    gens = sorted(te[te.label == "fake"].generator_or_method.unique())
    per = [188 if i < 1500 - 187 * len(gens) else 187 for i in range(len(gens))]
    for g, n in zip(gens, per):
        parts.append(te[te.generator_or_method == g].sample(n, random_state=SEED))
    sets["sub3k"] = pd.concat(parts)
    rows = []
    for name, d in sets.items():
        rows.append(pd.DataFrame({"sample_id": d.sample_id, "set": name}))
    membership = pd.concat(rows).groupby("sample_id")["set"].apply(lambda x: "|".join(sorted(x))).reset_index()
    sel = m[m.sample_id.isin(membership.sample_id)].merge(membership, on="sample_id")
    return sel, {k: len(v) for k, v in sets.items()}


def work(args):
    row, src, tmpdir = args
    t0 = time.perf_counter()
    rec = {"sample_id": row["sample_id"]}
    enc = Path(tmpdir) / f"{h(row['sample_id'])}.mp4"
    try:
        r = subprocess.run(["nice", "-n", "10", "ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", src, "-map", "0:v:0", "-an",
                            "-vf", VF, *X264, str(enc)], capture_output=True, text=True)
        if r.returncode:
            return {**rec, "_fail": "reencode_error", "_detail": r.stderr.strip()[-200:]}
        t1 = time.perf_counter()
        s = sample_video(enc, "pyav")
        px, ts = s["pixels"], s["frame_timestamps"]
        if s["n_decoded"] < 8:
            return {**rec, "_fail": "too_few_frames", "_detail": f"n_decoded={s['n_decoded']}"}
        if px.shape != (8, 224, 224, 3) or None in ts or not all(a < b for a, b in zip(ts, ts[1:])) or int(px.max()) == int(px.min()):
            return {**rec, "_fail": "verify_mismatch", "_detail": f"shape {px.shape} ts {ts}"}
        blob = encode_pixels(px, "png")
        rel = f"pixels_n2eval/GenVidBench/{h(row['sample_id'])[:2]}/{h(row['sample_id'])}.png"
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, out)
        back = out.read_bytes()
        if back != blob or not np.array_equal(decode_pixels(back, "png"), px):
            return {**rec, "_fail": "verify_mismatch", "_detail": "reload differs"}
        return {**rec, "pixel_path": rel, "pixel_bytes": len(blob), "width": s["width"], "height": s["height"], "frame_rate": s["frame_rate"],
                "duration_sec": s["duration_sec"], "video_bitrate_bps": s["video_bitrate_bps"], "codec": s["codec"], "container": s["container"],
                "resolution": f"{s['width']}x{s['height']}", "frame_indices": s["frame_indices"], "frame_timestamps": ts,
                "n_frames_decoded": s["n_decoded"], "nb_packets": s["nb_packets"], "reenc_bytes": enc.stat().st_size,
                "reencode_s": t1 - t0, "total_s": time.perf_counter() - t0}
    except Exception as e:  # noqa: BLE001
        return {**rec, "_fail": "error", "_detail": repr(e)[:200]}
    finally:
        enc.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    sel, sizes = select()
    print("selection sizes", sizes, "unique videos", len(sel), flush=True)
    done_ids = set()
    for f in OUTDIR.glob("shard_*.parquet"):
        done_ids |= set(pd.read_parquet(f, columns=["sample_id"]).sample_id)
    todo = sel[~sel.sample_id.isin(done_ids)]
    log = {"selection": sizes, "unique": len(sel), "already_done": len(done_ids), "chunks": [], "vf": VF, "x264": X264}
    t_all = time.time()
    with ProcessPoolExecutor(min(a.workers, 6)) as pool:
        for arc, g in todo.groupby("archive"):
            g = g.reset_index(drop=True)
            whole = not arc.endswith(".rar")
            cur, b, chunks = [], 0, []
            for i, r in g.iterrows():
                cur.append(i); b += r.member_bytes
                if b >= CHUNK_BYTES:
                    chunks.append(cur); cur, b = [], 0
            if cur:
                chunks.append(cur)
            for k, idx in enumerate(chunks):
                ch = g.loc[idx]
                dest = SCRATCH / f"{Path(arc).stem}_{k}"
                ex = extract(GVB / arc, ch, dest, whole)
                tmpdir = SCRATCH / "reenc"; tmpdir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                res = list(pool.map(work, [(r, str(dest / r["member_path"]), str(tmpdir)) for r in ch.to_dict("records")], chunksize=2))
                ok = [r for r in res if "_fail" not in r]; bad = [r for r in res if "_fail" in r]
                if ok:
                    o = pd.DataFrame(ok).merge(ch.drop(columns=["pixel_path", "pixel_bytes", "width", "height", "frame_rate", "duration_sec",
                                                               "video_bitrate_bps", "codec", "container", "resolution", "frame_indices",
                                                               "frame_timestamps", "n_frames_decoded", "nb_packets"], errors="ignore"), on="sample_id")
                    orig = ch.set_index("sample_id")
                    for c in ["pixel_path", "width", "height", "frame_rate", "duration_sec", "video_bitrate_bps", "codec"]:
                        o[f"orig_{c}"] = o.sample_id.map(orig[c])
                    o["extraction_recipe_version"] = "r1+N2eval"
                    o.to_parquet(OUTDIR / f"shard_{Path(arc).stem}_{k}_{int(time.time())}.parquet", index=False)
                if bad:
                    pd.DataFrame(bad).to_csv(OUTDIR / "failures.csv", mode="a", header=not (OUTDIR / "failures.csv").exists(), index=False)
                shutil.rmtree(dest, ignore_errors=True)
                c = {"archive": arc, "chunk": k, "videos": len(ch), "ok": len(ok), "failed": len(bad), "extract_s": round(ex["sec"], 1),
                     "process_s": round(time.time() - t0, 1), "reencode_s_median": float(np.median([r["reencode_s"] for r in ok])) if ok else None,
                     "free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 1), "time": time.strftime("%F %T")}
                log["chunks"].append(c); print(json.dumps(c), flush=True)
                (MAN / "n2eval_log.json").write_text(json.dumps(log, indent=1))
    shards = sorted(OUTDIR.glob("shard_*.parquet"))
    if shards:
        allm = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True).drop_duplicates("sample_id", keep="last")
        allm.to_parquet(MAN / "n2eval.parquet", index=False)
        log.update({"rows": len(allm), "pixel_bytes": int(allm.pixel_bytes.sum()), "wall_s": round(time.time() - t_all, 1),
                    "reencode_s_total": float(allm.reencode_s.sum())})
    (MAN / "n2eval_log.json").write_text(json.dumps(log, indent=1))
    print("DONE", {k: v for k, v in log.items() if k != "chunks"}, flush=True)


if __name__ == "__main__":
    main()
