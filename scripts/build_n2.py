"""Recipe r2 pixel master (r1 + N2 re-encode; docs/corrections.md R-2) for the r2 build list. Resumable.

python scripts/build_n2.py [--workers 5] [--nice 5]
Build list: $DFD_DATA_ROOT/manifests/n2_build_list.parquet (scripts/select_s_n2.py). Videos already built in Prompt 20
(manifests/n2eval.parquet, same definition) are reused, not rebuilt. Priority order: (a) FF++ originals and DF40 full-frame
fakes, (b) 6.7m open world, (c) S-N2 reals, (d) S-N2 fakes.
Per video: ffmpeg -an -vf "fps=24,scale=<short side 256, even>" -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p,
then the unchanged r1 sampler; verify (shape, strictly increasing timestamps, non-constant pixels, byte-identical reload).
Output: $DFD_DATA_ROOT/pixels_n2/<dataset>/<h[:2]>/<h>.png, shards in manifests/n2/, failures in manifests/exclusions_n2.csv,
merged manifest manifests/n2.parquet (all r2 rows incl. the reused ones; extraction_recipe_version r2).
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
from build_full_r1 import DF40, GVB, extract  # noqa: E402
from dfd.data.manifest import to_table  # noqa: E402
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
MAN = ROOT / "manifests"
OUTDIR = MAN / "n2"
SCRATCH = ROOT / "scratch" / "extract" / "n2"
VF = "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'"
X264 = ["-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p"]
CHUNK_BYTES = 8 * 10**9
NICE = 5
META_COLS = ["pixel_path", "pixel_bytes", "width", "height", "frame_rate", "duration_sec", "video_bitrate_bps", "codec", "container",
             "resolution", "frame_indices", "frame_timestamps", "n_frames_decoded", "nb_packets"]


def h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def work(args):
    row, src, tmpdir = args
    t0 = time.perf_counter()
    rec = {"sample_id": row["sample_id"]}
    enc = Path(tmpdir) / f"{h(row['sample_id'])}.mp4"
    try:
        r = subprocess.run(["nice", "-n", str(NICE), "ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", src, "-map", "0:v:0", "-an",
                            "-vf", VF, *X264, str(enc)], capture_output=True, text=True)
        if r.returncode:
            return {**rec, "_fail": "reencode_error", "_detail": r.stderr.strip()[-200:]}
        t1 = time.perf_counter()
        s = sample_video(enc, "pyav")
        px, ts = s["pixels"], s["frame_timestamps"]
        if s["n_decoded"] < 8:
            return {**rec, "_fail": "too_few_frames", "_detail": f"n_decoded={s['n_decoded']}"}
        if None in ts or not all(a < b for a, b in zip(ts, ts[1:])):
            return {**rec, "_fail": "verify_mismatch", "_detail": f"timestamps {ts}"}
        if px.shape != (8, 224, 224, 3):
            return {**rec, "_fail": "verify_mismatch", "_detail": f"shape {px.shape}"}
        if int(px.max()) == int(px.min()):
            return {**rec, "_fail": "constant_pixels", "_detail": "after re-encode"}
        blob = encode_pixels(px, "png")
        rel = f"pixels_n2/{row['source_dataset']}/{h(row['sample_id'])[:2]}/{h(row['sample_id'])}.png"
        out = ROOT / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, out)
        back = out.read_bytes()
        if back != blob or not np.array_equal(decode_pixels(back, "png"), px):
            return {**rec, "_fail": "verify_mismatch", "_detail": "reload differs"}
        return {**rec, "pixel_path": rel, "pixel_bytes": len(blob), "width": s["width"], "height": s["height"], "frame_rate": s["frame_rate"],
                "duration_sec": s["duration_sec"], "video_bitrate_bps": s["video_bitrate_bps"], "codec": s["codec"], "container": s["container"],
                "resolution": f"{s['width']}x{s['height']}", "frame_indices": s["frame_indices"], "frame_timestamps": ts,
                "n_frames_decoded": s["n_decoded"], "nb_packets": s["nb_packets"], "n_constant_frames": int(sum(int(f.max()) == int(f.min()) for f in px)),
                "reencode_s": t1 - t0, "total_s": time.perf_counter() - t0}
    except Exception as e:  # noqa: BLE001
        return {**rec, "_fail": "error", "_detail": repr(e)[:200]}
    finally:
        enc.unlink(missing_ok=True)


def source_rows() -> pd.DataFrame:
    bl = pd.read_parquet(MAN / "n2_build_list.parquet")
    g = pd.read_parquet(MAN / "genvidbench_r1.parquet")
    d = pd.read_parquet(MAN / "df40_r1.parquet")
    f = pd.read_parquet(MAN / "ffpp_r1.parquet")
    f["archive"] = None
    f["member_path"] = f.sample_id.str.removeprefix("ffpp:")
    allm = pd.concat([g, d, f], ignore_index=True)
    rows = bl.merge(allm, on="sample_id", how="left", suffixes=("", "_m"))
    assert rows.label.notna().all(), "build-list rows missing from the r1 manifests"
    prio = {"ffpp": 0, "DF40_full_frame": 0, "6.7m_openworld": 1}
    rows["prio"] = [prio.get(p, 2 if l == "real" else 3) for p, l in zip(rows.part, rows.label)]
    return rows


def src_path(r, dest: Path) -> str:
    if r["source_dataset"] == "ffpp":
        return str(ROOT / "raw" / "ffpp" / r["member_path"])
    return str(dest / r["member_path"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--nice", type=int, default=5)
    a = ap.parse_args()
    global NICE
    NICE = a.nice
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rows = source_rows()
    done = set(rows[rows.prebuilt_n2].sample_id)
    for f in OUTDIR.glob("shard_*.parquet"):
        done |= set(pd.read_parquet(f, columns=["sample_id"]).sample_id)
    fp = MAN / "exclusions_n2.csv"
    failed = set(pd.read_csv(fp).sample_id) if fp.exists() else set()
    todo = rows[~rows.sample_id.isin(done | failed)].sort_values(["prio", "archive", "member_path"], na_position="first")
    print(f"build list {len(rows)}, prebuilt {int(rows.prebuilt_n2.sum())}, done {len(done)}, failed {len(failed)}, to build {len(todo)}", flush=True)
    log_p = MAN / "n2_build_log.json"
    log = json.loads(log_p.read_text()) if log_p.exists() else {"chunks": []}
    t_all = time.time()
    with ProcessPoolExecutor(min(a.workers, 6)) as pool:
        for (prio, arc), g in todo.groupby(["prio", todo.archive.fillna("<files>")], sort=True):
            g = g.reset_index(drop=True)
            is_dir = arc == "<files>"
            whole = (not is_dir) and not str(arc).endswith(".rar")
            chunks, cur, b = [], [], 0
            for i, r in g.iterrows():
                cur.append(i); b += int(r.member_bytes) if pd.notna(r.member_bytes) else 0
                if not whole and b >= CHUNK_BYTES:
                    chunks.append(cur); cur, b = [], 0
            if cur:
                chunks.append(cur)
            for k, idx in enumerate(chunks):
                ch = g.loc[idx]
                dest = SCRATCH / f"{Path(str(arc)).stem}_{k}"
                ex = {"sec": 0.0}
                if not is_dir:
                    base = DF40.parent if str(arc).startswith("train/") else GVB
                    ex = extract(base / arc, ch, dest, whole)
                tmpdir = SCRATCH / "reenc"; tmpdir.mkdir(parents=True, exist_ok=True)
                t0 = time.time()
                res = list(pool.map(work, [(r, src_path(r, dest), str(tmpdir)) for r in ch.to_dict("records")], chunksize=2))
                ok = [r for r in res if "_fail" not in r]; bad = [r for r in res if "_fail" in r]
                if ok:
                    o = pd.DataFrame(ok)
                    base_cols = ch.drop(columns=[c for c in META_COLS + ["n_constant_frames"] if c in ch.columns])
                    o = o.merge(base_cols, on="sample_id")
                    o["extraction_recipe_version"] = "r2"
                    o.to_parquet(OUTDIR / f"shard_p{prio}_{Path(str(arc)).stem}_{k}_{int(time.time())}.parquet", index=False)
                if bad:
                    fb = pd.DataFrame([{"sample_id": r["sample_id"], "reason": r["_fail"], "detail": r.get("_detail"), "recipe": "r2",
                                        "time": time.strftime("%F %T")} for r in bad])
                    fb.to_csv(fp, mode="a", header=not fp.exists(), index=False)
                if not is_dir:
                    shutil.rmtree(dest, ignore_errors=True)
                c = {"prio": int(prio), "archive": str(arc), "chunk": k, "videos": len(ch), "ok": len(ok), "failed": len(bad),
                     "extract_s": round(ex["sec"], 1), "process_s": round(time.time() - t0, 1),
                     "videos_per_s": round(len(ch) / max(time.time() - t0, 1e-6), 2), "free_gib": round(shutil.disk_usage(ROOT).free / 2**30, 1),
                     "time": time.strftime("%F %T")}
                log["chunks"].append(c); print(json.dumps(c), flush=True)
                log_p.write_text(json.dumps(log, indent=1))
    merge()
    log["wall_s_this_run"] = round(time.time() - t_all, 1)
    log_p.write_text(json.dumps(log, indent=1))


def merge():
    shards = sorted(OUTDIR.glob("shard_*.parquet"))
    new = pd.concat([pd.read_parquet(f) for f in shards], ignore_index=True) if shards else pd.DataFrame()
    pre = pd.read_parquet(MAN / "n2eval.parquet")
    pre["extraction_recipe_version"] = "r2"
    allr = pd.concat([pre, new], ignore_index=True).drop_duplicates("sample_id", keep="last")
    bl = set(pd.read_parquet(MAN / "n2_build_list.parquet").sample_id)
    allr = allr[allr.sample_id.isin(bl)]
    import pyarrow.parquet as pq
    pq.write_table(to_table(allr.to_dict("records")), MAN / "n2.parquet")
    print("merged r2 manifest:", len(allr), "rows", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "merge":
        merge()
    else:
        main()
