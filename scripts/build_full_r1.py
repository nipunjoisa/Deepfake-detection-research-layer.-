"""Full r1 pixel-master build (GenVidBench Pair1/Pair2/6.7m and DF40 mirror train zips). Resumable.

  python scripts/build_full_r1.py dry-run [--n 200]          # Step A: per-archive extraction + pipeline rates (scratch output)
  python scripts/build_full_r1.py build --sources gvb         # Step B: GenVidBench in order pair1 fakes, vript, pair2 fakes, hd_vg, 6.7m
  python scripts/build_full_r1.py build --sources df40        # Step E: DF40 mirror train zips
  python scripts/build_full_r1.py merge                       # Step C: shards -> manifests/{genvidbench_r1,df40_r1}.parquet

Recipe r1 (frozen, docs/corrections.md R-1): dfd.data.sampler.sample_video(..., "pyav"), PNG pixel master.
Videos already built for S1 (manifests/s1.parquet) are re-verified, not rebuilt.
Ledger = sample_ids in shard files + failures.csv; a restart skips both (--retry-failures retries failures).
Per video verification: shape (8,224,224,3) uint8; timestamps strictly increasing; pixels not constant; written file
re-read byte-identical and decodes to the same array. Failure reasons: zero_byte, extract_missing, decode_error,
no_frames, too_few_frames, constant_pixels, verify_mismatch, timeout.
Chunking: members in archive listing order; RAR chunks <= CHUNK_BYTES or CHUNK_N videos; zip/tar.gz extracted whole;
the next chunk is extracted while the current one is sampled (at most 2 chunks in scratch). Free disk must stay above
150 GiB after a chunk (checked before extracting it), otherwise the build stops.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.manifest import RECIPE_VERSION, to_table  # noqa: E402
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
GVB = ROOT / "raw" / "genvidbench" / "GenVidBench"
DF40 = ROOT / "raw" / "df40_hf" / "train"
MAN = ROOT / "manifests"
WORKERS = min(6, int(os.environ.get("DFD_MAX_WORKERS", "6")))
CHUNK_BYTES, CHUNK_N = 12 * 10**9, 4000
FLOOR = 150 * 2**30
TIMEOUT = 900
VIDEO_EXT = (".mp4", ".mov", ".webm", ".avi", ".mkv", ".m4v")
GVB_ORDER = ["Pair1/ms.rar", "Pair1/pika.rar", "Pair1/t2vz.rar", "Pair1/vc2.rar", "Pair1/vript.rar",
             "Pair2/cogvideo.rar", "Pair2/mora.rar", "Pair2/musev.rar", "Pair2/svd.rar", "Pair2/hd_vg_130m.rar",
             "6.7m/OpenAI_Sora.zip", "6.7m/keling.zip", "6.7m/OpenSora_13800.tar.gz"]
DF40_FULL = ["blendface", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "sadtalker", "wav2lip"]
DF40_FACE = ["dagan", "facevid2vid", "fomm", "hyperreenact", "lia", "mcnet", "mraa", "oneshot", "pirender", "tpsm"]
SIXSEVEN = {"OpenAI_Sora.zip": "Sora", "keling.zip": "Kling", "OpenSora_13800.tar.gz": "OpenSora"}


def h(sid: str) -> str:
    return hashlib.sha1(sid.encode()).hexdigest()


def pixel_rel(dataset: str, sid: str) -> str:
    x = h(sid)
    return f"pixels/{dataset}/r1/{x[:2]}/{x}.png"


def lsar_members(path: Path):
    j = json.loads(subprocess.run(["lsar", "-j", str(path)], capture_output=True, text=True, check=True).stdout)
    # skip macOS resource forks: lsar folds __MACOSX/._ AppleDouble twins into same-named XADIsResourceFork entries
    return [(e["XADFileName"], int(e.get("XADFileSize", 0))) for e in j["lsarContents"]
            if not e.get("XADIsDirectory") and not e.get("XADIsResourceFork")]


# ---------------------------------------------------------------- jobs
def gvb_jobs(archives):
    inv = pd.read_parquet(MAN / "genvidbench_inventory.parquet")
    inv["label_source"] = "label_file"; inv["eval_only"] = False; inv["framing"] = "full_frame"; inv["needs_real_pair"] = False
    by_arc = {a: g for a, g in inv.groupby("archive")}
    for arc in archives:
        p = GVB / arc
        if arc.startswith("6.7m/"):
            gen = SIXSEVEN[Path(arc).name]
            rows = []
            for name, size in lsar_members(p):
                if not name.lower().endswith(VIDEO_EXT) or Path(name).name.startswith("._") or "__MACOSX" in name:
                    continue
                rows.append({"sample_id": f"gvb:6.7m/{name}", "source_dataset": "GenVidBench", "domain": "full_scene", "label": "fake",
                             "generator_or_method": gen, "pair_id": None, "extraction_recipe_version": RECIPE_VERSION,
                             "degradation_variant": "clean", "archive": arc, "member_path": name, "member_bytes": size, "pair": "6.7m",
                             "real_source": None, "prompt": None, "semantic_label": None, "in_label_file": False,
                             "label_source": "inferred_all_fake", "eval_only": True, "framing": "full_frame", "needs_real_pair": False})
            yield arc, p, pd.DataFrame(rows), "GenVidBench"
        else:
            order = {m: i for i, (m, _) in enumerate(lsar_members(p))}           # archive order = sequential reads
            g = by_arc[arc].copy(); g["_ord"] = g.member_path.map(order); g = g.sort_values("_ord").drop(columns="_ord")
            yield arc, p, g, "GenVidBench"


def df40_jobs(names):
    for z in names:
        p = DF40 / f"{z}.zip"
        face = z in DF40_FACE
        rows = []
        for name, size in lsar_members(p):
            if not name.lower().endswith(VIDEO_EXT) or Path(name).name.startswith("._"):
                continue
            rows.append({"sample_id": f"df40:train/{z}/{name}", "source_dataset": "DF40", "domain": "face_forgery", "label": "fake",
                         "generator_or_method": z, "pair_id": None, "extraction_recipe_version": RECIPE_VERSION, "degradation_variant": "clean",
                         "archive": f"train/{z}.zip", "member_path": name, "member_bytes": size, "pair": None, "real_source": None,
                         "prompt": None, "semantic_label": None, "in_label_file": None, "label_source": "folder",
                         "eval_only": face, "framing": "face_crop_native" if face else "full_frame", "needs_real_pair": True,
                         "video_id": Path(name).stem})
        yield f"train/{z}.zip", p, pd.DataFrame(rows), "DF40"


# ---------------------------------------------------------------- ledger
def ledger(out_dir: Path):
    done = set()
    for f in out_dir.glob("*.parquet"):
        done |= set(pd.read_parquet(f, columns=["sample_id"]).sample_id)
    failed = {}
    fp = out_dir / "failures.csv"
    if fp.exists():
        for r in csv.DictReader(open(fp)):
            failed[r["sample_id"]] = r
    return done, failed


def write_failures(out_dir: Path, rows):
    fp = out_dir / "failures.csv"; new = not fp.exists()
    with open(fp, "a", newline="") as f:
        w = csv.DictWriter(f, ["sample_id", "archive", "member_path", "member_bytes", "reason", "detail", "time"])
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in w.fieldnames})


# ---------------------------------------------------------------- worker
class _Timeout(Exception):
    pass


def _alarm(*_):
    raise _Timeout()


def work(args):
    row, src, out_root = args
    signal.signal(signal.SIGALRM, _alarm); signal.alarm(TIMEOUT)
    t0 = time.perf_counter()
    try:
        if row.get("member_bytes") == 0:
            return {**row, "_fail": "zero_byte", "_detail": "0-byte archive member"}
        if not Path(src).exists():
            return {**row, "_fail": "extract_missing", "_detail": ""}
        if Path(src).stat().st_size == 0:
            return {**row, "_fail": "zero_byte", "_detail": ""}
        try:
            r = sample_video(src, "pyav")
        except _Timeout:
            raise
        except Exception as e:  # noqa: BLE001
            msg = repr(e)[:200]
            return {**row, "_fail": "no_frames" if "no frames" in msg else "decode_error", "_detail": msg}
        px, ts = r["pixels"], r["frame_timestamps"]
        if r["n_decoded"] < 8:
            return {**row, "_fail": "too_few_frames", "_detail": f"n_decoded={r['n_decoded']}"}
        if px.shape != (8, 224, 224, 3) or px.dtype != np.uint8:
            return {**row, "_fail": "verify_mismatch", "_detail": f"shape {px.shape}"}
        if None in ts or not all(a < b for a, b in zip(ts, ts[1:])):
            return {**row, "_fail": "verify_mismatch", "_detail": f"timestamps not strictly increasing {ts}"}
        if int(px.max()) == int(px.min()):
            return {**row, "_fail": "constant_pixels", "_detail": ""}
        blob = encode_pixels(px, "png")
        rel = pixel_rel(row["source_dataset"], row["sample_id"])
        out = Path(out_root) / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, out)
        back = out.read_bytes()
        if back != blob or not np.array_equal(decode_pixels(back, "png"), px):
            return {**row, "_fail": "verify_mismatch", "_detail": "reload differs"}
        n_const = int(sum(int(f.max()) == int(f.min()) for f in px))
        return {**row, "duration_sec": r["duration_sec"], "resolution": f"{r['width']}x{r['height']}", "frame_rate": r["frame_rate"],
                "codec": r["codec"], "frame_timestamps": ts, "frame_indices": r["frame_indices"], "width": r["width"], "height": r["height"],
                "video_bitrate_bps": r["video_bitrate_bps"], "container": r["container"], "pixel_path": rel, "pixel_bytes": len(blob),
                "n_frames_decoded": r["n_decoded"], "nb_packets": r["nb_packets"], "n_constant_frames": n_const,
                "_sec": time.perf_counter() - t0}
    except _Timeout:
        return {**row, "_fail": "timeout", "_detail": f">{TIMEOUT}s"}
    finally:
        signal.alarm(0)


# ---------------------------------------------------------------- extraction
def chunks_of(df: pd.DataFrame, whole: bool):
    if whole:
        yield df; return
    cur, b = [], 0
    for r in df.itertuples(index=False):
        cur.append(r); b += r.member_bytes
        if b >= CHUNK_BYTES or len(cur) >= CHUNK_N:
            yield pd.DataFrame(cur, columns=df.columns); cur, b = [], 0
    if cur:
        yield pd.DataFrame(cur, columns=df.columns)


def esc(n):
    return n.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]").replace("*", "\\*").replace("?", "\\?")


def extract(arc_path: Path, chunk: pd.DataFrame, dest: Path, whole: bool) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names = [m for m, b in zip(chunk.member_path, chunk.member_bytes) if b > 0]
    if whole:
        # -D: never wrap the contents in an extra folder (archives with several top-level items, e.g. wav2lip.zip)
        subprocess.run(["unar", "-q", "-f", "-D", "-o", str(dest), str(arc_path)], check=True)
    else:
        for i in range(0, len(names), 200):
            subprocess.run(["unar", "-q", "-f", "-o", str(dest), str(arc_path), *names[i:i + 200]], check=False)
        miss = [n for n in names if not (dest / n).exists()]
        for n in miss:
            subprocess.run(["unar", "-q", "-f", "-o", str(dest), str(arc_path), esc(n)], check=False)
    el = time.time() - t0
    nb = sum((dest / n).stat().st_size for n in names if (dest / n).exists())
    return {"sec": el, "bytes": nb, "videos": len(chunk)}


def free_bytes():
    return shutil.disk_usage(ROOT).free


# ---------------------------------------------------------------- build
def run_source(arc, arc_path, df, dataset, out_dir: Path, out_root: Path, scratch: Path, log: dict, retry: bool, s1: pd.DataFrame | None):
    done, failed = ledger(out_dir)
    skip = done | (set() if retry else set(failed))
    todo = df[~df.sample_id.isin(skip)]
    stats = log.setdefault(arc, {"videos": len(df), "skipped_ledger": len(df) - len(todo), "chunks": [], "ok": 0, "failed": 0})
    if not len(todo):
        return
    # S1 rows already built under r1: re-verify the stored file and reuse the S1 manifest row
    if s1 is not None and dataset == "GenVidBench":
        hit = todo[todo.sample_id.isin(s1.sample_id)]
        if len(hit):
            rows = []
            st = pd.read_parquet(MAN / "s1_sample_stats.parquet").set_index("sample_id")
            for r in s1[s1.sample_id.isin(hit.sample_id)].to_dict("records"):
                r["n_frames_decoded"] = int(st.loc[r["sample_id"], "_n_decoded"]); r["nb_packets"] = int(st.loc[r["sample_id"], "_nb_packets"])
                b = (ROOT / r["pixel_path"]).read_bytes(); x = decode_pixels(b, "png")
                ts = list(r["frame_timestamps"])
                ok = x.shape == (8, 224, 224, 3) and all(a < c for a, c in zip(ts, ts[1:])) and int(x.max()) != int(x.min())
                if ok:
                    extra = df[df.sample_id == r["sample_id"]].iloc[0]
                    r.update({k: extra[k] for k in ("label_source", "eval_only", "framing", "needs_real_pair")})
                    r["n_constant_frames"] = int(sum(int(f.max()) == int(f.min()) for f in x)); r["pixel_bytes"] = len(b)
                    rows.append(r)
            pd.DataFrame(rows).to_parquet(out_dir / f"{Path(arc).stem}_s1reuse.parquet", index=False)
            stats["s1_reused"] = len(rows); stats["ok"] += len(rows)
            todo = todo[~todo.sample_id.isin({r["sample_id"] for r in rows})]
    whole = not arc.endswith(".rar")
    chunk_list = list(chunks_of(todo, whole))
    q: Queue = Queue(maxsize=1)

    def producer():
        for k, ch in enumerate(chunk_list):
            need = int(ch.member_bytes.sum()) + int(len(ch) * 600_000)
            if free_bytes() - need < FLOOR:
                q.put(("STOP", k, ch, None, None)); return
            dest = scratch / f"{Path(arc).stem}_{k}"
            ex = extract(arc_path, ch, dest, whole)
            q.put(("OK", k, ch, dest, ex))
        q.put(None)

    th = threading.Thread(target=producer, daemon=True); th.start()
    with ProcessPoolExecutor(WORKERS) as pool:
        while (item := q.get()) is not None:
            if item[0] == "STOP":
                stats["STOP"] = f"free disk would drop below 150 GiB before chunk {item[1]}"
                raise SystemExit(stats["STOP"])
            _, k, ch, dest, ex = item
            t0 = time.time()
            jobs = [(r, str(dest / r["member_path"]), str(out_root)) for r in ch.to_dict("records")]
            res = list(pool.map(work, jobs, chunksize=4))
            el = time.time() - t0
            ok = [r for r in res if "_fail" not in r]; bad = [r for r in res if "_fail" in r]
            if ok:
                shard = pd.DataFrame(ok)
                sec = shard.pop("_sec")
                pd.DataFrame(to_table(shard.to_dict("records")).to_pydict()).to_parquet(out_dir / f"{Path(arc).stem}_{k:04d}_{int(time.time())}.parquet", index=False)
            if bad:
                write_failures(out_dir, [{**r, "reason": r["_fail"], "detail": r.get("_detail"), "time": time.strftime("%F %T")} for r in bad])
            shutil.rmtree(dest, ignore_errors=True)          # chunk verified (all results returned) -> delete its scratch
            c = {"chunk": k, "videos": len(ch), "extract_sec": round(ex["sec"], 1), "extract_bytes": ex["bytes"], "sample_sec": round(el, 1),
                 "ok": len(ok), "failed": len(bad), "videos_per_sec": round(len(ch) / max(el, 1e-6), 2), "free_gib": round(free_bytes() / 2**30, 1),
                 "time": time.strftime("%F %T")}
            stats["chunks"].append(c); stats["ok"] += len(ok); stats["failed"] += len(bad)
            print(arc, json.dumps(c), flush=True)
            (out_dir / "build_log.json").write_text(json.dumps(log, indent=1, default=str))
    th.join()


def cmd_build(sources: str, retry: bool):
    s1 = pd.read_parquet(MAN / "s1.parquet") if (MAN / "s1.parquet").exists() else None
    if sources == "gvb":
        out_dir, it = MAN / "genvidbench_r1", gvb_jobs(GVB_ORDER)
    else:
        out_dir, it = MAN / "df40_r1", df40_jobs(DF40_FULL + DF40_FACE)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = ROOT / "scratch" / "extract" / f"build_{sources}"
    log_path = out_dir / "build_log.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    if names := os.environ.get("DFD_ONLY"):          # e.g. DFD_ONLY=train/wav2lip.zip to rebuild one source
        it = [x for x in it if x[0] in names.split(",")]
    for arc, p, df, dataset in it:
        t0 = time.time()
        run_source(arc, p, df, dataset, out_dir, ROOT, scratch, log, retry, s1)
        log[arc]["wall_sec_this_run"] = round(time.time() - t0, 1)
        log_path.write_text(json.dumps(log, indent=1, default=str))
        print("DONE", arc, {k: v for k, v in log[arc].items() if k != "chunks"}, flush=True)


def cmd_dry_run(n: int):
    out_root = ROOT / "scratch" / "dryrun"; scratch = ROOT / "scratch" / "extract" / "dryrun"
    res = {}
    targets = [("Pair1/vript.rar", "gvb"), ("Pair2/hd_vg_130m.rar", "gvb"), ("Pair1/pika.rar", "gvb"), ("Pair2/musev.rar", "gvb"),
               ("Pair1/ms.rar", "gvb"), ("6.7m/keling.zip", "gvb"), ("6.7m/OpenSora_13800.tar.gz", "gvb")]
    jobs = {a: (p, df, ds) for a, p, df, ds in gvb_jobs([t for t, _ in targets])}
    with ProcessPoolExecutor(WORKERS) as pool:
        for arc, _ in targets:
            p, df, ds = jobs[arc]
            whole = not arc.endswith(".rar")
            ch = df.iloc[: n] if not whole else df
            dest = scratch / Path(arc).stem
            ex = extract(p, ch, dest, whole)
            ch = ch.iloc[:n]
            t0 = time.time()
            out = list(pool.map(work, [(r, str(dest / r["member_path"]), str(out_root)) for r in ch.to_dict("records")], chunksize=4))
            el = time.time() - t0
            ok = [r for r in out if "_fail" not in r]
            res[arc] = {"videos": len(ch), "extract_sec": round(ex["sec"], 2), "extract_bytes": ex["bytes"], "extract_videos": ex["videos"],
                        "extract_videos_per_sec": round(ex["videos"] / max(ex["sec"], 1e-6), 1), "extract_MB_per_sec": round(ex["bytes"] / 1e6 / max(ex["sec"], 1e-6), 1),
                        "sample_sec": round(el, 2), "pipeline_videos_per_sec": round(len(ch) / max(el, 1e-6), 2), "ok": len(ok),
                        "fail": [(r["member_path"], r["_fail"]) for r in out if "_fail" in r][:5],
                        "mean_member_bytes_sample": float(ch.member_bytes.mean()), "mean_member_bytes_archive": float(df.member_bytes.mean()),
                        "archive_videos": len(df), "archive_bytes": int(df.member_bytes.sum())}
            print(arc, json.dumps(res[arc]), flush=True)
            shutil.rmtree(dest, ignore_errors=True)
    shutil.rmtree(out_root, ignore_errors=True)
    (MAN / "full_r1_dryrun.json").write_text(json.dumps(res, indent=1))


def prune_failures(out_dir: Path):
    """Drop failure rows whose sample_id was later built successfully (after --retry-failures)."""
    fp = out_dir / "failures.csv"
    if not fp.exists():
        return 0
    done, _ = ledger(out_dir)
    f = pd.read_csv(fp)
    keep = f[~f.sample_id.isin(done)]
    keep.to_csv(fp, index=False)
    return len(f) - len(keep)


def cmd_merge():
    for name, d in (("genvidbench_r1", MAN / "genvidbench_r1"), ("df40_r1", MAN / "df40_r1")):
        files = sorted(d.glob("*.parquet")) if d.exists() else []
        if not files:
            continue
        print(name, "failure rows resolved by a later successful build:", prune_failures(d))
        df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        dup = int(df.sample_id.duplicated().sum())
        df = df.drop_duplicates("sample_id", keep="last")
        import pyarrow.parquet as pq
        pq.write_table(to_table(df.to_dict("records")), MAN / f"{name}.parquet")
        print(name, "rows", len(df), "duplicates dropped", dup)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--sources", default="gvb"); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--retry-failures", action="store_true")
    a = ap.parse_args()
    {"dry-run": lambda: cmd_dry_run(a.n), "build": lambda: cmd_build(a.sources, a.retry_failures), "merge": cmd_merge}[a.cmd]()


if __name__ == "__main__":
    main()
