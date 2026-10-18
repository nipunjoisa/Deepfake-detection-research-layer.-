"""Build the dev slice S1: extract selected members, sample frames, write pixel master + manifest, verify.

python scripts/build_s1.py extract  --selection <parquet> [--archives a,b]   # unar selected members, timed
python scripts/build_s1.py sample   --selection <parquet> --workers 6 --codec png
python scripts/build_s1.py verify   [--contact-sheet]
Layout (all under $DFD_DATA_ROOT, never in git):
  scratch/extract/s1/<archive stem>/<member path>     extracted raw videos (scratch, deletable after verify)
  pixels/GenVidBench/r1/<h[:2]>/<h>.<codec>           pixel master, h = sha1(sample_id)
  manifests/s1.parquet                                manifest rows (schema dfd.data.manifest.SCHEMA)
  manifests/s1_extract_log.json, s1_sample_log.json   timings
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
from dfd.data.manifest import REQUIRED_AFTER_EXTRACTION, SCHEMA, to_table  # noqa: E402
from dfd.data.sampler import N_FRAMES, SIDE, decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RAW = ROOT / "raw" / "genvidbench" / "GenVidBench"
EXTRACT = ROOT / "scratch" / "extract" / "s1"
PIXELS = ROOT / "pixels" / "GenVidBench" / "r1"
MAN = ROOT / "manifests"
MAX_WORKERS = int(os.environ.get("DFD_MAX_WORKERS", "6"))


def pixel_path(sample_id: str, codec: str) -> Path:
    h = hashlib.sha1(sample_id.encode()).hexdigest()
    return PIXELS / h[:2] / f"{h}.{codec}"


def extracted_path(row) -> Path:
    return EXTRACT / Path(row["archive"]).stem / row["member_path"]


def cmd_extract(sel: pd.DataFrame, archives: list[str] | None):
    log = json.loads((MAN / "s1_extract_log.json").read_text()) if (MAN / "s1_extract_log.json").exists() else {}
    for arc, g in sel.groupby("archive"):
        if archives and arc not in archives:
            continue
        dest = EXTRACT / Path(arc).stem
        dest.mkdir(parents=True, exist_ok=True)
        todo = [m for m in g.member_path if not (dest / m).exists()]
        t0 = time.time()
        for i in range(0, len(todo), 200):          # batches keep the command line short
            subprocess.run(["unar", "-q", "-f", "-o", str(dest), str(RAW / arc), *todo[i:i + 200]], check=True)
        el = time.time() - t0
        missing = [m for m in g.member_path if not (dest / m).exists()]
        for m in missing:                           # retry one by one (names with wildcard characters)
            subprocess.run(["unar", "-q", "-f", "-o", str(dest), str(RAW / arc), m.replace("[", "\\[").replace("]", "\\]").replace("*", "\\*").replace("?", "\\?")])
        still = [m for m in g.member_path if not (dest / m).exists()]
        nbytes = sum((dest / m).stat().st_size for m in g.member_path if (dest / m).exists())
        log[arc] = {"selected": len(g), "extracted_now": len(todo), "seconds": round(el, 2),
                    "sec_per_video": round(el / max(len(todo), 1), 4), "bytes": nbytes, "missing_after_retry": still}
        print(arc, log[arc], flush=True)
    (MAN / "s1_extract_log.json").write_text(json.dumps(log, indent=1))


def _work(args):
    row, codec = args
    src = extracted_path(row)
    try:
        t0 = time.perf_counter()
        r = sample_video(src, "pyav")
        t1 = time.perf_counter()
        blob = encode_pixels(r["pixels"], codec)
        out = pixel_path(row["sample_id"], codec)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(blob)
        t2 = time.perf_counter()
        ts = r["frame_timestamps"]
        return {**row, "duration_sec": r["duration_sec"], "resolution": f"{r['width']}x{r['height']}", "frame_rate": r["frame_rate"],
                "codec": r["codec"], "frame_timestamps": ts, "frame_indices": r["frame_indices"], "width": r["width"],
                "height": r["height"], "video_bitrate_bps": r["video_bitrate_bps"], "container": r["container"],
                "pixel_path": str(out.relative_to(ROOT)), "pixel_bytes": len(blob),
                "_n_decoded": r["n_decoded"], "_nb_packets": r["nb_packets"], "_file_bytes": r["file_bytes"],
                "_ts_strict": all(a < b for a, b in zip(ts, ts[1:])) if None not in ts else False,
                "_t_probe": r["timing"]["probe"], "_t_decode": r["timing"]["decode"], "_t_resize": r["timing"]["resize"],
                "_t_write": t2 - t1, "_t_total": t2 - t0}
    except Exception as e:  # noqa: BLE001
        return {**row, "_error": repr(e)[:300]}


def cmd_sample(sel: pd.DataFrame, workers: int, codec: str):
    workers = min(workers, MAX_WORKERS)
    rows = sel.to_dict("records")
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_work, [(r, codec) for r in rows], chunksize=4))
    wall = time.time() - t0
    import pickle
    (MAN / "s1_sample_raw.pkl").write_bytes(pickle.dumps(res))   # keep results even if the manifest write fails
    ok = [r for r in res if "_error" not in r]
    bad = [{"sample_id": r["sample_id"], "error": r["_error"]} for r in res if "_error" in r]
    df = pd.DataFrame(ok)
    extra = [c for c in df.columns if c.startswith("_")] + ["s1_seed"]
    stats = df[extra].copy() if len(df) else pd.DataFrame()
    stats.insert(0, "sample_id", df.sample_id)
    stats.insert(1, "generator_or_method", df.generator_or_method)
    stats.to_parquet(MAN / "s1_sample_stats.parquet", index=False)
    import pyarrow.parquet as pq
    pq.write_table(to_table(df.drop(columns=[c for c in extra if c in df]).to_dict("records")), MAN / "s1.parquet")
    log = {"videos": len(rows), "ok": len(ok), "errors": bad, "workers": workers, "codec": codec, "wall_sec": round(wall, 1),
           "videos_per_sec_wall": round(len(ok) / wall, 2)}
    for k in ("_t_probe", "_t_decode", "_t_resize", "_t_write", "_t_total"):
        log[f"median{k}_ms"] = round(float(np.median(stats[k])) * 1e3, 2)
    log["by_generator_median_total_ms"] = (stats.groupby("generator_or_method")._t_total.median() * 1e3).round(1).to_dict()
    log["pixel_bytes_mean"] = float(df.pixel_bytes.mean()); log["pixel_bytes_median"] = float(df.pixel_bytes.median())
    (MAN / "s1_sample_log.json").write_text(json.dumps(log, indent=1))
    print(json.dumps(log, indent=1))


def cmd_verify(contact_sheet: bool):
    df = pd.read_parquet(MAN / "s1.parquet")
    st = pd.read_parquet(MAN / "s1_sample_stats.parquet")
    nulls = {c: int(df[c].isna().sum()) for c in REQUIRED_AFTER_EXTRACTION if df[c].isna().any()}
    bad_shape, read_ms = [], []
    for r in df.itertuples():
        codec = r.pixel_path.rsplit(".", 1)[1]
        t = time.perf_counter(); x = decode_pixels((ROOT / r.pixel_path).read_bytes(), codec); read_ms.append((time.perf_counter() - t) * 1e3)
        if x.shape != (N_FRAMES, SIDE, SIDE, 3) or x.dtype != np.uint8:
            bad_shape.append(r.sample_id)
    strict = st._ts_strict.sum()
    res = {"rows": len(df), "by_stratum": df.groupby(["pair", "label", "generator_or_method"]).size().to_dict(),
           "required_field_nulls": nulls, "bad_shape": bad_shape, "ts_strictly_increasing": int(strict),
           "ts_not_strict": st.loc[~st._ts_strict, ["sample_id", "_n_decoded"]].to_dict("records")[:20],
           "decoded_ne_packets": int((st._n_decoded != st._nb_packets).sum()),
           "read_ms_median": round(float(np.median(read_ms)), 2), "read_ms_p95": round(float(np.percentile(read_ms, 95)), 2)}
    res["by_stratum"] = {"/".join(k): v for k, v in res["by_stratum"].items()}
    if contact_sheet:
        from PIL import Image, ImageDraw
        rng = np.random.default_rng(7)
        pick = df.iloc[rng.choice(len(df), 20, replace=False)]
        tile = 112
        sheet = Image.new("RGB", (tile * 8, (tile + 14) * 20), "white")
        d = ImageDraw.Draw(sheet)
        for k, r in enumerate(pick.itertuples()):
            x = decode_pixels((ROOT / r.pixel_path).read_bytes(), r.pixel_path.rsplit(".", 1)[1])
            y0 = k * (tile + 14)
            d.text((2, y0), f"{r.generator_or_method} {r.label} {r.resolution} {r.frame_rate:.2f}fps {r.duration_sec:.1f}s", fill="black")
            for j in range(8):
                sheet.paste(Image.fromarray(x[j]).resize((tile, tile)), (j * tile, y0 + 14))
        out = ROOT / "scratch" / "s1_contact_sheet.png"
        sheet.save(out)
        res["contact_sheet"] = str(out); res["contact_sheet_samples"] = list(pick.sample_id)
    (MAN / "s1_verify.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--selection", default=str(MAN / "s1_selection.parquet"))
    ap.add_argument("--archives"); ap.add_argument("--workers", type=int, default=MAX_WORKERS); ap.add_argument("--codec", default="png")
    ap.add_argument("--contact-sheet", action="store_true")
    a = ap.parse_args()
    if a.cmd == "extract":
        cmd_extract(pd.read_parquet(a.selection), a.archives.split(",") if a.archives else None)
    elif a.cmd == "sample":
        cmd_sample(pd.read_parquet(a.selection), a.workers, a.codec)
    elif a.cmd == "verify":
        cmd_verify(a.contact_sheet)


if __name__ == "__main__":
    main()
