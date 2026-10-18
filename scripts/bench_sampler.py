"""Sampler test + benchmark on a folder of videos (PRELIMINARY; small samples).

python scripts/bench_sampler.py <video_dir> --out result.json [--compare 20] [--workers 1]
For every video: PyAV sampling (chosen backend candidate) with timing, determinism (two runs, identical bytes),
storage codecs raw / deflate / png (bytes, encode ms, read ms). For the first --compare videos: the ffmpeg
backend too, checking that both pick the same frame indices, the same timestamps and identical pixels, and that
the decoded frame count equals ffprobe's packet count.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402


def run(path: Path, compare: bool) -> dict:
    t = time.perf_counter(); a = sample_video(path, "pyav"); wall = time.perf_counter() - t
    b = sample_video(path, "pyav")
    rec = {"video": path.name, "file_bytes": a["file_bytes"], "width": a["width"], "height": a["height"], "codec": a["codec"],
           "fps": a["frame_rate"], "duration": a["duration_sec"], "bitrate": a["video_bitrate_bps"], "nb_packets": a["nb_packets"],
           "n_decoded": a["n_decoded"], "indices": a["frame_indices"], "timestamps": a["frame_timestamps"],
           "pyav_ms": {k: round(v * 1e3, 2) for k, v in a["timing"].items()}, "pyav_wall_ms": round(wall * 1e3, 2),
           "deterministic": bool(np.array_equal(a["pixels"], b["pixels"])),
           "ts_strictly_increasing": all(x < y for x, y in zip(a["frame_timestamps"], a["frame_timestamps"][1:]))}
    for codec in ("raw", "deflate", "png"):
        t = time.perf_counter(); blob = encode_pixels(a["pixels"], codec); enc = time.perf_counter() - t
        t = time.perf_counter(); back = decode_pixels(blob, codec); rd = time.perf_counter() - t
        assert np.array_equal(back, a["pixels"]), codec
        rec[f"{codec}_bytes"], rec[f"{codec}_enc_ms"], rec[f"{codec}_read_ms"] = len(blob), round(enc * 1e3, 2), round(rd * 1e3, 2)
    if compare:
        t = time.perf_counter(); c = sample_video(path, "ffmpeg"); wall_f = time.perf_counter() - t
        rec.update({"ffmpeg_ms": {k: round(v * 1e3, 2) for k, v in c["timing"].items()}, "ffmpeg_wall_ms": round(wall_f * 1e3, 2),
                    "same_indices": a["frame_indices"] == c["frame_indices"],
                    "ts_max_abs_diff": max(abs(x - y) for x, y in zip(a["frame_timestamps"], c["frame_timestamps"])) if None not in c["frame_timestamps"] else None,
                    "pixels_identical": bool(np.array_equal(a["pixels"], c["pixels"])),
                    "pixels_max_abs_diff": int(np.abs(a["pixels"].astype(int) - c["pixels"].astype(int)).max())})
    return rec


def summarize(rows):
    def med(k, sub=None):
        v = [r[k][sub] if sub else r[k] for r in rows if (r.get(k) is not None)]
        return round(statistics.median(v), 2) if v else None
    cmp_rows = [r for r in rows if "same_indices" in r]
    return {"videos": len(rows),
            "decoded_eq_packets": sum(r["n_decoded"] == r["nb_packets"] for r in rows),
            "deterministic": sum(r["deterministic"] for r in rows), "ts_increasing": sum(r["ts_strictly_increasing"] for r in rows),
            "median_pyav_ms": {"probe": med("pyav_ms", "probe"), "decode": med("pyav_ms", "decode"), "resize": med("pyav_ms", "resize"), "wall": med("pyav_wall_ms")},
            "median_ffmpeg_ms": {"probe": med("ffmpeg_ms", "probe"), "decode": med("ffmpeg_ms", "decode"), "wall": med("ffmpeg_wall_ms")} if cmp_rows else None,
            "compare_videos": len(cmp_rows), "same_indices": sum(r["same_indices"] for r in cmp_rows),
            "pixels_identical": sum(r["pixels_identical"] for r in cmp_rows),
            "max_pixel_diff": max((r["pixels_max_abs_diff"] for r in cmp_rows), default=None),
            "max_ts_diff": max((r["ts_max_abs_diff"] for r in cmp_rows if r["ts_max_abs_diff"] is not None), default=None),
            "bytes_median": {c: med(f"{c}_bytes") for c in ("raw", "deflate", "png")},
            "bytes_mean": {c: round(statistics.mean(r[f"{c}_bytes"] for r in rows)) for c in ("raw", "deflate", "png")},
            "enc_ms_median": {c: med(f"{c}_enc_ms") for c in ("raw", "deflate", "png")},
            "read_ms_median": {c: med(f"{c}_read_ms") for c in ("raw", "deflate", "png")},
            "resolutions": sorted({f"{r['width']}x{r['height']}" for r in rows}), "codecs": sorted({r["codec"] for r in rows}),
            "fps": sorted({r["fps"] for r in rows}), "n_decoded_range": [min(r["n_decoded"] for r in rows), max(r["n_decoded"] for r in rows)]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video_dir"); ap.add_argument("--out", required=True)
    ap.add_argument("--compare", type=int, default=20); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    vids = sorted(p for p in Path(a.video_dir).rglob("*") if p.suffix.lower() in (".mp4", ".avi", ".mov", ".webm", ".mkv"))
    if a.limit:
        vids = vids[: a.limit]
    rows = []
    for i, v in enumerate(vids):
        try:
            rows.append(run(v, i < a.compare))
        except Exception as e:  # noqa: BLE001 - record and continue
            rows.append({"video": v.name, "ERROR": repr(e)[:300]})
    ok = [r for r in rows if "ERROR" not in r]
    res = {"summary": summarize(ok) if ok else None, "errors": [r for r in rows if "ERROR" in r], "rows": rows}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"summary": res["summary"], "errors": res["errors"]}, indent=1))


if __name__ == "__main__":
    main()
