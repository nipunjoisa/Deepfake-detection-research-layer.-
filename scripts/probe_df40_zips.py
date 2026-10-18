"""DF40 mirror zips: CRC test, member count, and ffprobe of every video WITHOUT extracting the zip.

python scripts/probe_df40_zips.py [zip ...]          # default: every verified zip in raw/df40_hf/train
STORED members are probed in place through ffmpeg's subfile protocol (byte range of the zip); compressed members
are streamed to a temp file in scratch, probed and deleted immediately. Uses at most DFD_MAX_WORKERS (6) threads.
Outputs (not in git): $DFD_DATA_ROOT/manifests/df40_probe/<zip stem>.jsonl and summary.json
"""
from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
SRC = ROOT / "raw" / "df40_hf" / "train"
OUT = ROOT / "manifests" / "df40_probe"
TMP = ROOT / "scratch" / "probe_tmp"
VID = re.compile(r"\.(mp4|avi|mov|mkv|webm|m4v)$", re.I)
WORKERS = int(os.environ.get("DFD_MAX_WORKERS", "6"))
# DF40 README taxonomy (reports/df40-hf-mirror.md)
FACE_SWAP = {"blendface", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "deepfacelab", "uniface"}


def ffprobe(url: str) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_packets,pix_fmt,bit_rate,duration"
                        ":format=duration,bit_rate", "-of", "json", url], capture_output=True, text=True)
    if r.returncode:
        return {"rc": r.returncode, "err": r.stderr.strip()[-200:]}
    j = json.loads(r.stdout); s = (j.get("streams") or [{}])[0]; f = j.get("format", {})
    num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else None
    return {"rc": 0, "codec": s.get("codec_name"), "width": s.get("width"), "height": s.get("height"), "fps": round(fps, 3) if fps else None,
            "frames": int(s["nb_read_packets"]) if s.get("nb_read_packets") else None, "pix_fmt": s.get("pix_fmt"),
            "duration": float(s.get("duration") or f.get("duration") or "nan"), "bitrate": float(s.get("bit_rate") or f.get("bit_rate") or "nan")}


def probe_member(zpath: Path, info: zipfile.ZipInfo) -> dict:
    rec = {"name": info.filename, "bytes": info.file_size, "stored": info.compress_type == zipfile.ZIP_STORED}
    if rec["stored"]:
        with open(zpath, "rb") as fh:
            fh.seek(info.header_offset); h = fh.read(30)
        n, m = struct.unpack("<HH", h[26:30])
        start = info.header_offset + 30 + n + m
        rec.update(ffprobe(f"subfile,,start,{start},end,{start + info.file_size},,:{zpath}"))
    else:
        TMP.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as z, tempfile.NamedTemporaryFile(dir=TMP, suffix=Path(info.filename).suffix) as t:
            with z.open(info) as src:
                while b := src.read(16 << 20):
                    t.write(b)
            t.flush()
            rec.update(ffprobe(t.name))
    return rec


def dist(vals, top=8):
    c = Counter(vals)
    return {str(k): v for k, v in c.most_common(top)} | ({"(other values)": sum(c.values()) - sum(v for _, v in c.most_common(top))} if len(c) > top else {})


def summarize(stem: str, recs: list[dict], crc: str, n_members: int) -> dict:
    ok = [r for r in recs if r.get("rc") == 0]
    fr = np.array([r["frames"] for r in ok if r["frames"]]); du = np.array([r["duration"] for r in ok])
    pct = lambda a: {"min": float(a.min()), "p50": float(np.median(a)), "max": float(a.max())} if len(a) else None
    return {"zip": stem, "category": "face_swap" if stem in FACE_SWAP else "face_reenactment", "crc_test": crc,
            "members": n_members, "videos": len(recs), "probe_errors": len(recs) - len(ok), "stored_members": sum(r["stored"] for r in recs),
            "resolution": dist(f"{r['width']}x{r['height']}" for r in ok), "fps": dist(r["fps"] for r in ok),
            "codec": dist(f"{r['codec']}/{r['pix_fmt']}" for r in ok), "frames": pct(fr), "duration_sec": pct(du),
            "square_256": sum(1 for r in ok if (r["width"], r["height"]) == (256, 256)),
            "max_side_le_512": sum(1 for r in ok if max(r["width"], r["height"]) <= 512)}


def run_zip(zpath: Path) -> dict:
    t = subprocess.run(["7zz", "t", "-bd", str(zpath)], capture_output=True, text=True)
    crc = "Everything is Ok" if "Everything is Ok" in t.stdout else ("FAILED: " + (t.stdout + t.stderr)[-200:])
    with zipfile.ZipFile(zpath) as z:
        infos = [i for i in z.infolist() if not i.is_dir()]
    vids = [i for i in infos if VID.search(i.filename) and not Path(i.filename).name.startswith("._")]
    with ThreadPoolExecutor(WORKERS) as ex:
        recs = list(ex.map(lambda i: probe_member(zpath, i), vids))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{zpath.stem}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return summarize(zpath.stem, recs, crc, len(infos))


def main():
    verified = {l.split("\t")[0] for l in (ROOT / "logs" / "dl_verified.tsv").read_text().splitlines() if l.split("\t")[2] == "yes"}
    zips = [Path(p) for p in sys.argv[1:]] or sorted(p for p in SRC.glob("*.zip") if f"train/{p.name}" in verified)
    summ = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    for z in zips:
        if z.stem in summ:
            continue
        summ[z.stem] = run_zip(z)
        print(json.dumps(summ[z.stem]), flush=True)
        (OUT / "summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
