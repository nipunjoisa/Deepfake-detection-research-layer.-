"""Encoder and library provenance recorded in every Layer 1 output (inference JSON, calibration sidecar, freeze manifest).

r2 pixels are produced by an ffmpeg/libx264 build, and different builds give slightly different pixels (measured, m34: 38-42 dB PSNR,
embedding cosine >= 0.998, logit shift <= 0.027). So the build is part of the model's identity:
  ffmpeg      first line of `ffmpeg -version` (build string)
  libavcodec  version line of the same output
  libx264     "core <n> r<rev> <hash>" read from the SEI string that libx264 writes into a 1-frame test encode (the build cannot be
              read from `ffmpeg -version` alone); null if ffmpeg has no libx264
  av          PyAV version (and its bundled libavcodec / libavformat numbers)
  torch, open_clip, numpy, python, platform
"""
from __future__ import annotations

import functools
import platform
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

KEYS = ("ffmpeg", "libavcodec", "libx264", "av", "torch", "open_clip", "numpy", "python", "platform")


def _run(cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout
    except Exception:  # noqa: BLE001
        return ""


@functools.lru_cache(maxsize=1)
def ffmpeg_versions() -> dict:
    exe = shutil.which("ffmpeg")
    if exe is None:
        return {"ffmpeg": None, "libavcodec": None, "libx264": None}
    out = _run([exe, "-hide_banner", "-version"]).splitlines()
    first = out[0].strip() if out else None
    avc = next((l.split("/")[0].replace("libavcodec", "").strip() for l in out if l.startswith("libavcodec")), None)
    x264 = None
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "p.mp4"
        r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=64x64:d=0.1", "-c:v", "libx264", "-crf", "23", "-preset", "medium", str(f)],
                           capture_output=True, text=True)
        if r.returncode == 0 and f.exists():
            m = re.search(rb"x264 - core (\d+)(?: r(\d+))?(?: ([0-9a-f]{7,}))?", f.read_bytes())
            if m:
                x264 = "core " + m.group(1).decode() + (f" r{m.group(2).decode()}" if m.group(2) else "") + (f" {m.group(3).decode()}" if m.group(3) else "")
    return {"ffmpeg": first, "libavcodec": avc, "libx264": x264}


def provenance() -> dict:
    import numpy
    import torch
    out = dict(ffmpeg_versions())
    try:
        import av
        out["av"] = av.__version__
    except Exception:  # noqa: BLE001
        out["av"] = None
    try:
        import open_clip
        out["open_clip"] = open_clip.__version__
    except Exception:  # noqa: BLE001
        out["open_clip"] = None
    out.update({"torch": torch.__version__, "numpy": numpy.__version__, "python": platform.python_version(), "platform": platform.platform()})
    return {k: out.get(k) for k in KEYS}


def check_provenance(p: dict) -> None:
    if not isinstance(p, dict) or any(k not in p for k in KEYS):
        raise ValueError(f"provenance needs the keys {KEYS}")
