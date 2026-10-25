"""Video -> 8 x 224 x 224 pixels with the exact training recipes (r2 = N2 re-encode + r1 sampler; r1 = sampler only).

r2 is byte-for-byte the pipeline of scripts/build_n2.py: ffmpeg -an, fps 24, short side 256 (aspect kept, even dimensions),
libx264 CRF 23 preset medium yuv420p (-threads 2), written to a temporary file, then the UNCHANGED r1 sampler
(dfd.data.sampler.sample_video, PyAV backend: 8 frames at np.linspace(0, N-1, 8, dtype=int), PIL bicubic stretch to 224 x 224).
The temporary file is deleted after sampling. Source metadata (width, height, fps, duration, codec, bitrate) is probed from the
ORIGINAL file for audit only and never reaches the model.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from dfd.data.sampler import probe, sample_video

# identical to scripts/build_n2.py
VF = "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'"
X264 = ["-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p"]
VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


class VideoError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        raise VideoError("ffmpeg not found on PATH")
    return exe


def n2_reencode(src: str | Path, dst: str | Path) -> float:
    """Re-encode `src` to `dst` with the N2 recipe. Returns seconds. Raises VideoError with the ffmpeg message on failure."""
    t0 = time.perf_counter()
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-y", "-threads", "2", "-i", str(src), "-map", "0:v:0", "-an", "-vf", VF, *X264, str(dst)],
                       capture_output=True, text=True)
    if r.returncode:
        raise VideoError(f"re-encode failed: {r.stderr.strip()[-300:]}")
    return time.perf_counter() - t0


def source_metadata(path: str | Path) -> dict:
    """Audit metadata of the original file (never a model input)."""
    m = probe(path)
    return {"width": m["width"], "height": m["height"], "fps": m["frame_rate"], "duration_s": m["duration_sec"], "codec": m["codec"],
            "bitrate_bps": m["video_bitrate_bps"], "container": m["container"], "file_bytes": m["file_bytes"]}


def load_pixels(path: str | Path, recipe: str = "r2", tmpdir: str | Path | None = None) -> dict:
    """-> {"pixels": uint8 [8,224,224,3], "frame_timestamps": [8 floats], "frame_indices": [8 ints], "n_decoded": int,
           "source": {...}, "timing_s": {"reencode": s, "sample": s}, "warnings": [...]}"""
    path = Path(path)
    if not path.is_file():
        raise VideoError(f"file not found: {path}")
    if recipe not in ("r1", "r2"):
        raise ValueError("recipe must be 'r1' or 'r2'")
    try:
        src_meta = source_metadata(path)
    except Exception as e:  # noqa: BLE001
        raise VideoError(f"not a readable video: {e}") from e
    warnings, timing, enc = [], {"reencode": 0.0}, None
    try:
        sample_from = path
        if recipe == "r2":
            fd, name = tempfile.mkstemp(suffix=".mp4", prefix="dfd_n2_", dir=str(tmpdir) if tmpdir else None)
            os.close(fd)
            enc = Path(name)
            timing["reencode"] = n2_reencode(path, enc)
            sample_from = enc
        t0 = time.perf_counter()
        s = sample_video(sample_from, "pyav")
        timing["sample"] = time.perf_counter() - t0
    except VideoError:
        raise
    except Exception as e:  # noqa: BLE001
        raise VideoError(f"decode failed: {e!r}") from e
    finally:
        if enc is not None:
            enc.unlink(missing_ok=True)
    px = s["pixels"]
    if px.shape != (8, 224, 224, 3):
        raise VideoError(f"unexpected pixel shape {px.shape}")
    if s["n_decoded"] < 8:
        warnings.append(f"only {s['n_decoded']} frames decoded: repeated frame indices")
    if any(int(f.max()) == int(f.min()) for f in px):
        warnings.append("at least one sampled frame is constant (blank)")
    return {"pixels": px, "frame_timestamps": s["frame_timestamps"], "frame_indices": [int(i) for i in s["frame_indices"]],
            "n_decoded": s["n_decoded"], "source": src_meta, "timing_s": timing, "warnings": warnings}


def list_videos(target: str | Path) -> list[Path]:
    t = Path(target)
    if t.is_file():
        return [t]
    if not t.is_dir():
        raise VideoError(f"not a file or folder: {t}")
    return sorted(p for p in t.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB over uint8 arrays of the same shape (inf if identical)."""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * float(np.log10(255.0 ** 2 / mse))
