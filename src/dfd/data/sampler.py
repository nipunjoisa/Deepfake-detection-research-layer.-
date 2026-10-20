"""Frame sampler and 224 pixel master (LOCKED recipe r1, configs/extraction.yaml).

Full frame, 8 frames per video, uniform sampling, ordered, each frame with its index and timestamp (seconds,
relative to the stream start). The whole frame is resized to 224x224 by stretch (no letterbox, no crop; ruling
2026-10-18), uint8 RGB. Resize kernel: extraction.yaml names none, so PIL bicubic (PIL antialiases when
downscaling), as in CLIP's own preprocessing (`Resize(224, interpolation=BICUBIC)`); PROPOSED recipe note in
docs/corrections.md. The same kernel is used for train and eval.

Frame selection: N = number of decoded video frames; indices = np.linspace(0, N - 1, 8, dtype=int) (floor), the
rule DF40's frame lists follow exactly (reports/df40-probe-2.md, df40-hf-mirror.md). Decoding is sequential, so
frame i is the i-th decoded frame, never a seek target (seeking is not frame-exact for many codecs). A video with
fewer than 8 frames gets repeated indices (non-decreasing, so timestamps are not strictly increasing); callers flag it.

Two decode backends with identical selection and resize: PyAV (`backend="pyav"`) and an ffmpeg subprocess
(`backend="ffmpeg"`). See reports/m5-sampler.md for the comparison and the choice.
"""
from __future__ import annotations

import io
import json
import subprocess
import time
import zlib
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

N_FRAMES, SIDE = 8, 224
RESIZE_KERNEL = "PIL.BICUBIC"


def probe(path: str | Path) -> dict:
    """ffprobe metadata of the first video stream; nb_read_packets is an exact packet count (no decode)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames,"
                        "nb_read_packets,bit_rate,duration,start_time,pix_fmt:format=format_name,duration,bit_rate,size",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    s, f = j["streams"][0], j["format"]

    def fps(x):
        try:
            v = float(Fraction(x)); return v if v > 0 else None
        except (ZeroDivisionError, ValueError, TypeError):
            return None
    dur = s.get("duration") or f.get("duration")
    br = s.get("bit_rate") or f.get("bit_rate")
    return {"width": int(s["width"]), "height": int(s["height"]), "codec": s.get("codec_name"),
            "pix_fmt": s.get("pix_fmt"), "frame_rate": fps(s.get("avg_frame_rate")) or fps(s.get("r_frame_rate")),
            "r_frame_rate": s.get("r_frame_rate"), "duration_sec": float(dur) if dur else None,
            "video_bitrate_bps": float(br) if br else None, "container": f.get("format_name"),
            "nb_frames": int(s["nb_frames"]) if s.get("nb_frames", "N/A") not in ("N/A", None) else None,
            "nb_packets": int(s["nb_read_packets"]) if s.get("nb_read_packets") else None,
            "start_time": float(s.get("start_time") or 0.0), "file_bytes": int(f.get("size", 0))}


def uniform_indices(n: int, k: int = N_FRAMES) -> np.ndarray:
    if n < 1:
        raise ValueError("video has no frames")
    return np.linspace(0, n - 1, k, dtype=int)


def resize224(rgb: np.ndarray, pre_short_side: int | None = None) -> np.ndarray:
    """r1: PIL bicubic stretch to 224x224. pre_short_side (variant N1/N2 only, NOT recipe r1): first scale the frame
    so its short side equals that value with an area filter (cv2.INTER_AREA), keeping the aspect ratio."""
    if pre_short_side:
        import cv2
        h, w = rgb.shape[:2]
        k = pre_short_side / min(h, w)
        if k != 1.0:
            rgb = cv2.resize(rgb, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    return np.asarray(Image.fromarray(rgb).resize((SIDE, SIDE), Image.BICUBIC), dtype=np.uint8)


def _decode_pyav(path):
    import av
    with av.open(str(path)) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        tb, t0 = st.time_base, st.start_time or 0
        for fr in c.decode(st):
            pts = fr.pts if fr.pts is not None else fr.dts
            yield fr, (float((pts - t0) * tb) if pts is not None else None)


def sample_pyav(path, n_guess: int | None):
    """One full decode pass using n_guess (ffprobe packet count) to choose indices; the decoded count is checked
    and, if it differs, a second pass re-selects with the true count. Returns (indices, frames, ts, n_decoded)."""
    for attempt in range(2):
        n = n_guess
        want = uniform_indices(n)
        wanted = set(want.tolist())
        pick = {}
        count = 0
        for i, (fr, t) in enumerate(_decode_pyav(path)):
            count = i + 1
            if i in wanted and i not in pick:
                pick[i] = (fr.to_ndarray(format="rgb24"), t)
        if count == n:
            return want, [pick[int(i)][0] for i in want], [pick[int(i)][1] for i in want], count
        n_guess = count   # packet count was wrong: redo with the decoded count
    raise RuntimeError(f"decoded count unstable for {path}")


def sample_ffmpeg(path, meta: dict, n_total: int):
    """ffmpeg selects the frames by decoded index (select=eq(n,i)); showinfo gives their pts_time."""
    want = uniform_indices(n_total)
    expr = "+".join(f"eq(n\\,{int(i)})" for i in sorted(set(want.tolist())))
    w, h = meta["width"], meta["height"]
    r = subprocess.run(["ffmpeg", "-v", "info", "-nostats", "-i", str(path), "-map", "0:v:0", "-vf", f"select='{expr}',showinfo",
                        "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], capture_output=True, check=True)
    raw = np.frombuffer(r.stdout, np.uint8)
    arr = raw.reshape(-1, h, w, 3)
    pts = [float(x.split("pts_time:")[1].split()[0]) for x in r.stderr.decode(errors="replace").splitlines() if "pts_time:" in x]
    uniq = sorted(set(want.tolist()))
    pos = {i: k for k, i in enumerate(uniq)}
    frames = [arr[pos[int(i)]] for i in want]
    # the ffmpeg CLI shifts timestamps by the container start (earliest stream), not the video stream start;
    # index 0 is always selected, so express times relative to frame 0 (= PyAV's pts - video start_time convention)
    ts = [pts[pos[int(i)]] - pts[pos[0]] for i in want] if len(pts) == len(uniq) and 0 in pos else [None] * len(want)
    return want, frames, ts


def sample_video(path: str | Path, backend: str = "pyav", pre_short_side: int | None = None) -> dict:
    """-> {"pixels": (8,224,224,3) uint8, "frame_indices", "frame_timestamps", metadata..., "timing": {...}}"""
    t0 = time.perf_counter()
    meta = probe(path)
    t1 = time.perf_counter()
    n_guess = meta["nb_packets"] or meta["nb_frames"]
    if backend == "pyav":
        idx, frames, ts, n_total = sample_pyav(path, n_guess)
    else:
        n_total = n_guess
        idx, frames, ts = sample_ffmpeg(path, meta, n_total)
    t2 = time.perf_counter()
    pixels = np.stack([resize224(f, pre_short_side) for f in frames])
    t3 = time.perf_counter()
    assert pixels.shape == (N_FRAMES, SIDE, SIDE, 3) and pixels.dtype == np.uint8
    return {**meta, "n_decoded": n_total, "pixels": pixels, "frame_indices": [int(i) for i in idx],
            "frame_timestamps": [round(t, 6) if t is not None else None for t in ts], "resize_kernel": RESIZE_KERNEL,
            "timing": {"probe": t1 - t0, "decode": t2 - t1, "resize": t3 - t2}}


# ---- pixel-master storage
def encode_pixels(pixels: np.ndarray, codec: str = "png") -> bytes:
    """Lossless containers: 'raw' (C-order bytes), 'deflate' (zlib level 6), 'png' (8 PNG frames, length-prefixed)."""
    if codec == "raw":
        return pixels.tobytes()
    if codec == "deflate":
        return zlib.compress(pixels.tobytes(), 6)
    if codec == "png":
        out = io.BytesIO()
        for f in pixels:
            b = io.BytesIO(); Image.fromarray(f).save(b, format="PNG", compress_level=6)
            out.write(len(b.getvalue()).to_bytes(4, "little")); out.write(b.getvalue())
        return out.getvalue()
    raise ValueError(codec)


def decode_pixels(data: bytes, codec: str = "png") -> np.ndarray:
    if codec == "raw":
        return np.frombuffer(data, np.uint8).reshape(N_FRAMES, SIDE, SIDE, 3)
    if codec == "deflate":
        return np.frombuffer(zlib.decompress(data), np.uint8).reshape(N_FRAMES, SIDE, SIDE, 3)
    if codec == "png":
        frames, o = [], 0
        while o < len(data):
            n = int.from_bytes(data[o:o + 4], "little"); o += 4
            frames.append(np.asarray(Image.open(io.BytesIO(data[o:o + n])).convert("RGB"))); o += n
        return np.stack(frames)
    raise ValueError(codec)
