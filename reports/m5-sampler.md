# M5: frame sampler and 224 pixel master

Date: 2026-10-18. Machine: MacBook (Apple M5, 10 cores, 32 GB), on AC power. Code: `src/dfd/data/sampler.py`, `tests/test_sampler.py` (9 pass), `scripts/bench_sampler.py`. Benchmark outputs in `$DFD_DATA_ROOT/scratch/bench/m5_*.json` (not in git). Small samples (30 videos per source); timings are PRELIMINARY.

## 1. Recipe as implemented (LOCKED parts unchanged)
- Full frame, 8 frames per video, uniform, ordered, uint8 RGB, 224x224 **stretch** (your ruling: no letterbox, no crop).
- **Resize kernel:** `configs/extraction.yaml` names none, so I use PIL `Image.BICUBIC` (antialiased when downscaling), CLIP's own kernel. Recorded as **PROPOSED recipe note R-1** in docs/corrections.md and kept fixed for train and eval. `test_stretch_not_crop` checks that a red band at the left edge of a 2:1 frame stays at the left edge with the expected width (28 of 224 px).
- **Index rule:** N = number of decoded frames; indices = `np.linspace(0, N-1, 8, dtype=int)` (floor, the rule DF40's released frame lists follow exactly). Frames come from a sequential decode, never from seeks. N is first taken from ffprobe's exact packet count (`-count_packets`). The decode pass counts frames and re-selects if the counts differ; in every test video they were equal.
- **Timestamps:** seconds = (pts - video stream start_time) x time_base, so frame 0 is at 0.0.
- **Metadata per video (ffprobe):** width, height, avg fps, duration, bitrate (stream, else container), codec, pix_fmt, container, packet count, file bytes.
- Videos with fewer than 8 frames would repeat indices (non-decreasing timestamps); `uniform_indices(3) = [0,0,0,0,1,1,1,2]`. No such video occurred: the shortest are T2V-Zero clips with exactly 8 frames.

## 2. PyAV vs ffmpeg subprocess (20 videos per source compared, 30 timed; MEASURED)
Both backends decode at native resolution and share the same selection and resize code. The ffmpeg backend selects frames with `select=eq(n,i)` and reads `pts_time` from `showinfo`.

| source (30 videos) | resolution / codec | frames per video | PyAV decode ms (median) | ffmpeg decode ms (median) | PyAV wall ms | ffmpeg wall ms | same indices | identical pixels | max timestamp diff |
|---|---|---|---|---|---|---|---|---|---|
| GenVidBench ModelScope (ms) | 256x256 mpeg4, 8 fps | 16 | 2.9 | 18.0 | 26.4 | 36.8 | 20/20 | 20/20 | 0 |
| Vript (real) | 1280x720 h264, 24-30 fps | 58-1,851 | 48.1 | 69.3 | 87.9 | 106.3 | 20/20 | 20/20 | 0 |
| HD-VG-130M (real) | 960x720 to 1920x1080 h264, 30 fps | 61-47,865 | 111.1 | 147.9 | 158.3 | 194.6 | 20/20 | 20/20 | 1e-6 s |
| DF40 fomm (reenactment) | 256x256 mpeg4, 60/72 fps | 702-2,370 | 18.0 | 36.4 | 38.2 | 56.6 | 20/20 | 20/20 | 0 |
| DF40 sadtalker (reenactment) | 600x480 to 1920x1080 mpeg4, 25 fps | 127-156 | 9.4 | 29.8 | 41.1 | 55.3 | 20/20 | 20/20 | 0 |
| DF40 faceswap (face swap, full frame) | 600x480 to 1920x1080 h264 yuv444p, 25/30 fps | 292-861 | 75.6 | 81.7 | 114.8 | 109.5 | 20/20 | 20/20 | 0 |

All 180 timed videos: decoded count = ffprobe packet count (180/180), deterministic (two runs, identical bytes, 180/180), timestamps strictly increasing (180/180). A bug found and fixed during the test: the ffmpeg CLI shifts timestamps by the container start (earliest stream, possibly audio), not the video stream start. The first run therefore showed 0.010 to 0.045 s offsets on HD-VG. The ffmpeg backend now reports times relative to frame 0, and the backends agree to 1e-6 s.

**Choice: PyAV.** Its pixels and indices are identical to ffmpeg's. Its decode step is faster on all six sources (1.1x to 6x: no process start, no pipe, no select filter), and it returns pts directly. On DF40 faceswap the ffmpeg wall time was 5% lower (109.5 vs 114.8 ms); on the other five sources PyAV's wall time is lower by 17 to 32%.

Caveat (MEASURED): full sequential decode costs time proportional to clip length. The longest HD-VG clip in the test (47,865 frames, 26.6 min) took 16.4 s to decode; in S1 the slowest video took 71.4 s with 6 workers in parallel. A keyframe-seek variant (seek to the keyframe before each target index, then decode forward to the exact pts) could cut this, but it must be proven frame-exact against the sequential result first. PROPOSED, not implemented.

## 3. Cost per video in S1 (2,800 videos, 6 worker processes, PyAV, PNG write; MEASURED)
Wall time 177 s, 15.8 videos/s. Most of this run overlapped an `lsar -t` of the 80 GB HD-VG RAR (one core plus disk), so it is a slightly pessimistic number.
Median per video (in-worker): probe 32.7 ms, decode 96.8 ms, resize 15.0 ms, PNG encode + write 23.8 ms, total 187.4 ms (mean 376 ms).

| stratum | total ms median | p95 | max s | decode ms median | frames median / max |
|---|---|---|---|---|---|
| ModelScope | 57.3 | 85.1 | 0.3 | 5.8 | 16 / 16 |
| Text2Video-Zero | 80.8 | 100.4 | 0.1 | 20.6 | 8 / 8 |
| CogVideo | 85.8 | 145.9 | 0.3 | 22.3 | 33 / 33 |
| VideoCrafter2 | 90.9 | 109.0 | 0.1 | 28.1 | 16 / 16 |
| SVD | 102.3 | 119.4 | 0.1 | 29.4 | 14 / 14 |
| Mora | 103.2 | 125.1 | 0.1 | 36.1 | 24 / 25 |
| Pika | 137.3 | 179.2 | 0.2 | 63.3 | 72 / 72 |
| MuseV | 175.9 | 208.2 | 0.3 | 88.4 | 13 / 13 |
| Vript (real) | 309.5 | 814.0 | 2.8 | 191.1 | 192 / 5,091 |
| HD-VG-130M (real) | 463.1 | 1,658.9 | 71.4 | 329.7 | 336 / 47,865 |

Raw-archive extraction (unar, selected members only, non-solid RAR): 13 to 17 ms per fake video, 32 ms per Vript, 58 ms per HD-VG video (`reports/m6-slice-s1.md`).

## 4. Pixel-master bytes and read time (MEASURED)
Raw = 8 x 224 x 224 x 3 = **1,204,224 B** per video. Lossless options: `deflate` = zlib level 6 over the raw array; `png` = 8 PNG frames (PIL, compress_level 6), length-prefixed in one file.

| source (30 videos) | deflate mean B | PNG mean B | PNG / raw | PNG encode ms | PNG read ms | deflate read ms |
|---|---|---|---|---|---|---|
| ModelScope | 920,285 | 691,203 | 57% | 14.1 | 5.9 | 2.1 |
| Vript | 810,930 | 571,162 | 47% | 16.3 | 5.6 | 2.1 |
| HD-VG-130M | 729,965 | 526,897 | 44% | 16.6 | 5.4 | 2.0 |
| DF40 fomm | 616,820 | 359,740 | 30% | 15.9 | 4.6 | 1.7 |
| DF40 sadtalker | 788,331 | 539,106 | 45% | 15.7 | 5.0 | 1.8 |
| DF40 faceswap | 816,686 | 543,911 | 45% | | 4.9 | 1.9 |
| **S1 (2,800 videos, PNG written)** | | **563,632** (median 574,098) | 47% | | 5.3 (p95 6.3) | |

**Choice: PNG** (decision D7). It is the smallest lossless option measured, and its 5.3 ms read per video (8 frames) is about 2% of a 260 ms MPS training step for one clip (m2/m3).

Sizing (arithmetic from the S1 mean; assumes the full set compresses like S1): 141,995 videos x 1,204,224 B = **171.0 GB raw**; x 563,632 B = **80.0 GB PNG**. S1 itself: 1,578,169,276 B (1.58 GB) for 2,800 videos.

## 5. Not yet done
- DF40 face-swap test done (30 videos from `train/faceswap.zip`, row above; the zip arrived at 12:57). The fomm clips are 256x256 face-sized generator output and are **not** full-frame data (reports/df40-hf-mirror.md). sadtalker clips are full-frame (see the DF40 probe tables in reports/downloads-mac.md).
- Seek-based decoding (section 2 caveat) is not implemented.
