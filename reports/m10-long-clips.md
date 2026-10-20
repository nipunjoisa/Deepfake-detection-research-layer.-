# M10: long-clip audit (is a seek-based decoder worth building?)

Date: 2026-10-20. Machine: MacBook. No new decoder. Inputs: S1 ffprobe metadata and sampler timings (`$DFD_DATA_ROOT/manifests/s1.parquet`, `s1_sample_stats.parquet`; 1,400 real videos, a seeded random sample of the 33,547 GenVidBench reals), the full inventory (member bytes only), and keyframe counts of the S1 long clips. Tags: MEASURED / INFERRED.

## 1. Duration of real videos (MEASURED on S1)
| source | n | median s | p90 | p99 | max | > 60 s | > 300 s |
|---|---|---|---|---|---|---|---|
| Vript | 700 | 6.77 | 22.53 | 76.55 | 169.87 | 18 | 0 |
| HD-VG-130M | 700 | 10.86 | 26.76 | 146.51 | 1,595.50 | 21 | 4 |
| all S1 reals | 1,400 | 8.73 | 24.82 | 97.80 | 1,595.50 | 39 (2.8%) | 4 (0.29%) |
| all S1 fakes (reference) | 1,400 | 2.0 | 4.125 | 4.125 | 4.125 | 0 | 0 |

Full set (INFERRED by scaling the random sample; S1 holds 4.2% of the reals): about 2.8% of 33,547, i.e. about 930 real clips over 60 s, and about 0.3%, i.e. about 100 over 300 s (wide uncertainty: the >300 s figure rests on 4 clips). A cross-check with a log-log bytes-to-duration fit on S1 (residual factor 1.6 to 1.7x) predicts only 195 clips over 60 s and a maximum of 248 s, against the 1,595.5 s measured in S1. The fit compresses the tail and is **not used** for the tail estimate.

## 2. Decode time vs duration (MEASURED; PyAV sequential decode, 6 parallel workers, S1 run)
| duration bin | clips | median duration s | median frames | decode ms median | decode ms max | decode s total |
|---|---|---|---|---|---|---|
| < 10 s | 810 | 6.2 | 178 | 192 | 1,229 | 173.0 |
| 10-30 s | 480 | 14.7 | 440 | 374 | 2,034 | 221.8 |
| 30-60 s | 71 | 39.8 | 1,193 | 919 | 3,880 | 81.7 |
| 60-300 s | 35 | 77.0 | 2,309 | 2,106 | 22,592 | 117.8 |
| > 300 s | 4 | 573.8 | 17,196 | 31,666 | 71,096 | 151.9 |
Linear fit: decode_s = -0.195 + 0.001507 x frames (R² = 0.935), i.e. **about 1.5 ms per decoded frame** per worker (with 6 workers running at once). Clips over 60 s are 2.8% of the reals but **36.1% of real decode time** (clips over 300 s alone: 20.4%). Real decode time is 746.2 of 800.1 decode-seconds in S1 (fakes 53.9).

## 3. What seeking could save (keyframes MEASURED, savings INFERRED)
Keyframe interval in the 39 S1 real clips over 60 s (ffprobe `-skip_frame nokey`): median 224 frames, p90 242, max 247, about 7.5 to 8 s at 30 fps; 7 to 571 keyframes per clip.
Model of a frame-exact seek decoder: for each of the 8 targets, seek to the preceding keyframe and decode forward, about half a GOP (112 frames) per target on average, at 1.5 ms per frame, plus 30 ms overhead. For the 39 clips: **269.7 s sequential -> about 46.6 s** (-223 s, about 21% of S1's 1,052.6 worker-seconds).
Scaled to the full GenVidBench build (x 33,547 / 1,400 for the reals): about -5,300 worker-seconds, about -1.5 worker-hours, so the projected sampling wall time drops from about 1.46 h to about 1.2 h with 6 workers (m7).

## 4. Verdict
**Not worth building now.** A single r1 build saves only about 15 minutes, and the decoder would have to be proven frame-exact against the sequential decoder (different code path, B-frames, pts edge cases) before it could touch the ratified r1 recipe. It becomes worth it if the full set is rebuilt several times (for example for r2 normalisation variants, or DF40 full-frame plus CoCoVideo with longer real clips). Long clips also matter for content, not only cost: an 8-frame uniform sample of a 26-minute video spaces frames 3.8 minutes apart, which the duration shortcut in m8 already exposes.
