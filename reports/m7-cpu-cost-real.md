# M7: real-data CPU cost (live degradation on the S1 pixel master) and full-build projection

Date: 2026-10-18. Machine: MacBook, Apple M5 (10 cores: 4 Super + 6 Efficiency), 32 GB, on AC power; guard check before the run: AC, lid open, no thermal or performance warning. Code: `scripts/bench_cpu_real.py`, `src/dfd/data/degrade.py` (from the ASUS work, unchanged). Raw output: `$DFD_DATA_ROOT/scratch/bench/m7_cpu.json`. PRELIMINARY.

## 1. Setup
- Data: 800 clips from the S1 PNG pixel master (80 per stratum, seed 0), read from disk on every access, so PNG decoding is part of the cost. Each clip is (8, 224, 224, 3) uint8.
- DataLoader as in `scripts/bench_asus.py cpu`: batch 8 clips, persistent workers, prefetch 4, epoch 0 discarded as warm-up, median of 3 timed epochs. Per-clip seed `make_seed(0, epoch, index)`.
- Configs: `load_only` (read + PNG decode), `p0.5_each` (`DegradeConfig()`: blur, resize, noise, JPEG each with probability 0.5), `all_four_ops` (`DegradeConfig.always()`).
- **Workers 0, 2, 4, 6.** Prompt 12 asked also for 8, but the overrides cap jobs at 6 workers (decision D9), so 8 was not run.

## 2. Throughput (MEASURED)
| config | workers 0 | 2 | 4 | 6 |
|---|---|---|---|---|
| load only, clips/s (frames/s) | 210.3 (1,682) | 385.2 (3,082) | 761.0 (6,088) | 917.2 (7,337) |
| p = 0.5 per op | 98.8 (790) | 190.6 (1,525) | 353.8 (2,830) | 444.1 (3,553) |
| all four ops | 64.4 (515) | 125.4 (1,003) | 223.7 (1,790) | 286.0 (2,288) |
Epoch-to-epoch spread: at most 3% (all values in the JSON).

Single process, ms per 8-frame clip (80 clips): PNG read + decode 4.10, blur 1.79, resize 2.04, noise 5.20, JPEG 1.31, all four via `degrade_clip` 10.52.

## 3. Versus the training rate
The fastest MPS training measured is about 30 images/s (m2/m3, LN-only, fp32). The worst case (all four ops) with 6 workers gives 2,288 frames/s, **about 75x** the training rate; a single process gives 515 frames/s (about 17x); `p0.5_each` with 6 workers gives 3,553 frames/s. **The Mac CPU will not starve MPS training.** For comparison, the ASUS (reports/a1-env-gpu.md, synthetic Celeb-DF cache in RAM) measured 370 frames/s worst case with 4 workers and 51.1 ms per clip for all four ops single-process, against 10.5 ms here.

## 4. Projection: full GenVidBench pixel master on this Mac (arithmetic, not measured)
Inputs (MEASURED in S1, m5/m6): mean in-worker cost per video per stratum (probe + PyAV decode + resize + PNG write) and unar extraction cost per video; effective parallelism of the S1 run = 1,052.6 worker-seconds / 177 s wall = **5.95** with 6 workers.

| stratum | videos (full) | S1 mean ms per video (sample) | extraction ms per video | worker-hours | extraction hours |
|---|---|---|---|---|---|
| HD-VG-130M | 13,416 | 916.7 | 57.8 | 3.42 | 0.22 |
| Vript | 20,131 | 374.7 | 31.6 | 2.10 | 0.18 |
| MuseV | 13,369 | 173.8 | 15.2 | 0.65 | 0.06 |
| Pika | 13,501 | 139.5 | 14.4 | 0.52 | 0.05 |
| Mora | 13,853 | 103.2 | 14.9 | 0.40 | 0.06 |
| SVD | 13,369 | 102.3 | 14.3 | 0.38 | 0.05 |
| CogVideo | 13,853 | 93.9 | 16.5 | 0.36 | 0.06 |
| VideoCrafter2 | 13,501 | 91.3 | 12.7 | 0.34 | 0.05 |
| Text2Video-Zero | 13,501 | 82.2 | 13.3 | 0.31 | 0.05 |
| ModelScope | 13,501 | 63.3 | 13.7 | 0.24 | 0.05 |
| **total** | **141,995** | | | **8.71** | **0.83** |

- **Sampling: about 1.5 h wall** with 6 workers (8.71 / 5.95), **plus about 0.8 h of serial unar extraction**, which can overlap sampling. That is about 1.5 to 2.3 h in total, a sizing figure only.
- Assumptions: (1) S1's per-stratum means represent the full set. The real sources are heavy-tailed (one HD-VG clip of 47,865 frames took 71 s), and S1's HD-VG members average 5.54 MB against 5.99 MB in the full set, so HD-VG may cost about 8% more. (2) Scaling stays linear at 6 workers, as measured in S1. (3) No thermal throttling over a multi-hour run (not tested; the heavy-job guard pauses on thermal pressure). (4) Extraction is streamed in batches: the 80 GB extract-scratch cap is smaller than the full HD-VG content (80.3 GB), so the build must extract, sample and delete per batch.
- Output size: 141,995 x 563,632 B (S1 PNG mean) = **80.0 GB** (raw would be 171.0 GB).
- Seek-based decoding (m5, PROPOSED) would mainly shorten the HD-VG and Vript tails.
