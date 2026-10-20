# M11: full r1 pixel master (GenVidBench + 6.7m + DF40 mirror train), manifests and split_iid

Date: 2026-10-20. Machine: MacBook (Apple M5), on AC, lid open; every heavy step passed `scripts/heavy_guard.sh` (battery waits at 19:31 and 19:42 logged before the dry run), 6 worker processes. Recipe **r1** (ratified, frozen): PyAV sequential decode, 8 uniform frames (floor linspace over decoded frames), ordered, timestamped (pts - stream start), PIL bicubic 224x224 stretch, PNG pixel master. Code: `scripts/build_full_r1.py` (dry-run / build / merge), `scripts/make_splits.py`, `tests/test_splits.py`. Outputs (not in git unless stated): `$DFD_DATA_ROOT/pixels/{GenVidBench,DF40}/r1/`, `manifests/genvidbench_r1.parquet`, `manifests/df40_r1.parquet`, shards + `failures.csv` + `build_log.json` in `manifests/{genvidbench_r1,df40_r1}/`; **in git:** `splits/genvidbench_r1_split_iid.csv.gz`.

## 1. Step A: dry run and plan (200 videos per archive type)
| archive | extraction videos/s | extraction MB/s | pipeline videos/s (sampling, 6 workers) | failures in sample |
|---|---|---|---|---|
| Pair1/vript.rar | 64.1 | 100.1 | 22.0 | 0 |
| Pair2/hd_vg_130m.rar (inner RAR) | 22.7 | 143.8 | 5.4 | 0 |
| Pair1/pika.rar | 77.0 | 45.4 | 42.1 | 1 (zero_byte, expected) |
| Pair2/musev.rar | 72.9 | 134.4 | 34.8 | 0 |
| Pair1/ms.rar | 82.8 | 16.0 | 99.7 | 0 |
| 6.7m/keling.zip (extracted whole) | 0.75 s for the archive | 1,827 | 26.4 | see MISMATCH below |
| 6.7m/OpenSora_13800.tar.gz (whole) | 3.1 s for the archive | 1,008 | 91.7 | 0 |
Plan (recorded in reports/session-state.md, D16/D17): archives in listing order (sequential reads); RAR chunks of at most 12 GB or 4,000 videos; the next chunk extracted while the current one is sampled (at most 2 chunks in scratch, about 24 GB, under the 60 GB cap); zip and tar.gz extracted whole (largest 11.2 GB). Projected about 1.7 h for GenVidBench; actual 1.81 h.

**MISMATCH found by the dry run (MEASURED):** `6.7m/keling.zip` holds **269** videos (263 `.mp4` + 6 `.mov`), not 538. lsar lists every `__MACOSX/._` AppleDouble twin as a same-named resource fork, so my Stage 4 count doubled the `.mp4` files and missed the `.mov`. The 6.7m total is therefore **14,120** (51 + 269 + 13,800), not the 14,389 stated in Prompt 16, which came from that count. Fixed in the build lister (resource forks skipped) and corrected in reports/downloads-mac.md. No other archive has resource forks.

## 2. Step B / E: build (MEASURED)
GenVidBench (order Pair1 fakes -> Vript -> Pair2 fakes -> HD-VG -> 6.7m):
| archive | videos | built | failed | chunks | wall s | extract s | sample s | videos/s | extracted GB |
|---|---|---|---|---|---|---|---|---|---|
| Pair1/ms.rar | 13,501 | 13,499 | 2 | 4 | 167.7 | 128.5 | 134.3 | 80.5 | 2.74 |
| Pair1/pika.rar | 13,501 | 13,484 | 17 | 4 | 357.9 | 193.9 | 320.5 | 37.7 | 8.26 |
| Pair1/t2vz.rar | 13,501 | 13,499 | 2 | 4 | 225.1 | 140.1 | 193.4 | 60.0 | 5.20 |
| Pair1/vc2.rar | 13,501 | 13,501 | 0 | 4 | 244.7 | 137.8 | 212.8 | 55.2 | 8.33 |
| Pair1/vript.rar | 20,131 | 20,099 | 32 | 5 | 1,588.5 | 1,360.3 | 1,324.4 | 12.7 | 47.77 |
| Pair2/cogvideo.rar | 13,853 | 13,853 | 0 | 4 | 230.8 | 184.3 | 177.1 | 60.0 | 3.90 |
| Pair2/mora.rar | 13,853 | 13,853 | 0 | 4 | 298.0 | 177.0 | 258.8 | 46.5 | 5.52 |
| Pair2/musev.rar | 13,369 | 13,369 | 0 | 4 | 449.2 | 216.8 | 406.1 | 29.8 | 25.65 |
| Pair2/svd.rar | 13,369 | 13,369 | 0 | 4 | 283.3 | 148.6 | 248.5 | 47.2 | 4.40 |
| Pair2/hd_vg_130m.rar | 13,416 | 13,415 | 1 | 7 | 2,475.3 | 2,234.7 | 2,259.6 | 5.4 | 76.45 |
| 6.7m/OpenAI_Sora.zip | 51 | 51 | 0 | 1 | 14.4 | 0.4 | 13.7 | 3.5 | 0.49 |
| 6.7m/keling.zip | 269 | 269 | 0 | 1 | 22.9 | 0.7 | 21.7 | 11.7 | 1.38 |
| 6.7m/OpenSora_13800.tar.gz | 13,800 | 13,800 | 0 | 1 | 158.5 | 3.0 | 154.1 | 87.1 | 3.14 |
| **GenVidBench total** | **156,115** | **156,061** | **54** | 47 | **6,516 (1.81 h)** | | | **24.0** | |
The 2,800 S1 videos were re-verified and reused, not rebuilt (r1 frozen). Extraction runs in parallel with sampling; for Vript and HD-VG it is as slow as sampling, so it was a co-bottleneck there.

DF40 mirror, train zips only (each zip extracted whole):
| group | zips | videos | built | wall s | videos/s |
|---|---|---|---|---|---|
| full frame (8 face-swap + sadtalker + wav2lip) | 10 | 7,567 | 7,567 | 610.0 | 12.4 |
| face-sized 256x256 reenactment (eval_only) | 10 | 7,055 | 7,055 | 152.7 | 46.2 |
| **total** | 20 | **14,622** | **14,622** | **762.7** | 19.2 |
First pass: all 716 wav2lip videos failed `extract_missing`. wav2lip.zip has no top-level folder, and unar then wraps the contents in an extra folder. Fixed with `unar -D`, rebuilt with `--retry-failures`, and the 716 resolved rows were pruned from failures.csv. The final DF40 failures.csv is empty.

## 3. Failures (MEASURED; `manifests/genvidbench_r1/failures.csv`, every one with archive, member and reason)
| reason | count | where | note |
|---|---|---|---|
| zero_byte | 17 | Pika | exactly the 17 0-byte members (= the authors' unreadable list; m4) |
| too_few_frames | 25 | Vript 24, HD-VG 1 | 3 to 7 decoded frames; under r1 these would repeat indices and break the strictly-increasing-timestamp check, so they are excluded (decision D19) |
| constant_pixels | 10 | ModelScope 2 (2,933 B each), Vript 8 (8 to 332 kB) | all 8 sampled frames have a single value |
| decode_error | 2 | Text2Video-Zero | the authors' 2 unreadable T2V-Zero files (262 B and 398,504 B; ffprobe fails) |
| timeout, no_frames, extract_missing | 0 | | |
| **total** | **54** | | |

## 4. Step C: merged manifests and validation (MEASURED)
`genvidbench_r1.parquet`: **156,061 rows** = 141,941 labelled (inventory 141,995 - 54 failures) + 14,120 in 6.7m. Checks:
| check | result |
|---|---|
| every inventory row is built or in failures.csv; no built row outside the inventory | 0 differences both ways |
| required fields non-null (spec + width, height, frame_indices, frame_timestamps) | 0 nulls |
| `pair_id` | non-null for all 67,859 Pair2 rows, null for every Pair1 and 6.7m row |
| every `pixel_path` exists | 156,061 / 156,061 |
| timestamps strictly increasing | 156,061 / 156,061 |
| decoded frames = ffprobe packets | 156,061 / 156,061 |
| videos with at least one constant (e.g. black) frame | 494 (kept, flagged in `n_constant_frames`) |
| `label_source` | `label_file` 141,941; `inferred_all_fake` 14,120 (6.7m, also `eval_only = true`) |
| duplicates across shards | 0 |
**MISMATCH:** only the 6.7m count (14,120 vs 14,389 expected), explained in section 1.

`df40_r1.parquet`: **14,622 rows**, equal to the per-zip probe counts for all 20 zips; `source_dataset = DF40`, `domain = face_forgery`, `label = fake`, `generator_or_method` = method, `archive` = source zip, `video_id` = file stem, `needs_real_pair = true` for all; `framing = full_frame` (7,567, `eval_only = false`) or `face_crop_native` (7,055, `eval_only = true`); 0 required nulls, 0 missing paths, timestamps strictly increasing for all.

## 5. Pixel-master bytes (MEASURED)
| source | videos | bytes | mean B per video |
|---|---|---|---|
| Vript | 20,099 | 11,109,248,500 | 552,726 |
| HD-VG-130M | 13,415 | 7,297,608,121 | 543,989 |
| ModelScope | 13,499 | 9,177,648,447 | 679,876 |
| Pika | 13,484 | 7,885,163,053 | 584,779 |
| Text2Video-Zero | 13,499 | 9,408,344,577 | 696,966 |
| VideoCrafter2 | 13,501 | 8,383,142,599 | 620,928 |
| CogVideo | 13,853 | 5,081,897,491 | 366,845 |
| Mora | 13,853 | 8,897,119,328 | 642,252 |
| MuseV | 13,369 | 7,457,362,587 | 557,810 |
| SVD | 13,369 | 7,834,989,443 | 586,057 |
| Sora / Kling / OpenSora (6.7m) | 51 / 269 / 13,800 | 36,251,354 / 164,919,511 / 7,204,413,068 | 710,811 / 613,084 / 522,059 |
| **GenVidBench total** | **156,061** | **89,938,108,079 (89.9 GB; 84 GiB on disk)** | 576,301 |
| DF40 full frame | 7,567 | 4,130,475,217 | 545,854 |
| DF40 face_crop_native | 7,055 | 2,927,063,304 | 414,892 |
| **DF40 total** | **14,622** | **7,057,538,521 (7.06 GB; 6.6 GiB)** | 482,666 |
The m5 estimate (80.0 GB for 141,995 videos from the S1 mean) compares with 82.5 GB measured for the 141,941 labelled videos (+3%).

Free disk on the data volume: 558.1 GiB before the build, lowest 468.4 GiB during it, **468.4 GiB after** (floor 150 GiB never approached). Extract scratch is empty after the build.

## 6. Step D: split_iid (in git: `splits/genvidbench_r1_split_iid.csv.gz`, 2.96 MB; `tests/test_splits.py` 4 pass)
Columns: sample_id, split_iid, group_id, pair, label, generator_or_method, real_source. Grouping (nothing crosses splits; test asserts it):
- Pair2: `group_id = pair_id` (13,853 groups): the real HD-VG clip and its fakes stay together.
- Pair1 fakes: the VidProM prompt UUID shared by the four generators (13,501 groups).
- Pair1 reals (Vript): **the YouTube source video** (decision D15), so scenes cut from one video do not end up in different splits (1,741 groups among the built clips = 15,242 Pair1 groups - 13,501 prompt groups). The prompt allowed random assignment here; grouping is the stricter, leak-free reading.
- 6.7m: `split_iid = eval_only` (14,120).
Each pool (Pair1 fakes, Vript, Pair2) is shuffled by group with seed 20261020 (+0, +1, +2) and assigned 80/10/10 by cumulative video count. The main cross-generator hold-out is **not** chosen; generator and real_source columns allow any hold-out later.

| split | fake | real | fake share |
|---|---|---|---|
| train | 86,741 | 26,804 | 0.7639 |
| val | 10,839 | 3,342 | 0.7643 |
| test | 10,847 | 3,368 | 0.7631 |
| eval_only (6.7m) | 14,120 | 0 | 1.0 |

Per generator / source:
| pair | generator | train | val | test |
|---|---|---|---|---|
| Pair1 | ModelScope | 10,798 | 1,350 | 1,351 |
| Pair1 | Pika | 10,789 | 1,347 | 1,348 |
| Pair1 | Text2Video-Zero | 10,798 | 1,350 | 1,351 |
| Pair1 | VideoCrafter2 | 10,800 | 1,350 | 1,351 |
| Pair1 | Vript (real) | 16,075 | 1,997 | 2,027 |
| Pair2 | CogVideo | 11,076 | 1,387 | 1,390 |
| Pair2 | Mora | 11,076 | 1,387 | 1,390 |
| Pair2 | MuseV | 10,702 | 1,334 | 1,333 |
| Pair2 | SVD | 10,702 | 1,334 | 1,333 |
| Pair2 | HD-VG-130M (real) | 10,729 | 1,345 | 1,341 |
Fractions within each pair x label: train 0.7998 to 0.8000, val 0.0994 to 0.1003, test 0.1000 to 0.1009. DF40 rows have no split yet (not asked; the real side is pending).

## 7. Not done / open
- DF40 real side (FF++ originals and the sadtalker/wav2lip driving sources) is pending; `needs_real_pair = true` everywhere.
- 494 GenVidBench videos with at least one constant frame are kept and flagged, not excluded; a ruling may want them dropped.
- The 25 too-few-frame clips could be kept under a later recipe that allows repeated indices (r2); r1 excludes them.
