# M6: dev slice S1 (2,800 GenVidBench videos)

Date: 2026-10-18. Machine: MacBook. Code: `scripts/select_s1.py`, `scripts/build_s1.py` (extract / sample / verify). Outputs (not in git): `$DFD_DATA_ROOT/manifests/s1.parquet` (manifest), `s1_selection.parquet`, `s1_sample_stats.parquet`, `s1_extract_log.json`, `s1_sample_log.json`, `s1_verify.json`; pixel master in `$DFD_DATA_ROOT/pixels/GenVidBench/r1/<h[:2]>/<h>.png` (h = sha1(sample_id)); contact sheet `$DFD_DATA_ROOT/scratch/s1_contact_sheet.png`.

## 1. Selection (seed 20261018; decision D5)
| pair | label | generator / source | videos |
|---|---|---|---|
| Pair1 | real | Vript | 700 |
| Pair1 | fake | ModelScope, Pika, Text2Video-Zero, VideoCrafter2 | 175 each |
| Pair2 | real | HD-VG-130M | 700 |
| Pair2 | fake | CogVideo, Mora, MuseV, SVD | 175 each |
| | | **total** | **2,800** (1,400 real, 1,400 fake) |
- Pair2: 700 HD-VG indices drawn only from the 12,953 groups that have all five clips. The 700 reals are those indices, and the indices are split into 4 disjoint blocks of 175, one per generator. **All 700 Pair2 fakes have their paired real in S1**, and no prompt repeats across generators (700 distinct pair_ids).
- Pair1: 700 Vript at random; 700 VidProM prompts (shared by all four Pair1 generators) split into 4 disjoint blocks of 175 (700 distinct prompts). Pair1 has no real/fake pairing.
- Selection is reproducible (same seed, identical sample_ids). No 0-byte or under-5-kB member was selected.

## 2. Extraction cost (unar, selected members only; MEASURED)
All archives are non-solid RAR5 (v6 method), so a member is extracted without decompressing the rest. Part of this ran while an `lsar -t` of the HD-VG RAR was reading the disk.
| archive | videos | seconds | s per video | bytes extracted |
|---|---|---|---|---|
| Pair1/ms.rar | 175 | 2.39 | 0.014 | 35,079,355 |
| Pair1/pika.rar | 175 | 2.52 | 0.014 | 113,113,848 |
| Pair1/t2vz.rar | 175 | 2.32 | 0.013 | 69,195,413 |
| Pair1/vc2.rar | 175 | 2.22 | 0.013 | 107,480,522 |
| Pair1/vript.rar | 700 | 22.09 | 0.032 | 1,597,152,119 |
| Pair2/cogvideo.rar | 175 | 2.90 | 0.017 | 47,067,763 |
| Pair2/hd_vg_130m.rar (inner RAR of the 7z) | 700 | 40.43 | 0.058 | 3,879,948,029 |
| Pair2/mora.rar | 175 | 2.61 | 0.015 | 69,892,108 |
| Pair2/musev.rar | 175 | 2.65 | 0.015 | 337,844,474 |
| Pair2/svd.rar | 175 | 2.50 | 0.014 | 57,635,976 |
All 2,800 extracted, 0 missing, 5.9 GB in `scratch/extract/s1` (under the 80 GB cap). Note: HD-VG first had to be unpacked from the 4-volume 7z into its 80 GB inner RAR (37 s, one-off; reports/downloads-mac.md).

## 3. Sampling (PyAV, 6 workers, PNG; MEASURED)
2,800 of 2,800 OK, 0 errors, 177 s wall (15.8 videos/s). Per-video costs are in reports/m5-sampler.md section 3. Pixel master: 1,578,169,276 B total, mean 563,632 B per video (47% of raw).

## 4. Verification (MEASURED, `build_s1.py verify`)
| check | result |
|---|---|
| rows | 2,800 (strata as in section 1) |
| nulls in required fields (sample_id, source_dataset, domain, label, generator_or_method, recipe, variant, duration_sec, resolution, frame_rate, codec, frame_timestamps, frame_indices, width, height) | **0** |
| pixel files that load with shape (8, 224, 224, 3) uint8 | 2,800 / 2,800 |
| timestamps strictly increasing | 2,800 / 2,800 |
| decoded frames = ffprobe packet count | 2,800 / 2,800 |
| pixel read time (PNG, 8 frames) | median 5.27 ms, p95 6.28 ms |
| `split` | null for all 2,800 (no published split in the label files; decision D4, MISMATCH with spec) |
| `face_bbox` | null (no face detection run) |
| `pair_id` | 1,400 filled (all Pair2 rows), 1,400 null (Pair1) |

## 5. Source metadata per stratum (MEASURED; full detail in Step 6 / m8)
| stratum | resolution | fps | duration s (median, min-max) | codec |
|---|---|---|---|---|
| ModelScope | 256x256 (175) | 8 | 2.0 (2.0-2.0) | mpeg4 |
| Pika | 1088x640 (155), 1024x576 (12), other (8) | 24 (131), 8 (43) | 3.0 (3.0-3.0) | h264 |
| Text2Video-Zero | 512x512 | 4 | 2.0 (2.0-2.0) | h264 |
| VideoCrafter2 | 512x320 | 10 | 1.6 (1.6-1.6) | h264 |
| Vript (real) | 1280x720 (653), 960x720 (13), other | 29.97 (296), 25 (182), other | 6.77 (1.67-169.9) | h264 |
| CogVideo | 480x480 | 8 | 4.125 (4.125-4.125) | h264 |
| Mora | 1024x576 | 10 | 2.4 (2.4-2.5) | h264 |
| MuseV | 1216x640 | 12 | 1.083 (1.083-1.083) | h264 |
| SVD | 1280x704 (173), 960x704 (2) | 10 | 1.4 (1.4-1.4) | h264 |
| HD-VG-130M (real) | 1280x720 (534), 1920x1080 (152), other | 29.97 (317), 30 (313), other | 10.86 (0.97-1,595.5) | h264 |

Every fake generator has a single duration and essentially a single resolution and fps. Every real source has variable durations at 24 to 60 fps. Duration, fps and resolution therefore separate real from fake almost perfectly in S1 (quantified in m8). This is exactly the shortcut the audit controls exist for.

## 6. Contact sheet (20 random videos, seed 7; what I see)
- **No black letterbox or pillarbox bars** in any of the 20 rows. The stretch squeezes 16:9 sources horizontally (1280x720 reals, Mora 1024x576, MuseV 1216x640), as ruled.
- **Watermarks and overlays:** a faint diagonal "shutterstock" watermark on a ModelScope fake (dancer clip); real clips carry channel logos (wolf logo top-right on a Vript clip), burned-in lower-thirds ("Luca Parmitano ESA Astronaut") and a news ticker (HD-VG clip). Fakes show text only where the prompt asked for it (Mora "NEWSY" letters, an SVD webpage screenshot).
- **Scene cuts appear only in the real clips** sampled: ESA logo -> interview; night city -> lab -> graphic; studio interview -> "Cleveland" sign. No fake shows a cut.
- **Motion:** several fakes are almost static across their 8 frames (Mora glasses, CogVideo skateboard, SVD screenshot, VideoCrafter2 spiral); the real clips change more between frames, partly because their 8 frames span a much longer duration.
- **Borders:** one MuseV clip (cricket) shows a bright pink/white vertical band at the left edge in every frame, a generator artefact.
These are visual observations on 20 videos, not measurements.

## 7. Cleanup state
The extracted raw S1 videos (5.9 GB, `scratch/extract/s1`) are kept for Step 6 (motion proxy needs the raw video). They can be deleted after m8; the pixel master is verified.
