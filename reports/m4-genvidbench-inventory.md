# M4: GenVidBench inventory (no extraction) and manifest schema

Date: 2026-10-18. Machine: MacBook. Code: `src/dfd/data/manifest.py`, `scripts/build_inventory_genvidbench.py`, `tests/test_manifest.py` (5 tests pass). Output (not in git): `$DFD_DATA_ROOT/manifests/genvidbench_inventory.parquet` (141,995 rows, 15.6 MB) + `.counts.json`. Tags: MEASURED / INFERRED.

## 1. Inputs
- Archives (all verified: size and SHA-256 against HF, CRC test with lsar; `reports/downloads-mac.md`): Pair1 `vript, ms, pika, t2vz, vc2 .rar`; Pair2 `cogvideo, mora, musev, svd .rar` and `hd_vg_130m.rar`.
- **MISMATCH (MEASURED) with reports/genvidbench-pairs.md:** the 4-volume `hd_vg_130m.7z.001-.004` set does not hold the clips directly. Its only member is **`hd_vg_130m.rar`** (80,030,858,235 B, LZMA2, 1 block, CRC 927BBA15). That RAR was unpacked with `7zz x` ("Everything is Ok", 37 s) next to the volumes, and the inventory lists it.
- Labels and prompts: `Pair1_labels.txt`, `Pair2_labels.txt`, `prompt_and_semantic_label/{VidProM_13k,Vript_20k,HDVG_14k}_classes.txt` from the HF repo (15 MB), in `$DFD_DATA_ROOT/meta/genvidbench/`.
- Listing: `lsar -j` (works on the RAR v6 archives that 7zz cannot decode). 2 to 31 s per archive.

## 2. Join rules
- Label lines are `<path> <0|1>`. Paths contain spaces, so each line is split on the **last** space. No duplicate paths.
- Join key: `<Pair>/<archive member path>` (members are `<folder>/<file>`, labels are `Pair1/<folder>/<file>`). The folder gives the generator; a label/folder disagreement raises an error (none occurred).
- `pair_id`: Pair2 file names start with the 5-digit HD-VG index (`00001___…`), shared by the real HD-VG clip and its fakes, so `pair_id = gvb_p2_<index>`. Pair1 and 6.7m get null (Pair1 real and fake share neither prompt nor source, reports/genvidbench-pairs.md).
- Prompt and semantic label: Pair1 fakes by VidProM UUID (`<gen>-<uuid>.mp4`), Vript by scene ID, Pair2 by HD-VG index.
- Naming (decision D3): real rows have `generator_or_method` = real source (`Vript`, `HD-VG-130M`); every row carries `real_source` (the real source of its pair) and `pair` (Pair1/Pair2). `sample_id = gvb:<Pair>/<member path>`.

## 3. Counts (MEASURED) vs reports/genvidbench-pairs.md
| folder | generator / source | label | inventory | expected | label rows | labelled but absent | difference | pair_id filled | prompt filled |
|---|---|---|---|---|---|---|---|---|---|
| vript | Vript | real | 20,131 | 20,131 | 20,131 | 0 | 0 | 0 (Pair1) | 20,131 |
| ms | ModelScope | fake | 13,501 | 13,501 | 13,501 | 0 | 0 | 0 | 13,501 |
| pika | Pika | fake | 13,501 | 13,501 | 13,501 | 0 | 0 | 0 | 13,501 |
| t2vz | Text2Video-Zero | fake | 13,501 | 13,501 | 13,501 | 0 | 0 | 0 | 13,501 |
| vc2 | VideoCrafter2 | fake | 13,501 | 13,501 | 13,501 | 0 | 0 | 0 | 13,501 |
| hd_vg_130m | HD-VG-130M | real | 13,416 | 13,416 | 13,416 | 0 | 0 | 13,416 | 13,416 |
| cogvideo | CogVideo | fake | 13,853 | 13,853 | 13,853 | 0 | 0 | 13,853 | 13,853 |
| mora | Mora | fake | 13,853 | 13,853 | 13,853 | 0 | 0 | 13,853 | 13,853 |
| musev | MuseV | fake | 13,369 | 13,369 | 13,369 | 0 | 0 | 13,369 | 13,369 |
| svd | SVD | fake | 13,369 | 13,369 | 13,369 | 0 | 0 | 13,369 | 13,369 |
| **total** | | | **141,995** | 141,995 | 141,995 | 0 | **0** | 67,860 | 141,995 |

Every archive member is in a label file and every label row is in its archive: **no count difference anywhere.** 415 distinct semantic labels. Pair2 groups by size (clips per pair_id): 5 clips 12,953 (equals genvidbench-pairs.md), 4 clips 416, 3 clips 463, 2 clips 21; 13,853 pair_ids.

Member sizes (bytes, MEASURED):
| stratum | total | median | min | max |
|---|---|---|---|---|
| Vript (real) | 49,369,852,781 | 1,395,323 | 3,000 | 172,820,966 |
| HD-VG-130M (real) | 80,327,857,266 | 2,377,182 | 34,376 | 764,137,234 |
| ModelScope | 2,775,222,550 | 197,961 | 2,933 | 380,616 |
| Pika | 8,375,183,796 | 555,541 | **0** | 3,831,925 |
| Text2Video-Zero | 5,266,973,439 | 365,663 | 262 | 1,221,742 |
| VideoCrafter2 | 8,439,384,222 | 598,442 | 154,216 | 1,517,988 |
| CogVideo | 3,942,494,032 | 268,584 | 52,080 | 1,803,568 |
| Mora | 5,590,170,970 | 357,719 | 38,055 | 2,071,903 |
| MuseV | 25,984,079,701 | 1,926,699 | 106,417 | 5,909,151 |
| SVD | 4,462,281,798 | 292,729 | 16,393 | 1,963,116 |

**Corrupt members (MEASURED):** 17 Pika members are **0 bytes**, exactly the 17 Pika files listed as unreadable in the authors' `dataset_verify/video_check_results.txt` (set equality). The authors' two T2V-Zero entries are 398,504 B and 262 B. 7 more members are under 5 kB (ModelScope 2, T2V-Zero 1, Vript 4) and are probably broken (INFERRED). None of these is in S1. **Correction to `reports/downloads-mac.md` Stage 1:** the earlier note that the 17 Pika files are "intact in the archive" was wrong; they pass the CRC test only because they are empty.

## 4. Manifest schema (`dfd.data.manifest.SCHEMA`) and what can be filled now
| field | spec nullable? | inventory now | note |
|---|---|---|---|
| sample_id, source_dataset, domain, label, generator_or_method, extraction_recipe_version (`r1`), degradation_variant (`clean`) | No | filled | |
| pair_id | Yes | Pair2 filled, Pair1 null | **MISMATCH with data_prep_spec 3.1/8** ("null for most of GenVidBench"): 67,860 of 141,995 (48%) get a pair_id |
| duration_sec, resolution, frame_rate, codec, frame_timestamps | No | **null** (needs ffprobe/extraction) | treated as nullable until Step 3/4; filled for S1 |
| split | No | **null** | **MISMATCH:** the GenVidBench label files have no train/val/test assignment, so the spec's "published split" cannot be read from them (decision D4) |
| face_bbox | Yes | null | face detection not run |
| extras: width, height, video_bitrate_bps, container (P-3 PROPOSED), frame_indices, archive, member_path, member_bytes, pair, real_source, prompt, semantic_label, in_label_file, pixel_path, pixel_bytes | n/a (not in spec) | archive/member/pair/source/prompt filled; the rest null until extraction | |

## 5. Not covered
6.7m archives (Sora, Kling, OpenSora; no labels) are not in the inventory yet. Sora was downloaded and verified at 12:12, Kling and OpenSora are in the watchdog queue. Whether the members decode is tested only for the S1 sample (Step 4).
