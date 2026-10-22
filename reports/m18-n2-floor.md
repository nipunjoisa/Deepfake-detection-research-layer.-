# M18: recipe r2 (N2 re-encode), S-N2, the N2 frozen-CLIP floor table, and the pre-registered hold-out

Date: 2026-10-22/23. Machine: MacBook (Apple M5, MPS, fp32), AC power, lid open, `caffeinate -i -s`; encode workers 5 at `nice 5` (terminals B and C ran at low priority). **All numbers PRELIMINARY (frozen backbone + linear probe, single split).** Code: `scripts/select_s_n2.py`, `scripts/build_n2.py`, `scripts/embed_cache.py` (DFD_EMB_MANIFEST / DFD_EMB_NAME), `scripts/n2_floor.py`, `scripts/prereg_r2.py`. Rule entry: docs/corrections.md "PROPOSED R-2".

## 1. Recipe r2 and the subset S-N2 (step 1)
- **r2** = r1 + the N2 re-encode before sampling: `ffmpeg -an -vf "fps=24,scale=<short side 256, aspect kept, even>" -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p`, then the unchanged r1 sampler (floor-linspace 8 frames, PIL bicubic 224x224 stretch, PNG). r1 is kept as the original-files axis.
- **S-N2** (`splits/s_n2.csv.gz`, seed 20261022): 12,000 Vript (whole YouTube-source groups; the last group taken partly to hit 12,000), 8,000 HD-VG-130M, 4,000 per fake generator (32,000): **52,000**. All 10,779 videos built in Prompt 20 are included. Roles are the project split: train 39,310, val 4,970, test 7,482, `excluded_blank` 238 (r1 constant-frame videos never train); no group crosses roles. The test share (14.4%) is higher than 10% because every test-split real already built in Prompt 20 was kept.
- **Build list** (62,887): S-N2 52,000 + FF++ originals 1,000 + DF40 full-frame fakes 7,567 + 6.7m open world 2,320 (all 51 Sora, all 269 Kling, the same seeded 2,000 OpenSora as Prompt 20). Already built: 10,779; **to build 52,108**.

## 2. r2 pixel master (step 2)
Stated before the build: 52,108 videos, about 45,300 worker-seconds, about 2.7 h with 5 workers at nice 5 (2.25 h with 6), about 29 GB of PNG. Measured: **52,105 built, 3 failures** (Vript reals whose 8 sampled frames are constant after the re-encode; `exclusions_n2.csv`, copy in `reports/data/`), **2.55 h** wall (20:35 to 23:08), extraction 830 s and processing 8,344 s within that. By priority: (a) FF++ 1,000 + DF40 7,567 in 1,919 s; (b) open world 2,320 in 127 s; (c) S-N2 reals 16,633 in 5,348 s; (d) S-N2 fakes 24,588 in 950 s. Pixel master `$DFD_DATA_ROOT/pixels_n2/` 27 GB (plus the reused 5.98 GB in `pixels_n2eval/`); merged manifest `manifests/n2.parquet` **62,884 rows** (`extraction_recipe_version = r2`, metadata of the re-encoded files). Free disk afterwards 425 GiB.

## 3. N2 frozen-CLIP embeddings (step 3)
Stated: about 503,000 images, about 1.75 h at 80 img/s. Measured: **503,072 images in 1.74 h = 80.3 img/s**, 32 shards of 2,000 videos, float16, **515,149,824 B**, `$DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_n2/` (same format as the r1 cache; shard manifest `reports/data/clip_vitb16_frozen_n2_shards.json.gz`).

## 4. N2 floor table (step 4; `reports/data/m18_n2_floor.csv`)
On S-N2 only (51,997 videos with an r2 entry and embedding). Probe as in m12: mean frame embedding, StandardScaler + `LogisticRegression(C=0.01, class_weight="balanced", random_state=0)`, train role -> test role. Metadata-only reference: `HistGradientBoostingClassifier(max_iter=200, random_state=0)` on the **N2 files' own** width, height, duration and bitrate (every r2 file is 24 fps h264, so fps and codec are constant and dropped). In (b) the reference is trained without the held-out generator, so it measures whether metadata learned on the other generators flags the unseen one. r1 values are from reports/m12-logo-floor.md (full r1 set, not S-N2).

| row | test reals | n fake / real | N2 CLIP AUC | N2 CLIP bal. acc. | N2 metadata AUC | duration AUC | bitrate AUC | resolution AUC | r1 CLIP AUC | r1 metadata AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) random split | both | 4,115 / 3,367 | 0.908 | 0.835 | 1.000 | 0.993 | 0.580 | 0.929 | 0.956 | 1.000 |
| LOGO ModelScope | same (Pair1) | 514 / 2,026 | 0.957 | 0.869 | 1.000 | 0.998 | 0.430 | 0.992 | 0.899 | 1.000 |
| LOGO ModelScope | other (Pair2) | 514 / 1,341 | 0.968 | 0.899 | 1.000 | 0.998 | 0.376 | 0.996 | 0.850 | 1.000 |
| LOGO Pika | same (Pair1) | 509 / 2,026 | 0.956 | 0.874 | **0.972** | 0.923 | 0.572 | 0.945 | 0.996 | 0.994 |
| LOGO Pika | other (Pair2) | 509 / 1,341 | 0.968 | 0.904 | 0.988 | 0.995 | 0.570 | 0.954 | 0.993 | 1.000 |
| LOGO Text2Video-Zero | same (Pair1) | 511 / 2,026 | 0.982 | 0.883 | 1.000 | 0.998 | 0.480 | 0.992 | 0.965 | 1.000 |
| LOGO Text2Video-Zero | other (Pair2) | 511 / 1,341 | 0.987 | 0.913 | 1.000 | 0.998 | 0.437 | 0.996 | 0.941 | 1.000 |
| LOGO VideoCrafter2 | same (Pair1) | 519 / 2,026 | 0.967 | 0.873 | 0.992 | 0.961 | 0.489 | 0.049 | 0.990 | 1.000 |
| LOGO VideoCrafter2 | other (Pair2) | 519 / 1,341 | 0.976 | 0.903 | 0.999 | 0.996 | 0.451 | 0.012 | 0.982 | 1.000 |
| LOGO CogVideo | same (Pair2) | 531 / 1,341 | 0.982 | 0.911 | **0.498** | 0.498 | 0.550 | 0.996 | 0.833 | 1.000 |
| LOGO CogVideo | other (Pair1) | 531 / 2,026 | 0.973 | 0.883 | 0.480 | 0.480 | 0.544 | 0.992 | 0.895 | 1.000 |
| LOGO Mora | same (Pair2) | 529 / 1,341 | **0.900** | 0.832 | **0.581** | 0.997 | 0.549 | 0.503 | 0.962 | 1.000 |
| LOGO Mora | other (Pair1) | 529 / 2,026 | 0.874 | 0.799 | 0.543 | 0.958 | 0.575 | 0.499 | 0.979 | 1.000 |
| LOGO MuseV | same (Pair2) | 509 / 1,341 | 0.619 | 0.570 | 0.999 | 0.999 | 0.641 | 0.011 | 0.682 | 1.000 |
| LOGO MuseV | other (Pair1) | 509 / 2,026 | 0.580 | 0.545 | 0.998 | 0.999 | 0.656 | 0.048 | 0.709 | 1.000 |
| LOGO SVD | same (Pair2) | 493 / 1,341 | 0.601 | 0.560 | 0.999 | 0.999 | 0.545 | 0.035 | 0.645 | 1.000 |
| LOGO SVD | other (Pair1) | 493 / 2,026 | 0.581 | 0.545 | 0.989 | 1.000 | 0.575 | 0.071 | 0.724 | 1.000 |
| (c) train Pair1 -> test Pair2 | Pair2 | 2,062 / 1,341 | 0.770 | 0.701 | 0.860 | 0.870 | 0.493 | 0.637 | 0.788 | 0.947 |
| (c) train Pair2 -> test Pair1 | Pair1 | 2,053 / 2,026 | 0.909 | 0.761 | 0.993 | 0.973 | 0.532 | 0.690 | 0.892 | 0.961 |

Reading:
- r2 removes fps and codec and equalises resolution and compression, but **duration** is untouched. It still flags most held-out generators (duration AUC 0.92 to 1.00 for 6 of 8 generators; 0.48 to 0.50 for CogVideo, whose 4.125 s clips sit inside the reals' range, below the other fakes'). Bitrate after the common re-encode is weak (0.38 to 0.66). Resolution AUCs far below 0.5 (VideoCrafter2, MuseV, SVD) mean the trees extrapolate the wrong way for an aspect ratio they never saw; the combined metadata AUC still sees through it via duration.
- Frozen-CLIP floors move both ways under r2: the random split drops (0.956 -> 0.908) and Pika drops (0.996 -> 0.956); ModelScope, CogVideo and T2V-Zero rise (they become easier against re-encoded reals); MuseV and SVD stay near chance (0.60 to 0.62).

## 5. PRE-REGISTRATION (step 5): **commit `e0d55f5595ae2b803582a628d75c9428560e1746`** (`e0d55f5`)
The rule was coded and committed before any N2 floor number existed (commit `9eb499f`, `scripts/prereg_r2.py`); it was applied mechanically to the table above, and the outcome plus the split file were committed on their own (`e0d55f5`) **before any r2 training**. No trained model was used.
| generator | pair | Gate 1: N2 metadata AUC < 0.99 | Gate 2: N2 CLIP AUC in [0.65, 0.95] | candidate |
|---|---|---|---|---|
| ModelScope | Pair1 | 1.000 fail | 0.957 fail | no |
| Pika | Pair1 | 0.972 pass | **0.956 fail (by 0.006)** | no |
| Text2Video-Zero | Pair1 | 1.000 fail | 0.982 fail | no |
| VideoCrafter2 | Pair1 | **0.992 fail (by 0.002)** | 0.967 fail | no |
| CogVideo | Pair2 | 0.498 pass | 0.982 fail | no |
| **Mora** | Pair2 | **0.581 pass** | **0.900 pass** | **yes** |
| MuseV | Pair2 | 0.999 fail | 0.619 fail | no |
| SVD | Pair2 | 0.999 fail | 0.601 fail | no |
- **Primary hold-out: Mora** (the only candidate; transformer-based, its family partner CogVideo stays in training). **Secondary: none**: no Pair1 generator passes both gates (Pika misses Gate 2 by 0.006, VideoCrafter2 misses Gate 1 by 0.002).
- Split file `splits/holdout_r2_primary.csv.gz` (role columns as in Prompt 20): train 36,221 (of which 75 more have a constant frame after the re-encode and are dropped by the trainer's blank filter), val 4,588, test_seen 6,953, excluded_blank 238, none 4,000 (the Mora fakes); hold-out = 4,000 Mora fakes + 1,341 test HD-VG reals (5,341), leak-free subset (group in the test split) 1,870. Checked: no Mora video in train or val; no group crosses roles.
