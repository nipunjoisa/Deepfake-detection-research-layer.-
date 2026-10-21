# M12: frozen-CLIP embedding cache and the leave-one-generator-out (LOGO) floor table (PRELIMINARY)

Date: 2026-10-21. Machine: MacBook (Apple M5, MPS, fp32), on AC power, lid open, under `caffeinate -i -s`, heavy steps through `scripts/heavy_guard.sh`. **Frozen backbone + linear probe only; the cache is for frozen-backbone work (Correction C-1) and must never be used to train PEFT.** Code: `scripts/embed_cache.py`, `scripts/logo_floor.py`. Data (not in git): `$DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_r1/`, `manifests/m12_logo_floor.json`. In git: `reports/data/clip_vitb16_frozen_r1_shards.json.gz`, `reports/data/m12_logo_floor.csv`, `reports/data/exclusions.csv`.

## 1. Embedding cache (MEASURED)
- Backbone `dfd.models.build_backbone()` (contiguous attention, OpenAI `ViT-B-16-quickgelu`), fp32, MPS, eval, `no_grad`. Input: the stored r1 uint8 224x224 frames / 255, CLIP mean/std. 8 videos (64 frames) per forward, PNG loading prefetched on 6 threads.
- Coverage: **170,683 videos = GenVidBench 156,061** (141,941 labelled + 14,120 6.7m eval-only) **+ DF40 14,622** (7,567 full frame + 7,055 256x256). 1,365,464 images. The prompt expected 14,389 for 6.7m; the measured 14,120 is the corrected count (m11).
- Stored: per-frame 512-d image embeddings, **not** L2-normalised, float16, (n, 8, 512) per shard, 86 shards of 2,000 videos, keyed by `sample_id` in a sidecar per shard. **1,398,246,144 bytes (1.40 GB), exactly the stated expectation.**
- Throughput: **80.6 img/s** sustained (4.71 h, 12:36 to 17:18; 0 sleep events in the power log). The Prompt's 80 to 87 img/s range holds at its lower end.
- Checks: 86 of 86 shards pass the resume check (ids, shape (n,8,512) float16, SHA-256 = sidecar). Cross-check against the independent fp32 S1 embeddings of m9 (same pixels, same backbone): 2,800 of 2,800 videos, max abs difference 0.0039 for values up to 10.36 (half an fp16 step at that magnitude), minimum frame cosine 0.9999996.
- The shard manifest is committed gzipped (2.4 MB; 10.6 MB as plain JSON, because it lists all 170,683 sample_ids). Decision D21.

## 2. LOGO floor table (MEASURED; `reports/data/m12_logo_floor.csv`)
Definitions: video feature = mean of the 8 frame embeddings. **Probe:** StandardScaler + `LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state=0)` (C fixed at the value inner CV chose in nearly every m9 split; class-balanced so the 0.5 threshold gives a meaningful balanced accuracy). **Metadata references:** `HistGradientBoostingClassifier(max_iter=200, random_state=0)` on [fps, height, width, duration, bitrate, codec] ("metadata"), [width, height] ("resolution"), [fps] ("fps"). Train rows are always `split_iid == train` and test rows `split_iid == test` from `splits/genvidbench_r1_split_iid.csv.gz` (grouped, no leakage). (b) trains on every training row except the held-out generator and tests its test clips against the test reals of the same pair and, separately, of the other pair. AUC = ROC AUC, fake positive. **Flag = metadata-only AUC >= 0.99.**

| row | test reals | n fake / real | CLIP AUC | CLIP bal. acc. | metadata AUC | resolution AUC | fps AUC | flag |
|---|---|---|---|---|---|---|---|---|
| (a) random 80/10/10 | both pairs | 10,847 / 3,368 | 0.956 | 0.892 | 1.000 | 1.000 | 0.997 | **≥0.99** |
| LOGO ModelScope | same (Pair1) | 1,351 / 2,027 | 0.899 | 0.799 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO ModelScope | other (Pair2) | 1,351 / 1,341 | 0.850 | 0.766 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO Pika | same (Pair1) | 1,348 / 2,027 | 0.996 | 0.954 | 0.994 | 0.996 | 0.637 | **≥0.99** |
| LOGO Pika | other (Pair2) | 1,348 / 1,341 | 0.993 | 0.919 | 1.000 | 1.000 | 0.612 | **≥0.99** |
| LOGO Text2Video-Zero | same (Pair1) | 1,351 / 2,027 | 0.965 | 0.902 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO Text2Video-Zero | other (Pair2) | 1,351 / 1,341 | 0.941 | 0.865 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO VideoCrafter2 | same (Pair1) | 1,351 / 2,027 | 0.990 | 0.943 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO VideoCrafter2 | other (Pair2) | 1,351 / 1,341 | 0.982 | 0.905 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO CogVideo | same (Pair2) | 1,390 / 1,341 | 0.833 | 0.740 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO CogVideo | other (Pair1) | 1,390 / 2,027 | 0.895 | 0.784 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO Mora | same (Pair2) | 1,390 / 1,341 | 0.962 | 0.895 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO Mora | other (Pair1) | 1,390 / 2,027 | 0.979 | 0.928 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO MuseV | same (Pair2) | 1,333 / 1,341 | 0.682 | 0.621 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO MuseV | other (Pair1) | 1,333 / 2,027 | 0.709 | 0.628 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO SVD | same (Pair2) | 1,333 / 1,341 | 0.645 | 0.567 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| LOGO SVD | other (Pair1) | 1,333 / 2,027 | 0.724 | 0.591 | 1.000 | 1.000 | 1.000 | **≥0.99** |
| (c) train Pair1 -> test Pair2 | Pair2 | 5,446 / 1,341 | 0.788 | 0.691 | 0.947 | 0.892 | 1.000 | no |
| (c) train Pair2 -> test Pair1 | Pair1 | 5,401 / 2,027 | 0.892 | 0.827 | 0.961 | 0.968 | 0.909 | no |

Reading:
- **All 16 single-generator hold-outs and the random split are metadata-degenerate** (metadata-only AUC 0.994 to 1.000). Resolution alone gives 0.996 to 1.000 in every LOGO row; fps alone gives 1.000 everywhere except Pika (0.61 to 0.64), the only generator whose fps (24, or 8) overlaps the reals' range. Only the two whole-pair hold-outs fall below the flag (metadata 0.947 and 0.961); even there fps alone is 1.000 (train Pair1 -> test Pair2) and resolution alone 0.968 (train Pair2 -> test Pair1).
- The frozen-CLIP floor ranges from 0.645 (SVD vs HD-VG) to 0.996 (Pika vs Vript). With the full training set the Pair2 hold-outs (CogVideo 0.833, MuseV 0.682, SVD 0.645) stay the hardest and the Pair1 hold-outs the easiest (0.899 to 0.996), as in m9 on S1. CLIP AUC vs the other pair's reals is close to the same-pair value (within 0.07), so the floor is not just "which real source".
- These AUCs are a floor for a frozen backbone with a linear probe on the mean frame embedding, not a prediction for PEFT.

## 3. Pre-registration check: Pika (Pair1) and CogVideo (Pair2) as hold-outs (report only; no ruling changed)
- **Pika: degenerate by the stated criterion, narrowly.** Metadata-only AUC 0.994 vs same-pair reals (1.000 vs other-pair reals) >= 0.99. Frozen-CLIP AUC 0.996 / 0.993. Pika is nonetheless the least degenerate generator in either pair: it is the only one whose fps overlaps the reals (fps-only AUC 0.637). Its metadata separability comes from resolution (1088x640 / 1024x576; resolution-only AUC 0.996).
- **CogVideo: degenerate.** Metadata 1.000 (same and other pair), resolution 1.000, fps 1.000 (8 fps, 480x480). Frozen-CLIP AUC 0.833 / 0.895.
- **Next-best in the same pair:** none qualifies. In Pair1 every alternative (ModelScope, Text2Video-Zero, VideoCrafter2) has metadata AUC 1.000, so Pika remains the least degenerate Pair1 choice. In Pair2 all four (CogVideo, Mora, MuseV, SVD) are at 1.000 with resolution 1.000 and fps 1.000, so **no non-degenerate single-generator hold-out exists in Pair2.** If one Pair2 generator must be chosen, the metadata criterion cannot separate them; on the frozen-CLIP floor SVD (0.645) and MuseV (0.682) are the hardest, CogVideo (0.833) intermediate, Mora (0.962) the easiest.
- What the numbers point to (options, not a ruling): any single-generator hold-out on GenVidBench is degenerate in metadata, so a result on it must be read together with a metadata-controlled number (matched subset, normalised recipe r2, or the P-3 control). Only the whole-pair hold-out is non-degenerate by this criterion.

## 4. Blank-frame check (MEASURED)
- `n_constant_frames > 0` in **494** GenVidBench videos: **493 labelled + 1 eval-only (Kling)**. DF40: 0.
- **Concentration: all 493 labelled flagged videos are real**: Vript 281 (1.40% of Vript), HD-VG-130M 212 (1.58% of HD-VG); 0 of 108,393 labelled fakes. Pair1 281, Pair2 212. Splits: train 390, val 47, test 56. Constant frames per flagged video: 1 frame 414, 2: 39, 3: 14, 4: 8, 5: 4, 6: 3, 7: 10, 8: 1.
- Effect on the probes (random split, (a)): **with** them CLIP AUC 0.9555 / bal. acc. 0.892, metadata 1.000, resolution 1.000, fps 0.9969; **without** them (train 113,155, test 14,159) CLIP 0.9558 / 0.893, metadata 1.000, resolution 1.000, fps 0.9969. Negligible change.
- Reading: the flag is a perfect label cue within its 1.5% of reals (a constant frame never occurs in a fake; most are single black frames, e.g. fades and cuts in real footage, INFERRED), but it is too rare to move the probe. Options for a ruling: keep (current), drop from training, or keep and report a with/without check in every evaluation.

## 5. DF40 pairing check: BLOCKED on this Mac
The 124 FF++ originals are on the ASUS, not on the MacBook (reports/existing-data-hunt-mac.md: no FaceForensics material on this Mac; repeated search 2026-10-21 found no `original_sequences` or FaceForensics folder). The embedding cache has no FF++ real videos to compare with, so no pair can be confirmed. **0 pairs confirmed; `needs_real_pair` left True for all 14,622 DF40 rows; `reports/data/df40_real_pairs.csv` not written** (an empty mapping would read as a negative result). To run it: copy the 124 originals into `$DFD_DATA_ROOT/raw/ffpp_originals/`, build them with the r1 pipeline, embed them, then match against the DF40 face-swap fakes (file names carry the target/source FF++ IDs) by SHA-256 and by frame cosine > 0.999 on matched indices.

## 6. Exclusion list (item 6)
`$DFD_DATA_ROOT/manifests/exclusions.csv` (copy in git: `reports/data/exclusions.csv`): **54 rows**: too_few_frames 25 (Vript 24, HD-VG 1), zero_byte 17 (Pika), constant_pixels 10 (ModelScope 2, Vript 8), decode_error 2 (Text2Video-Zero). The 25 short clips are part of the 54 (the prompt listed them as 54 + 25). PROPOSED note added to docs/corrections.md: recipe r1 unchanged; these are excluded, not repaired.

## 7. Not supported by these numbers
Anything about a trained PEFT model; anything about DF40 or cross-domain transfer (no real DF40 side here); confidence intervals (single seed, single split).
