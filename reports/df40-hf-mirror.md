# DF40 video mirror check: `ohjoonhee/DF40-Fake-Videos`

Date: 2026-10-16. Machine: ASUS. Tags: MEASURED = computed from a file or API response in this task; INFERRED = my deduction. The mirror is unofficial: no dataset card, no licence shown (tags: size 10K-100K, image and video modality; last modified 2025-11-07; not gated). I downloaded only `train/oneshot.zip` and `train/faceswap.zip` (1.85 GB total) and used the DF40 path JSONs already in `C:\dfd-data\scratch\df40_json` (`faceswap_ff.json`, `faceswap_cdf.json`, `blendface_ff.json`; see `reports/df40-probe.md`). The `one_shot_free` JSON is not among them and I downloaded nothing else, so oneshot could not be matched to a JSON.

## 1. What the mirror holds (MEASURED, file listing)
43 files, 74.06 GB: 22 zips in `test/` and 20 in `train/` (plus `.gitattributes`). Sizes in bytes:

| test/ | bytes | | train/ | bytes |
|---|---|---|---|---|
| MRAA | 92,261,101 | | blendface | 8,280,811,669 |
| blendface | 4,053,531,757 | | dagan | 724,308,794 |
| danet | 526,906,328 | | e4s | 1,952,762,085 |
| deepfacelab | 203,578,321 | | facedancer | 1,279,299,860 |
| facedancer | 1,474,717,364 | | faceswap | 1,205,885,307 |
| faceswap | 1,178,216,458 | | facevid2vid | 229,899,221 |
| facevid2vid | 360,167,106 | | fomm | 627,808,160 |
| fomm | 487,847,301 | | fsgan | 3,544,516,110 |
| fsgan | 1,427,583,921 | | hyperreenact | 695,312,214 |
| heygen | 2,793,397,003 | | inswap | 3,228,791,432 |
| hyperreenact | 113,149,485 | | lia | 1,861,569,253 |
| inswap | 930,177,330 | | mcnet | 678,287,013 |
| lia | 1,628,176,198 | | mobileswap | 3,731,975,244 |
| mcnet | 507,522,384 | | mraa | 117,876,586 |
| mobileswap | 1,574,559,128 | | oneshot | 643,867,625 |
| one_shot | 477,963,063 | | pirender | 880,029,107 |
| pirender | 637,618,811 | | sadtalker | 561,134,262 |
| sadtalker | 332,299,821 | | simswap | 11,179,351,178 |
| simswap | 4,053,478,826 | | tpsm | 656,500,459 |
| tpsm | 264,415,377 | | wav2lip | 2,854,773,348 |
| uniface | 4,171,740,575 | | | |
| wav2lip | 1,831,741,006 | | | |

**Relation to the official release (MEASURED):** the 42 names are exactly the 42 zips of the official Drive folder `df40_videos` (`reports/df40-probe.md`), and the sizes agree with the sizes Drive displayed (Drive shows GiB/MiB at one-decimal precision; 41 of 42 within display rounding, `train/simswap` shown as "10G" vs 10.41 GiB). `train/oneshot.zip` is 643,867,625 bytes on both. So the mirror is, in size and layout, a copy of the official original-video folder (content identity INFERRED from that, and confirmed for FaceSwap in section 4).

**Coverage of DF40's 40 methods** (taxonomy from the DF40 README table; MEASURED):

| Category (count) | Present in the mirror | Absent |
|---|---|---|
| Face-swapping, 10 | test: blendface, deepfacelab, facedancer, faceswap, fsgan, inswap, mobileswap, simswap, uniface. train: blendface, e4s, facedancer, faceswap, fsgan, inswap, mobileswap, simswap | test: e4s. train: deepfacelab, uniface |
| Face-reenactment, 13 | test: danet, facevid2vid, fomm, heygen, hyperreenact, lia, mcnet, MRAA, one_shot, pirender, sadtalker, tpsm, wav2lip. train: dagan, facevid2vid, fomm, hyperreenact, lia, mcnet, mraa, oneshot, pirender, sadtalker, tpsm, wav2lip | train: heygen. (DaGAN appears as `danet` in test and `dagan` in train; same method INFERRED) |
| Entire face synthesis, 12 | none | all 12 (VQGAN, StyleGAN2, StyleGAN3, StyleGAN-XL, SD-2.1, DDPM, RDDM, PixArt, DiT, SiT, MidJourney6, WhichFaceIsReal) |
| Face edit, 5 | none | all 5 (CollabDiff, e4e, StarGAN, StarGANv2, StyleCLIP) |

All 23 video methods (FS + FR) are present in at least one split; the 17 image-only methods are absent, as expected (the DF40 README says their originals are the processed images).

## 2. Downloads (MEASURED)
Expected sizes were stated first. `train/oneshot.zip` 643,867,625 bytes and `train/faceswap.zip` 1,205,885,307 bytes arrived at exactly those sizes. No login or gate. Both zips pass a CRC test, contain no unsafe paths, and hold only `.mp4`. Extracted into `scratch/df40_hf/extracted/` (extraction, not part of the permitted downloads, only unpacks those two zips). Scratch total now: 1,446 files, 3.457 GB.

## 3. Video statistics (ffprobe with decoded frame count on every video; MEASURED)
| | oneshot (719 videos) | faceswap (720 videos) |
|---|---|---|
| names | `oneshot/<target>_<source>.mp4` | `faceswap/<target>_<source>.mp4` |
| resolution | 256x256 for all 719 | 1280x720 x238, 640x480 x176, 1920x1080 x89, 854x480 x70, 656x480 x52, 600x480 x29, 720x480 x20, 654x480 x17, others |
| fps | 60 x349, 72 x347, 57.6 x16, 69.6 x2, 144 x2, 36 x1 | 25 x349, 30 x348, 24 x16, 29 x2, 60 x2, 18 x1 |
| duration (s) | min 6.9, median 16.6, max 53.6 | min 6.9, median 13.8, max 30.0 |
| frames (decoded) | min 702, median 1,105, max 3,594 | min 292, median 375, max 861 |
| bitrate (kb/s) | min 175, median 369, max 1,370 | min 205, median 701, max 4,848 |
| codec / pixel format | mpeg4, yuv420p | h264, yuv444p |
| container frame count = decoded count | 719 of 719 | 720 of 720 |
| ffprobe errors | 0 | 0 |

Oneshot against the matching local FF++ c23 original (96 pairs whose target video we hold): same duration (ratio 1.00 to 1.01) but 2.40 times the frames (original 25 fps vs oneshot 60 fps, or 30 vs 72), and 256x256 instead of the original's resolution.

## 4. Matching against the DF40 JSON (faceswap only; MEASURED)
- `faceswap_ff.json` holds 860 fake keys (train 720, test 140, val 140 with test = val). All **720 zip IDs are in the JSON's train fakes, and all 720 JSON train fakes are in the zip** (no extras either way). JSON frame paths look like `DF40_train/faceswap/frames/137_165/336.png`.
- Frame indices: 644 train videos list 32 frames; for **644 of 644 the listed indices equal `np.linspace(0, N-1, 32, dtype=int)` with N = the fake video's own measured frame count**. 76 videos list fewer than 32 frames (31 x42, 30 x18, 29 x8, 28 down to 12 for the rest); for 76 of 76 the listed indices are a subset of the linspace set. N equals largest listed index + 1 for 712 of 720 videos (the other 8 are in the short lists, last frame missing, probably no face detected: INFERRED).
- Are these the official FF++ FaceSwap videos? Against the local V1 FF++ FaceSwap c23 files, 95 IDs overlap; for all 95 the frame count, resolution, fps and pixel format match and the **SHA-256 hashes are identical (95 of 95)**. So the mirror's `faceswap` videos are the FF++ FaceSwap manipulation videos (identity shown for 95 of 720; the rest INFERRED). Against local Deepfakes and NeuralTextures c23 files for the same IDs: frame counts equal in 45 of 90 (Deepfakes) and 92 of 92 (NeuralTextures, same trimmed timeline; same resolution in only 64 of 92), byte sizes never equal in either, so those are different videos.
- Frame size: for the 96 target originals we hold locally, the faceswap fake has the same width and height and fps as the original, same frame count in 49 and a different count in 47 (the FaceSwap fake is shorter, e.g. `008_990`: 305 frames vs 637 in the original, as FF++ trims manipulations).
- Oneshot: the JSON for `one_shot_free` is not held, so frame lists were not compared (UNTESTED). Its 719 pair IDs are the same IDs as the faceswap ones (719 shared), i.e. the same FF++ target/source pairs.

## 5. Verdict (from the evidence only)
| Question | Answer |
|---|---|
| Full-frame (not face crops)? | **faceswap: CONFIRMED** (native resolutions 600x480 to 1920x1080, equal to the originals' size for the 96 targets we hold). **oneshot: NOT CONFIRMED / contradicted**: all 719 videos are 256x256, a face-sized generator output at 2.4x the frame rate; it cannot be a full-frame source (INFERRED: the crop box needed to paste it back is not in the zip) |
| Corresponds to DF40's entries? | **faceswap: CONFIRMED** (720 of 720 IDs; 644 of 644 linspace-exact; 76 of 76 short lists consistent). **oneshot: NOT TESTED** (no JSON held; pair IDs coincide with the faceswap pairs) |
| Overall for "mirror = DF40's processed release source" | **PARTIAL**: confirmed for face-swap (FS); untested for reenactment, and the one reenactment zip checked is not full-frame |

Real (source) side for these methods: FF++ youtube c23 originals (the JSON's real paths are `FaceForensics++/original_sequences/youtube/c23/frames/<id>/`). We hold 96 of the 720 target IDs (and the same 96 as sources, since each ID appears once as target and once as source) locally in `Deepfake detection project/data/original_sequences/youtube/c23/videos`, 124 of DF40's 859 face-swap real IDs across all splits (from `reports/df40-probe-2.md`). The other 624 target IDs would need FF++ originals from the official source (not downloaded here). No Celeb-DF videos are involved in these two zips.

## 6. Scratch and cleanup
`C:\dfd-data\scratch\df40_hf` holds the two zips (1.850 GB), the extracted videos (1.861 GB) and `ffprobe_all.json`: 3.457 GB, 1,446 files. Nothing deleted. Ask before deleting.

## 7. Could not determine
The oneshot (and any reenactment) JSON match; whether the mirror's other 40 zips match the official ones byte for byte (sizes only); the licence of the mirror (none shown) beyond the original DF40 terms.
