# m17: FaceForensics++ originals (c23), r1 build, DF40 pairing check

Date: 2026-10-21. Machine: MacBook (MPS), AC power, `caffeinate -i -s`, all jobs under `nice -n 10`, at most 2 workers. Ran beside Prompt 20 (training) and Prompt 22 (CoCoVideo download); none of their files or processes were touched. Tags: MEASURED unless marked INFERRED or UNVERIFIED.

FaceForensics++ Terms of Use apply: no video, no download-script output and not the download script are in git. The script is at `scripts/vendor/` and excluded locally through `.git/info/exclude`.

## 1. Download script (step 1)
- `http://kaldir.vc.in.tum.de/faceforensics_download_v4.py` answers **301 to https** (`https://kaldir.vc.in.tum.de:443/...`). The https file is a Python script: 260 lines, 10,727 B, `text/x-python`, SHA-256 `5d0b220ad0c88bba9d80f45426aef48a89d182e88956ded85c8a9d310f8d04d0`.
- I read the whole script. It only does the following:
  - Fetches `misc/filelist.json` and the video files from the chosen server (EU2 = `http://kaldir.vc.in.tum.de/faceforensics/v3/`, which redirects to https) with `urllib`.
  - Writes each file to a `tempfile` in the output directory, then renames it. It skips files that already exist.
  - Has no other network, shell or file-system activity.
- Points worth knowing:
  1. **Terms-of-use prompt.** The script asks on stdin to confirm the FaceForensics ToS (`.../webpage/FaceForensics_TOS.pdf`). The task states the ToS applies, so I answered it with a newline.
  2. **No checksum.** Plain urllib with no checksum verification. Integrity here comes from the byte sizes (section 2) and full decodes (section 3).
  3. **Stray temp files possible.** An interrupted download leaves an orphan `tmpXXXX` file, which the script never cleans. None was left; the single run finished.
  4. **MISMATCH: no size estimate.** The task expected a printed size estimate. The script prints none, except "~40gb" for the YouTube zip. I measured the size with HEAD requests instead.
- `--help` options: `-d {original_youtube_videos, original_youtube_videos_info, original, DeepFakeDetection_original, Deepfakes, DeepFakeDetection, Face2Face, FaceShifter, FaceSwap, NeuralTextures, all}` (default `all`), `-c {raw,c23,c40}` (default raw), `-t {videos,masks,models}`, `-n NUM_VIDEOS`, `--server {EU,EU2,CA}` (default EU).

## 2. Size and download (steps 2-3)
- Server file list: 500 pairs = 1,000 ids, 000-999.
- HEAD on all 1,000 c23 originals: 1,000 x HTTP 200, **1,936,585,266 B (1.937 GB / 1.804 GiB)**, smallest 338,457 B (472), largest 14,108,187 B (549).
- Free disk before download: 462 GiB. Under the 60 GB limit, so I went ahead.
- Command: `python -I faceforensics_download_v4.py $DFD_DATA_ROOT/raw/ffpp -d original -c c23 -t videos --server EU2`. One run, no resume needed: 41 min 35 s at about 2 s per file, exit 0.
- Nothing else was downloaded: no manipulated videos, masks or other compressions.
- Result: `raw/ffpp/original_sequences/youtube/c23/videos/`, **1,000 mp4, ids 000-999, none missing or extra, no temp files**. Every file size equals its HEAD Content-Length (0 mismatches), 1,936,585,266 B in total.

## 3. Verification (step 4)
- ffprobe: return code 0 and empty stderr for 1,000 of 1,000 files.
- PyAV: every file was fully decoded. The r1 indices always include frame 0 and frame N-1, so the first and last frames were decoded for 1,000 of 1,000 videos. Decoded count equals the packet count for all of them; 0 failures.
- SHA-256 of every file: `$DFD_DATA_ROOT/manifests/ffpp_originals_sha256.csv` (not in git).
- Inventory: `reports/data/ffpp_originals_inventory.csv` (video_id, width, height, fps, frames, codec, bitrate_bps, duration_sec, file_bytes, pix_fmt, ffprobe result, split). Summary:

| field | values |
|---|---|
| resolution | 1280x720 325, 640x480 257, 1920x1080 123, 854x480 98, 656x480 66, 600x480 48, other 83 |
| fps | 30: 480, 25: 479, 24: 25, 60: 7, 15: 4, 29: 2, 50: 2, 18: 1 |
| codec | h264 1,000 (yuv444p as in the ASUS copies) |
| frames | min 287, median 457.5, max 1,814 |
| bitrate | min 139 kb/s, median 648 kb/s, max 4,904 kb/s |
| duration | min 5.07 s, median 16.64 s, max 72.56 s |

- ASUS check against `reports/data/ff_originals_inventory.csv` (Prompt 21 Part A, 124 originals): all **124 found by file name, and 124 of 124 are SHA-256 identical**.
- Embedding cross-check: for the same 124 ids, the Part A embeddings (ASUS, CUDA) and this run's (Mac, MPS) have identical r1 frame indices. Minimum per-frame cosine is 0.99999976.

## 4. Recipe-r1 pixel master, manifest, embeddings (step 5)
- **Pixels:** `$DFD_DATA_ROOT/pixels/ffpp/r1/<sha1[:2]>/<sha1>.png`, where sha1 is of `sample_id = ffpp:original_sequences/youtube/c23/videos/<id>.mp4`.
  - Recipe: `sample_video(..., "pyav")` with 8 floor-linspace frames, bicubic 224x224 stretch, lossless PNG.
  - Each file was written, re-read byte-identical and decoded to the same array; 0 constant frames.
  - 1,000 videos in 159 s with 2 workers.
- **Manifest:** `$DFD_DATA_ROOT/manifests/ffpp_r1.parquet`, 1,000 rows in the standard schema (`dfd.data.manifest.to_table`). Field values:
  - `source_dataset=ffpp`, `domain=face_forgery`, `label=real`.
  - `generator_or_method=null`, `real_source="youtube original"`, `pair_id=null` (fakes pair to these by name; see section 5).
  - `framing=full_frame`, `needs_real_pair=False`, `eval_only=False`, `label_source=official_release`.
  - Not in git: `.gitignore` excludes `*.parquet` and manifests live under the data root.
- **Split:** from the official FF++ lists, train 720 / val 140 / test 140, with no overlap and a union of 000-999. Source: `https://raw.githubusercontent.com/ondyari/FaceForensics/b952e41cba017eb37593c39e12bd884a934791e1/dataset/splits/{train,val,test}.json` (master HEAD, commit date 2020-07-15). Copies and `COMMIT.txt` are in `$DFD_DATA_ROOT/raw/ffpp/splits/`.
- **Embeddings:** frozen CLIP via `dfd.models.build_backbone()`, fp32 on MPS, eval, 8 videos per batch.
  - Same format as the Prompt 18 cache: `$DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_r1_ffpp/shard_00000.npy`, float16 (1000, 8, 512), not L2-normalised, with a `.json` sidecar.
  - Shard manifest in git: `reports/data/clip_vitb16_frozen_r1_ffpp_shards.json.gz`.
  - Speed: 8,000 images in 168 s (47.6 img/s, shared machine).
- Code: `scripts/ffpp_originals.py` (build / embed / pair / verify / apply / split). Committed in the follow-up (section 9), as instructed.

## 5. DF40 pairing check (step 6)
**Scope.** The full-frame DF40 fakes number 7,567. The 8 face-swap methods give 6,143 of them:

| method | fakes |
|---|---|
| blendface | 712 |
| e4s | 718 |
| facedancer | 716 |
| faceswap | 720 |
| fsgan | 686 |
| inswap | 883 |
| mobileswap | 719 |
| simswap | 989 |

The other two full-frame methods are sadtalker (708) and wav2lip (716).
- All 6,143 face-swap ids match `\d{3}_\d{3}`, all ids are unique within their method, and **both named ids are among the 1,000 originals for 6,143 of 6,143**. No face-swap fake points to a missing original.
- The mirror's full-frame zips are all FF-domain: no Celeb-DF-domain (`id*_id*_*`) names appear in any full-frame method. The DF40 CDF-domain data is test-only and not in our train-zip mirror (INFERRED from the README's ff/cdf folder layout). So **no face-swap group stays `needs_real_pair` for domain reasons.**

**Method.**
- Sample: 300 face-swap fakes, stratified (37-38 per method, seed 0), plus 20 sadtalker and 20 wav2lip for information.
- For each sampled fake, both named originals (first and second id) are decoded at the fake's own r1 frame indices and resized with r1. Two measures are taken:
  1. Frozen-CLIP cosine per frame, against the fake's cached Prompt 18 embedding. That cache equals a fresh recompute (cosine 1.0, checked on 20 fakes).
  2. Pixel PSNR per frame on the 224x224 r1 pixels.
- Where the fake is 1-2 frames longer than its original (e4s 25, facedancer 13, simswap 1 of the sample), the out-of-range frame is skipped: at least 7 of 8 frames are always compared.
- Per method, the "real" position is the id whose frames match.

**Results (MEASURED, 300 sampled face-swap fakes).**

| method | n | real = | rule agrees | PSNR matched, median (min) | PSNR other id, median (max) | cos matched, per-video min (median / max) | cos other id, median | cos > 0.999 on all frames |
|---|---|---|---|---|---|---|---|---|
| blendface | 38 | first id | 38/38 | 27.5 (25.5) | 7.6 (10.0) | 0.952 / 0.991 | 0.617 | 0 |
| e4s | 38 | first id | 38/38 | 28.0 (20.1) | 8.2 (11.3) | 0.880 / 0.990 | 0.621 | 0 |
| facedancer | 38 | first id | 38/38 | 34.7 (29.9) | 8.4 (14.6) | 0.949 / 0.986 | 0.632 | 0 |
| faceswap | 38 | first id | 38/38 | 35.9 (28.7) | 8.5 (13.2) | 0.951 / 0.996 | 0.601 | 0 |
| **fsgan** | 37 | **second id** | 37/37 | 33.6 (28.0) | 7.9 (14.7) | 0.926 / 0.980 | 0.648 | 0 |
| inswap | 37 | first id | 37/37 | 34.3 (28.1) | 8.3 (11.2) | 0.946 / 0.994 | 0.624 | 0 |
| mobileswap | 37 | first id | 37/37 | 38.3 (31.1) | 8.5 (12.0) | 0.955 / 0.982 | 0.605 | 0 |
| simswap | 37 | first id | 37/37 | 28.1 (24.3) | 7.6 (10.7) | 0.961 / 0.987 | 0.665 | 0 |

- **The stated criterion fails.** Cosine > 0.999 verifies **0 of 300**: no frame of any sampled fake exceeds 0.999, and the best per-video minimum is 0.996.
  - Why (INFERRED): a face-swap fake differs from its original in the face region, so its frozen-CLIP frame embedding cannot equal the original's. Cosine > 0.999 is the right test for identical files, not for a fake against its source.
  - Prompt 20 step 6 reached the same result on 997 candidates (0 confirmed; name-matched median 0.962 vs random 0.514).
- **The name mapping itself is strongly supported.** For all 300 of 300 sampled fakes, the per-method rule picks the original whose pixels match: the matched median PSNR is never below 20.1 dB, and the other id's median PSNR is never above 14.7 dB.
- **MISMATCH (task text vs data): fsgan names are `source_target`.** fsgan's background video is the **second** id (37 of 37). The task assumed "real = original of the first (target) id" for all methods. For fsgan that maps 686 fakes to the wrong video. Prompt 20's 94 fsgan rows used the first id; they were annotated first, then **fixed in the follow-up** (section 9).
- **SHA-256 identity check: not applicable here.** The per-id list of the 95 DF40 faceswap videos that are SHA-identical to local FaceSwap c23 copies (reports/df40-hf-mirror.md) is not recorded anywhere on this Mac or in git. Prompt 20 also found `sha_identical=False` for all its rows. So no pair is verified by SHA identity in this task.
- **Split leak risk (surprising).** The mapped originals follow the official FF++ split as follows:
  - blendface, e4s, facedancer, faceswap, fsgan and mobileswap map only to FF++ **train** originals.
  - **inswap** maps to 664 train + 101 val + 118 test originals.
  - **simswap** maps to 714 train + 135 val + 140 test originals.

  All of these are in DF40's `train/` zips. If reals take the official FF++ split while these fakes are all train, 219 inswap and 275 simswap train fakes share background video with val/test reals. A grouped split by original id avoids this. That needs a ruling.

**Output: `reports/data/df40_real_pairs.csv`.** Prompt 20 step 6 wrote it first, so it is **extended, not overwritten**:
- Its 997 rows and values are kept, and new columns are added: `video_id, real_video_id, method, verified, added_by, note, checked_m17, psnr_match_median, psnr_other_id_median, rule_agrees`.
- 5,428 rows were appended, one per face-swap fake not already present as (method, fake, original). 715 were already present.
- The file now covers all **6,143 face-swap fakes with the correct original**, plus Prompt 20's 188 sadtalker/wav2lip rows and its 94 wrong-id fsgan rows.
- `verified = Y` for 0 rows under the stated criterion.
- Per-sample detail: `reports/data/df40_pair_check.csv`. Per-method summary: `reports/data/df40_pair_check_summary.csv`.

**Manifest update (first pass): none made.** Superseded by the follow-up ruling and the manifest update in section 9. The task allowed `needs_real_pair=False` only for verified pairs, and 0 are verified under the stated criterion. So `df40_r1.parquet` is unchanged and all 14,622 rows stay `True`. (The manifest is a gitignored parquet in the data root anyway, so a "manifest update commit" could only carry the CSV.)
- (Proposed at the time, since ruled on; see section 9.) One option was to accept the pixel test as verification: matched-id PSNR ≥ 20 dB and other-id PSNR ≤ 15 dB on the compared frames, which 300 of 300 pass. Then either flip `needs_real_pair` on the 300 checked fakes, or run the same test on all 6,143 (about 1 h on 2 workers) and flip those that pass.

## 6. sadtalker and wav2lip (step 7)
- **Names:** `<FF++ id>_<11-char YouTube id>_<5xxxx>`, for example `451_avuhY7D71sQ_50035`.
  - 708 / 716 fakes, one FF++ id per fake, 720 distinct FF++ ids, all in the FF++ **train** split.
  - The YouTube part: 270 distinct ids, each used with 1-8 FF ids. Clip numbers run 50001-50070.
  - 704 name stems are shared by both methods.
- **DF40 paper** (arXiv 2406.13495; README table: real data source "FF++ & CDF", "Audio Driven"):
  - "we choose FF++ and CDF as the real data sources".
  - For audio-driven methods, "the audio and text data to be used for driving is randomly sampled from LRS3".
  - So the **visual source is the FF++ original of the first id (among our 1,000)**, and the second part is an LRS3 clip id, used as the driving **audio**. The LRS3 link is INFERRED from the paper plus LRS3's `<YouTube id>/<5-digit clip>` naming.
- **Measured** on 20 of each, first-id original at the fake's frame indices:
  - **wav2lip:** cosine min 0.986, median 0.990; PSNR median 28.1 dB. It edits the mouth only and keeps the original's frames, so it pairs to the FF++ original like the face-swap methods.
  - **sadtalker:** cosine min 0.908, median 0.945; PSNR median 18.9 dB, falling over the clip, e.g. 37.6 dB at frame 0 down to 19.8 dB. It animates from the original but the frames drift (INFERRED: SadTalker renders the head from a still image of the original). It is a real-identity pair, not a frame-aligned one.
  - Fake clips are short (median about 6 s, 134-159 frames in the test examples) compared with the originals.
- **What is needed:** for video-side pairing, nothing more; the FF++ originals we now hold are the real side. The LRS3 driving audio is needed only for audio or lip-sync work.
  - **Access (UNVERIFIED): LRS3's official download pages are unavailable.** The Oxford VGG page returns 404. The KAIST page says downloads are "temporarily unavailable until further notice". An unofficial Hugging Face mirror says the distribution is discontinued.
  - Nothing was downloaded for these methods.
  - Not added to `df40_real_pairs.csv` beyond Prompt 20's rows; the task limits the flag work to face-swap methods.

## 7. Face-side Claim B data now held (after the follow-up)
- **Real (face domain):** all 1,000 FF++ c23 originals, verified, as an r1 pixel master, manifest and frozen-CLIP embeddings, with the official split. Previously 124.
- **Fake (face domain, full frame):** the DF40 full-frame methods, 7,567 videos:
  - 6,143 face-swap videos, every one mapped to its original (fsgan by the second id). **6,113 verified by rule psnr20_margin5** and now `needs_real_pair=False`.
  - 1,424 sadtalker/wav2lip videos, mapped by first id. wav2lip is frame-aligned; sadtalker is identity-aligned only. Not verified by rule (outside its scope), so still `needs_real_pair=True`.
  - The 7,055 face-sized reenactment clips stay framing-confounded and `eval_only`. Their original is the first id by naming (INFERRED).
- **Split:** `splits/face_side_by_original_id.csv`. Every FF++-domain fake inherits its original's official FF++ role, and no id crosses roles (section 9).
- **Remaining gap:**
  1. **30 unverified face-swap fakes.** 28 e4s fakes have matched PSNR below 20 dB with a clear margin. 2 facedancer fakes are 512x512 face-sized clips inside the full-frame zip (section 9).
  2. **sadtalker and wav2lip.** No verification rule covers them yet. wav2lip would pass the face-swap rule on the 20-video sample (PSNR median 28 dB); sadtalker would not (18.9 dB, drifting).
  3. **Other data.** No Celeb-DF-domain data and no LRS3 audio.
  4. **SHA list.** The 95-video SHA identity list is not on record.
  5. **pair_id.** `pair_id` is still null for DF40 fakes. The mapping lives in `df40_real_pairs.csv`, and the paired loader would need `pair_id` (or a join on that CSV) to use it. Not changed, because it was not asked for.

## 8. Files
- **In git:**
  - this report
  - `reports/data/ffpp_originals_inventory.csv`
  - `reports/data/clip_vitb16_frozen_r1_ffpp_shards.json.gz`
  - `reports/data/df40_real_pairs.csv`
  - `reports/data/df40_pair_check.csv`
  - `reports/data/df40_pair_check_summary.csv`
  - from the follow-up: `splits/face_side_by_original_id.csv`, `tests/test_face_side_split.py`, `scripts/ffpp_originals.py`, `pyproject.toml` (scikit-learn)
- **Not in git:**
  - raw videos (1.94 GB)
  - the authors' download script and its output
  - `manifests/ffpp_originals_sha256.csv`
  - `manifests/ffpp_r1.parquet`
  - `manifests/df40_r1.parquet` (gitignored `*.parquet`)
  - pixels (`pixels/ffpp/`)
  - embeddings
  - logs `logs/m17_ffpp_{download,build,embed,pair,verify}.log`
- **Backups (data root, nothing deleted):**
  - `manifests/df40_r1.before_m17_apply.parquet` (manifest before the flag update)
  - `scratch/df40_real_pairs.P20.backup.csv` (Prompt 20's CSV)
  - `scratch/df40_real_pairs.e28f8f7.backup.csv` (CSV before the follow-up)
- **Test leftover:** 3 test PNGs in `scratch/m17_test/`.

## 9. Follow-up (2026-10-22): verification rule, manifest update, split policy
**Rule `psnr20_margin5` (ruled by the user).** A face-swap fake is verified when, at the fake's own r1 frame indices:
- PSNR(matched original) ≥ 20 dB, and
- that PSNR exceeds the best PSNR among the other candidate originals by ≥ 5 dB.

How it was applied:
- **Mapping:** fsgan = second id; the other seven methods = first id.
- **PSNR:** pooled over the compared frames, i.e. PSNR of the mean MSE of the 224x224 r1 pixels.
- **Candidates:** the **two originals named in the fake's id**. Interpretation: these are the only candidates a name can point to. The other 998 originals were not scanned.
- **Frame count:** where the fake is 1-2 frames longer than its original, the out-of-range r1 frame cannot be compared, so 7 frames were used (column `n_frames_compared`). This affects e4s 402, facedancer 146, simswap 9 and blendface 3 fakes. Among the 6,113 verified fakes, 544 were verified on 7 frames, not 8 (blendface 3, e4s 388, facedancer 144, simswap 9); 5,569 on all 8. This is a reading of "over 8 frames", flagged here for the user.
- **Run:** all 6,143 fakes, 12,286 comparisons. Each original was decoded once (1,000 decodes) in 120 s with 2 workers under nice, much faster than the 1 h estimate.

| method | fakes | verified | unverified | PSNR matched min / median | best other max | margin min |
|---|---|---|---|---|---|---|
| blendface | 712 | 712 | 0 | 23.1 / 27.6 | 14.1 | 11.3 |
| e4s | 718 | **690** | 28 | 14.8 / 28.1 | 14.8 | 5.8 |
| facedancer | 716 | **714** | 2 | 6.6 / 35.2 | 14.5 | -2.0 |
| faceswap | 720 | 720 | 0 | 23.3 / 35.8 | 14.4 | 14.9 |
| fsgan | 686 | 686 | 0 | 21.2 / 34.3 | 14.6 | 14.4 |
| inswap | 883 | 883 | 0 | 20.4 / 33.9 | 14.3 | 12.8 |
| mobileswap | 719 | 719 | 0 | 27.5 / 37.6 | 14.4 | 20.3 |
| simswap | 989 | 989 | 0 | 23.7 / 27.9 | 13.9 | 11.5 |
| **total** | **6,143** | **6,113** | **30** | | | |

**Why the 30 are unverified (MEASURED):**
- **e4s, 28 fakes:** they fail only the 20 dB floor, with matched PSNR 14.8-20.0 dB. All have margin ≥ 5.8 dB over the other id (other-id PSNR 6.3-11.1 dB), the same resolution as the matched original, and frame counts equal to the original's or 1-2 more. The mapping is very likely right (INFERRED); e4s changes more of the frame in these clips.
- **facedancer, 2 fakes (`604_703`, `281_474`):** 512x512 at 24 fps with 1,981 / 743 frames, against 1280x720 30 fps originals with 825 / 309 frames. These are face-sized clips inside the full-frame zip. Only 3 of 8 indices exist in the original, and PSNR is 6.6 / 9.8 dB. They are not full-frame and should probably be marked `face_crop_native` (not changed; needs a ruling).

**Other findings from the full run (MEASURED):**
- **e4s fps shortcut.** **e4s writes every fake at 24 fps** whatever its original's rate: 702 of 718 differ from the original (25→24: 349, 30→24: 346, others 7), with frame counts kept. So fps alone identifies e4s, which is a shortcut-audit item.
- **faceswap fps.** faceswap differs from its original's fps in 12 fakes, in mirrored pairs (29↔30, 15↔18, 25↔30).
- **Resolution.** Every other fake has its original's resolution.

**`reports/data/df40_real_pairs.csv`:** one row per face-swap fake (6,143) plus Prompt 20's 188 sadtalker/wav2lip rows, 6,331 in total.
- **fsgan fix.** The 94 Prompt 20 fsgan rows were **fixed**: `ff_original` / `real_video_id` set to the second id, `name_role` updated, and a `note` saying their P20 `cos_*` values were measured against the wrong (first) id. The 94 m17 rows that duplicated them were dropped.
- **New columns:** `psnr_matched`, `psnr_best_other`, `margin`, `n_frames_compared`, `rule_version=psnr20_margin5`.
- **`verified`.** For face-swap rows, `verified` now follows this rule (6,113 Y). Prompt 20's own cosine outcome stays in its `confirmed` column.

**Manifest update.**
- `python scripts/ffpp_originals.py apply` sets `needs_real_pair=False` for exactly the 6,113 verified `df40_sample_id`s and True for every other row of `$DFD_DATA_ROOT/manifests/df40_r1.parquet`:
  - before: 14,622 True
  - after: 8,509 True and 6,113 False (simswap 989, inswap 883, faceswap 720, mobileswap 719, facedancer 714, blendface 712, e4s 690, fsgan 686)
  - All other columns and the row order are unchanged (checked against the backup). The write is atomic.
- **The manifest is gitignored** (`*.parquet`, data root). The commit therefore carries the CSV and the script that regenerates the update (`verify` then `apply`), not the parquet.
- Code that reads `needs_real_pair`: only `scripts/build_full_r1.py`, which writes it. A rerun of `build_full_r1.py merge` would reset the flag to True, so rerun `apply` after any rebuild.

**Split policy: `splits/face_side_by_original_id.csv`.** It lives in the repo's `splits/` (committed, next to the other split files), not `data/splits/`, which is gitignored (`/data/*`).
- **Rows:** 1,000 originals plus 14,622 DF40 fakes.
- **Columns:** `video_id, original_id, role`, plus `method, sample_id, basis, other_id, other_id_role, df40_split`.
- **Rule:** each fake takes the official FF++ role of its original id (train 720 / val 140 / test 140), not DF40's.
- **`basis`:**
  - face-swap = `measured_psnr_all`
  - sadtalker/wav2lip = `measured_sample_first_id`
  - the 10 reenactment methods = `inferred_first_id` (not measurable on 256x256 crops)
- **Test:** `tests/test_face_side_split.py` (4 tests, all pass) checks that:
  - no original id appears in two roles
  - the originals give 720/140/140
  - every fake has its original's role
  - the other named id never crosses roles

| method | train | val | test |
|---|---|---|---|
| blendface, e4s, facedancer, faceswap, fsgan, mobileswap | 712, 718, 716, 720, 686, 719 | 0 | 0 |
| **inswap** | 664 | **101** | **118** |
| **simswap** | 714 | **135** | **140** |
| sadtalker, wav2lip | 708, 716 | 0 | 0 |
| 10 reenactment methods (eval_only) | 7,055 | 0 | 0 |
| **all DF40 fakes** | **14,128** | **236** | **258** |

- **Moves.** All 14,622 DF40 fakes come from DF40's `train/` zips. Under this policy **494 move from DF40-train to FF++ val/test: inswap 219 (101 val + 118 test) and simswap 275 (135 val + 140 test)**. None move the other way, because we hold no DF40 val/test zips.
- **No identity leak.** No fake has its other named id (the swapped-in identity or driver) in a different role than its original (0 of 14,622). The official FF++ split keeps each id pair together, so identity does not leak across roles either.
- **Manifest split column.** The manifest's `split` column for DF40 is still null; this file is the split source. Not written into the manifest, because it was not asked for.
