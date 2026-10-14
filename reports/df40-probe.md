# DF40 probe

Date: 2026-10-14. Code cloned (code only, 117 MB, depth 1) to `C:\dfd-data\scratch\DF40`. Metadata-only checks of every Google Drive link; no Baidu link used. **No image zip was downloaded** (see section 2). Downloaded: three small JSON path files (14 MB total) from the "JSON path files" folder, which streamed directly. These were an addition to the brief, made so section 3 could be answered from the paths (task step 2 asked for an image folder only). Helper scripts were kept in the session scratchpad, not in the repo.

## 1. Links in the README and what they do

| Item | Link status | Visible contents |
|---|---|---|
| "Download DF40" (README line 1) | Google Form (`docs.google.com/forms/...`) | **Skipped, as instructed** |
| Test data (folder `1980LCMA...`, titled "DF40") | opens, no permission prompt | 40 zips, one per method. File-level sizes visible only on the download interstitial: 1.9 GB (blendface), 1.8 GB (faceswap), 1.9 GB (simswap), 1.0 GB (e4s) ... 18 GB (pixart), 15 GB (sd2.1); sum of listed sizes 97.0 GB |
| Train data (folder `1U8meBbq...`, "DF40_train") | opens | 31 zips (known methods, FF domain), 13 GB pixart, 5.8 GB sd2.1, others 1.0 to 3.2 GB; sum 69.4 GB |
| Real data FF++ (file `1dHJdS0N...`) | opens | `FaceForensics++_real_data_for_DF40.zip`, 2.8 GB |
| Real data Celeb-DF (file `1FGZ3aYs...`) | opens | `Celeb-DF-v2_real_data_for_DF40.zip`, 2.0 GB |
| Original fake videos FS/FR (folder `1GB3FN4p...`, "df40_videos") | opens | `test/` 22 zips (27.3 GB) and `train/` 20 zips (41.5 GB). Face-swap subsets: test 17.9 GB (blendface 3.8, simswap 3.8, uniface 3.9, facedancer 1.4, fsgan 1.3, mobileswap 1.5, faceswap 1.1, inswap 0.9, deepfacelab 0.2); train 31.6 GB (simswap 10, blendface 7.7, fsgan 3.3, mobileswap 3.5, inswap 3.0, e4s 1.8, facedancer 1.2, faceswap 1.1) |
| JSON path files (2 folders: `19VhAL4a...` "dataset_json", `1rh-82Rn...` "dataset_json_update") | open, 82 files each, 81 of 82 stream directly (4-6 MB each; `DF40_all.json` hits the interstitial) | `<method>_ff.json`, `<method>_cdf.json`, plus a few unsuffixed |
| df40_weights (folder `1HDgIOut...`) | opens | 61 `.pth` files in train_on_df40 / efs / fr / fs (+ per-method matrices), e.g. clip 327 MB, clip_large 1.1 GB; about 10.6 GB listed |

- **Blocker for every large file:** Drive returns a "Virus scan warning" interstitial (title `Google Drive - Virus scan warning`) for each zip and checkpoint. I stopped there for those links and did not use the confirm-token workaround. No quota page appeared. Two checkpoint probes failed with a connection error (`train_on_df40/xception.pth` and one more); I didn't retry.
- MISMATCH vs README: train data is said to be "~50G"; the listed zips sum to 69.4 GB. Test "~93G" vs 97.0 GB listed (close; size strings are rounded to 0.1 GB).
- Folder listing used gdown's skip-download mode; I did not check that it returns every file.

## 2. Image analysis (a, b, e): NOT DONE
All test-data zips for face-swap methods (1.0 to 3.6 GB) sit behind the virus-scan interstitial, so no image folder was downloaded and no dimensions, aspect ratios, face-to-image ratios or JPEG quality could be measured.
What I can say without images:
- Format: **PNG** in every path (1,999 of 1,999 videos in `faceswap_ff.json`), so there is no JPEG quality to estimate.
- Crops vs full frames, from DF40's own code (`preprocessing/preprocess.py`) and README: the processed release is "frame extraction and face cropping". The code uses a dlib face detector, aligns and crops the largest face (`img_align_crop`, scale 1.3, `res=256`) and writes the crops to `frames/<video>/NNN.png`. The code also writes full frames to `frames_wocropface/`, but the JSON paths point only at `frames/`. Expected crop size is 256x256; **unverified, nothing measured.**
- f) Real images: the face-swap test zips are described as "fake images only"; the real frames come from the separate FF++ real zip. The JSON lists real frames under `FaceForensics++/original_sequences/youtube/c23/frames/<id>/`. This confirms the c23 level.

## 3. Naming, sampling, splits (from `faceswap_ff.json`, `faceswap_cdf.json`, `blendface_ff.json`)
- JSON structure: `{method_domain: {method_Real|Fake: {train|test|val: {video_key: {label, frames:[paths]}}}}}`.
- **Filename pattern:** `.../frames/<video_id>/<frame_index>.png`. Frame index is a zero-padded or plain integer (`071/277.png`, `id9_id0_0006/077.png`). The video ID and frame index are parseable. **No timestamp or fps is stored**, so timestamps need the original video's fps.
- FF keys: real `NNN_faceswap` (e.g. `071_faceswap`, FF++ video 071); fake `<target>_<source>_faceswap` (e.g. `137_165_faceswap`). Celeb-DF keys: real `00170` (YouTube-real) or `id8_0000` (Celeb-real); fake `id9_id0_0006`.
- **Frames per video: 32** (median 32; min 28 real / 12 fake in train; Celeb-DF fake min 1). `preprocess.py` uses `np.linspace(0, frame_count-1, 32, dtype=int)` (config `num_frames: 32`, `fixed_num_frames`).
- **Spacing is uniform:** sorted indices have a median gap of 13 and median max gap of 14; 1,896 of 1,999 FF videos have gaps within 1 of each other. Example video 071: 0, 14, 29, 43 ... 437, 452. The lists in the JSON are in random order, not ordered; the frame index gives the order.
- Counts, `faceswap_ff`: Real train 719 / test 140 / val 140 videos; Fake train 720 / test 140 / val 140.
- **Finding:** `test` and `val` are identical in every JSON I read (same keys, same frames: true for both real and fake). Real train and test do not overlap (0). 859 distinct real IDs and 860 distinct fake pairs, not 999 / 1,000.
- `faceswap_cdf` has only test (637 fake, 178 real) and val (same sets).

## 4. Comparison with the local V1 data (names only, from `existing-data-hunt-asus.md`)
- **FF++ originals:** 124 of the 150 local originals match DF40's face-swap FF real IDs. That covers **14.4% (124 / 859)** of DF40's FF real videos (96 in train, 28 in test, 28 in val). The other 26 local originals (e.g. 046, 134, 159, 175, 192, 254) are not in DF40's list.
- **Fakes whose target video is local:** 124 of 860 pairs. All 124 also have their source video local (both IDs of the pair are among the 150 originals).
- Name overlap with local V1 fakes: 122 of DF40's 860 face-swap fake pair names equal local FF++ FaceSwap file names (148 distinct local), 116 equal local Deepfakes names, 118 NeuralTextures. This is name overlap only; whether DF40's `faceswap` fakes are the same videos as FF++'s FaceSwap was not determined (they come from `DF40_train/faceswap` / `DF40/faceswap/ff`).
- **Celeb-DF:** DF40's cdf naming matches the local filenames: real keys are `00170`-style (all 70 found in local YouTube-real) and `id8_0000`-style (108 in local Celeb-real), so **all 178 of DF40's cdf real IDs (70 + 108) exist locally**. Fake keys `id9_id0_0006` match the Celeb-synthesis naming: 597 of 637 are found in local `Celeb-synthesis` by name; the other 40 are not. Whether DF40's cdf fakes are re-generations rather than the originals was not determined.

## 5. Original face-swap fake videos (step 4)
The "df40_videos" folder opens. Structure (names visible, 42 zips): `test/` with blendface, danet, deepfacelab, facedancer, faceswap, facevid2vid, fomm, fsgan, heygen, hyperreenact, inswap, lia, mcnet, mobileswap, MRAA, one_shot, pirender, sadtalker, simswap, tpsm, uniface, wav2lip; `train/` with blendface, dagan, e4s, facedancer, faceswap, facevid2vid, fomm, fsgan, hyperreenact, inswap, lia, mcnet, mobileswap, mraa, oneshot, pirender, sadtalker, simswap, tpsm, wav2lip. Sizes are in section 1 (face-swap subset: 17.9 GB test + 31.6 GB train; all downloads blocked by the interstitial). Contents of the zips were not listed, so the source real videos each fake needs are inferred only from the JSON keys: a fake `A_B` implies FF++ originals A and B (and for Celeb-DF `idX_idY_NNNN`, the originals `idX_NNNN` / `idY_*`). `faceswap` fakes alone need 860 distinct target and 860 distinct source IDs.
- Missing method here: `e4s` has no test entry in the original-video folder.

## 6. Conclusions
- **From the processed release: no.** The images are aligned 256-class face crops (per DF40's code and README), not full frames; there are 32 frames per video (the 8 you need could be picked from them by index, giving uniform, ordered samples), but a full-frame 224x224 view cannot be recovered from a face crop, and no timestamps are stored.
- **By rebuilding from original videos on this machine: no, not from what is here alone.** Only 124 of 859 DF40 FF real videos (14.4%) have their c23 original locally, the 150 local FF++ originals cover just those, and the original fake videos (17.9 + 31.6 GB for face-swap) are not local. The Celeb-DF side is more complete: all 178 real IDs are local and 597 of 637 fake names match, but Celeb-DF is test-only in DF40. A rebuild would need those Drive downloads, which the interstitial blocks without a workaround, plus the rest of FF++ c23.

## Could not determine
- Image dimensions, face-to-image ratio and crop size (no image downloaded); whether the DF40 `frames/` zips also contain full frames; whether DF40's fakes are the same files as FF++'s FaceSwap; contents (clip counts, resolution, codec) of the original-fake-video zips.
