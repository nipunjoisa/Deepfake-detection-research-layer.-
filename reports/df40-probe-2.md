# DF40 probe 2: traceability to original videos

Date: 2026-10-16. Machine: ASUS. **Part A is blocked: Google Drive returns "Quota exceeded" for nearly every DF40 zip. No zip was downloaded.** Per the task, I stopped the download steps at that point. Everything below is tagged MEASURED (observed in this task), MEASURED (earlier) (from `reports/df40-probe.md`) or INFERRED.

## 1. Candidate pair (step 1)
Sizes come from Drive's "can't scan for viruses" page, rounded to 0.1 GB (MEASURED (earlier), re-read this task).

- Face-swap **processed** training zips (folder `DF40_train`): uniface 1.0 GB (smallest), fsgan 1.8, mobileswap 1.8, blendface 1.9, e4s 1.9, facedancer 1.9, faceswap 2.0, inswap 2.3, simswap 2.7.
- Face-swap **original-video** training zips (folder `df40_videos/train`): faceswap 1.1, facedancer 1.2, e4s 1.8, inswap 3.0, fsgan 3.3, mobileswap 3.5, blendface 7.7, simswap 10. **There is no `uniface` zip in `train/`**; uniface originals exist only in `test/` (3.9 GB).
- So the smallest processed zip (uniface) has no training-side original, and the cheapest matched training pair would have been `faceswap` (2.0 + 1.1 = 3.1 GB) or `facedancer` (1.9 + 1.2 = 3.1 GB), well under the 8 GB cap.
- Which method each zip belongs to is by file name; the zips' contents were never listed.

## 2. Why nothing was downloaded
- The "download anyway" confirmation was followed for the candidate files (authorised). Drive then returned **"Google Drive - Quota exceeded: Sorry, you can't view or download this file at this time. Too many users have viewed or downloaded this file recently… it may take up to 24 hours…"** (MEASURED: page body read for `DF40_train/uniface.zip`, `DF40_train/faceswap.zip` and `df40_videos/train/faceswap.zip`).
- I then checked every zip in the three folders, header-only (the connection is closed without reading the body) (MEASURED):
  - `DF40_train`: 31 of 31 quota-exceeded.
  - `DF40` test: 38 of 40 quota-exceeded; accessible: `stargan.zip` (34,149,434 bytes) and `starganv2.zip` (38,379,111 bytes). Neither is a face-swap method (face editing, INFERRED from DF40's method list), and the README says that for entire-face-synthesis and face-editing methods "the original data is the processed data", so they have no separate originals and cannot answer the traceability question.
  - `df40_videos` (original fake videos): 38 of 42 quota-exceeded; accessible: `train/oneshot.zip` (643,867,625 bytes, face reenactment, whose processed zip `one_shot_free` is quota-exceeded). Other: `test/faceswap.zip` connection error, `test/sadtalker.zip` HTTP 500 page, `train/simswap.zip` no confirm form.
- No face-swap processed zip and no face-swap original-video zip is downloadable now. I did not use Baidu, did not try other accounts or mirrors, and did not use Drive's "make a copy" workaround. Items that need a decision from you: wait up to 24 h and retry, or ask the DF40 authors (project page / form) for another route.

## 3. Steps 3-7: not done, with what is known instead

| Task step | Status |
|---|---|
| 3 download | NOT DONE (quota) |
| 4 processed-zip counts, sizes, naming, metadata files; confirm 32 frames / linspace / face-cropped PNG / no timestamps | NOT DONE on a zip. Partial evidence below |
| 5 ffprobe over the original-video zip | NOT DONE |
| 6 locate each PNG inside the original frame (crop re-derivation) | NOT DONE |
| 7 missing-metadata table | Answered below from the JSON files and code, tagged |

### What I could still measure (no zip needed)
1. **Frame selection is deterministic and re-derivable** (MEASURED). `DeepfakeBench_DF40/preprocessing/preprocess.py` (cloned repo) picks `np.linspace(0, frame_count-1, num_frames, endpoint=True, dtype=int)` with `num_frames: 32` (`config.yaml`). Using the 124 DF40 real video IDs for which the V1 FF++ c23 original exists locally (`Deepfake detection project/data/original_sequences/youtube/c23/videos`), I read each original's OpenCV frame count N and compared it with the frame indices listed in `faceswap_ff.json`:
   - 122 of 122 videos that list 32 frames: the listed indices equal `np.linspace(0, N-1, 32, dtype=int)` exactly, with N the local file's frame count.
   - 123 of 124: N equals (largest listed index + 1).
   - 2 of 124 list 31 frames (IDs 434 and 257); in both, the listed indices are a subset of the linspace set (124 of 124 are subsets). A dropped frame, probably one where face detection failed, is INFERRED.
   - Local original frame counts: min 292, median 473, max 1,496.
   - Meaning: for these 124 videos the V1 c23 files give the same frame counts DF40 used, so DF40's frame selection can be reproduced from our originals. This says nothing yet about the crops.
2. **Crop procedure from the code** (MEASURED from source, not from images): dlib 81-landmark alignment, `img_align_crop(..., scale=1.3)`, `res=256`, written as PNG to `frames/<video>/NNN.png`; full frames go to a separate `frames_wocropface/` folder that the released JSON paths never reference. Whether the released crops are exactly this output (same dlib models, detector version, interpolation) is **UNKNOWN**: needs a zip.
3. **JSON path files** (MEASURED (earlier), `reports/df40-probe.md`): 32 frames per video (median), PNG, filenames `frames/<video>/<frame_index>.png`, no fps, no timestamps, no image size, no bounding box.

### Confirm or contradict (item 4)
| Claim | Verdict |
|---|---|
| 32 frames per video | CONFIRMED from JSON (median 32; min 28 real, 12 fake in train) and code. Not checked on a zip |
| `np.linspace` spacing | CONFIRMED by the 122 of 122 check above and by the code |
| face-cropped PNG | PNG confirmed by paths; face-cropped by README and code only. Image sizes NOT measured |
| no timestamps | CONFIRMED in JSON (frame index only) |

### Rebuild verdict
**Frame selection: re-derivable (yes), for videos whose originals we hold.** **Crop pixels: unknown.** I cannot say whether DF40's crops are deterministically re-derivable from the originals, because no crop image was obtained. Not needed for our locked recipe: it uses full frames, so what matters is whether the original video can be found and the same frame indices extracted, which the first check supports for 124 of DF40's 859 face-swap FF real videos. The fake side needs DF40's original fake videos (quota-blocked), not FF++'s.

### Missing from the processed release vs our manifest (step 7)
| Manifest field | In processed-release metadata (JSON) | Recoverable from original videos? |
|---|---|---|
| original resolution | No | Yes if the original exists (ffprobe). MEASURED for 124 real videos: V1 c23 files mix 640x480, 1280x720, 1920x1080 (`reports/existing-data-hunt-asus.md`). Fake originals: UNKNOWN (zips unread) |
| fps | No | Yes if the original exists (same) |
| bitrate | No | Yes if the original exists |
| codec | No | Yes if the original exists (H.264 for the 124 local real files) |
| duration | No | Yes: frame count / fps; the 122-video check shows frame count is recoverable |
| per-frame timestamps | No (only frame index) | Yes: index / fps from the original, INFERRED to equal DF40's intent |
| face bbox | No | Re-computable by running a detector on the original frames; DF40's own landmark/bbox outputs are not in the JSON. Exact reproduction UNKNOWN |

## 4. Could not determine
Everything that needs a zip: crop size and aspect distribution, face-to-image ratio, the original fake videos' resolution/fps/bitrate/codec, the crop-to-original match scores, and whether the original-video zips use the same naming as the processed zips.
