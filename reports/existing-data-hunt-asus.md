# Existing data hunt (ASUS)

Date: 2026-10-14. Scope searched: everything under `C:\Users\nipun` (Desktop, Documents, Downloads, etc.; `AppData`, `anaconda3`, `.conda`, `.git`, `node_modules` and `site-packages` skipped), plus `C:\Data`, `C:\datasets`, `C:\Projects`, `C:\dev`, `C:\work`, `C:\tmp`, `C:\Users\Public` where they exist. C: is the only drive. Metadata only: file names, sizes, extensions, `ffprobe` header info on 3 samples per folder. No file was copied, opened for content, hashed or modified.

All V1 material sits in two folders under `C:\Users\nipun\Desktop\Nipun\projects\`: `Deepfake detection project` (V1 main, call it V1) and `sample dfd` (an earlier/smaller copy). No FaceForensics material exists anywhere else on the machine. The only other video folders found are unrelated (`Vedas Personal folder`: trading/history videos).

## Hits

Paths below are relative to `...\projects\`. Counts are exact directory listings.

### H1. FF++ originals: `Deepfake detection project\data\original_sequences\youtube\c23\videos`
- 150 files, 279.4 MB, all `.mp4`. **Raw video.** Compression level: folder is named `c23`; not independently verified from the streams (H.264, 0.3 to 2.4 Mbps).
- Samples: `008.mp4` 640x480 h264 25 fps 25.5 s; `529.mp4` 1920x1080 30 fps 11.2 s; `994.mp4` 640x480 25 fps 12.6 s.

### H2. FF++ manipulated, `Deepfakes`, `FaceSwap`, `NeuralTextures` (all under `...\data\manipulated_sequences\<method>\c23\videos`)
| Method | Files | Size | Samples (res, fps, duration) |
|---|---|---|---|
| Deepfakes | 142 | 275.6 MB | 008_990 640x480 25 fps 25.5 s; 554_572 1280x720 30 fps 27.6 s; 994_986 640x480 25 fps 12.6 s |
| FaceSwap | 149 (1 is named "... - Copy.mp4") | 238.6 MB | 008_990 - Copy 640x480 12.2 s; 529_633 1920x1080 30 fps 11.2 s; 994_986 640x480 12.6 s |
| NeuralTextures | 144 | 214.7 MB | 008_990 640x480 12.2 s; 556_588 640x480 14.9 s; 994_986 640x480 12.6 s |
- **Raw video**, h264, `c23` by folder name. **Face2Face is absent** (no folder). Total `data\` = 585 `.mp4`, 1008 MB, no other file types.

### H3. Celeb-DF v2: `Deepfake detection project\Celeb-DF-v2`
- `Celeb-real` 590 files, 902.7 MB; `Celeb-synthesis` 5639 files, 8115.5 MB; `YouTube-real` 300 files, 667.5 MB; plus `List_of_testing_videos.txt`. Total 6529 `.mp4`, 9.7 GB. **Raw video**, MPEG-4 part 2 codec.
- Samples: real `id0_0000` 942x500 30 fps 15.6 s; synth `id0_id1_0000` 944x500 30 fps 15.6 s; YouTube-real `00000` 892x500 30 fps 15.0 s. (Others 850-944 x 472-500.)
- Counts 590 / 5639 / 300 and the test list suggest the full dataset; not checked against an official manifest.

### H4. V1 split videos: `Deepfake detection project\final_dataset` (train/validation/test x real/fake)
- 1473 `.mp4`, 2230.6 MB. **Raw video**, a mix of FF++ names (`008.mp4`, `035_036.mp4`) and Celeb-DF names (`id9_0009.mp4`). Appears to be a copy of subsets of H1-H3 (same names and bitrates as H1 `008.mp4` and H3 `id9_0009.mp4`); duplication was not verified by hashing.

### H5. `sample dfd\training_data` (real 590 / fake 539) and `sample dfd\DEMONSTRATION VIDEOS`
- `training_data`: 1129 `.mp4`, 1662.9 MB, Celeb-DF names. `id0_0000.mp4` has the same name, resolution, duration and bitrate as H3 (a copy). `DEMONSTRATION VIDEOS`: 31 `.mp4`, 49.5 MB, FF++ names (ORIGINALS, DEEPFAKES, FACE SWAP, NEUTRAL TEXTURES), 640x480 to 1280x720; 3 are "- Copy" files.

### H6. Extracted face crops
- `Deepfake detection project\processed_master_dataset`: 29,541 `.jpg`, 211.3 MB (train/validation/test; real/fake). `sample dfd\processed_data`: 22,561 `.jpg`, 146.0 MB (fake/real). Also `temp_faces_for_app` (20), `sample dfd\temp_faces` (30), `sample dfd\frames` (30), `static` thumbnails.
- **Face crops**, not full frames. Sampled sizes: 67x88, 115x166, 179x236 (processed_master), 89x119 to 160x208 (processed_data), about 250x400 (temp_faces_for_app). Names like `id23_id21_0003_face_00.jpg` and `128_896_face_00.jpg` show source dataset and video; `face_00`..`face_19` = up to 20 crops per video. FF++ compression level is not visible from crops.

### H7. V1 code and models: `Deepfake detection project` (root)
- Flask app: `app.py` (`Flask(` at line 11; `sample dfd\app.py` line 7). Also `evaluate.py`, `prepare_dataset.py`, `convert_videos.py`, `download_ffpp.py`, `split_dataset.py`, `train.py`, `train_autoencoder.py`, `train_vae.py`, `templates\`, `static\`, `screenshots\`.
- Models (`.h5`): `classifier_model_final.h5` 1.40 GB, `classifier_model_robust.h5` 1.40 GB, `face_vae_decoder.h5` 34 MB, `face_vae_encoder.h5` 4.3 MB, `face_autoencoder.h5` 0.7 MB. `sample dfd`: two more `.h5` (96 MB, 1.40 GB).
- Nested git repository `Deepfake detection project\.git`, about 11.0 GB across 44 files (large, likely holds the `.h5` models in history). A second `deepfake detection project\` folder (34 files, 0 MB) is also inside. `Deepfake detection research paper\` holds one 1.2 MB PDF.
- `download_ffpp.py` exists but was not read, so the download source and compression levels it fetched are unknown.

## Ranking: usefulness for rebuilding DF40 face-swap data from original videos
Caveat: whether DF40's face-swap subsets derive from FF++ and/or Celeb-DF was not verified on this machine. `docs/data_prep_spec.md:130` says to trace each DF40 manipulated video to its source real video via DF40's own metadata, and `docs/corrections.md` says the DF40 processed release is face-cropped fake frames (unverified on disk). The ranking assumes full-resolution source real video is what is needed.

1. **H1 FF++ originals (150 raw videos).** Real source videos at native resolution; the most direct input if DF40 swaps were generated from FF++ originals. Partial: only 150 videos, and `c23` is from the folder name. Whether these 150 match the IDs DF40 uses is unknown.
2. **H3 Celeb-DF v2 (6529 raw videos, 9.7 GB).** The largest raw-video holding, includes real-source sets (590 + 300). Useful only if DF40 lists Celeb-DF as a source (UNVERIFIED). The 590 `Celeb-real` + 300 `YouTube-real` are the only parts a rebuild would need; `Celeb-synthesis` is a different generator's output.
3. **H2 FF++ manipulated (Deepfakes 142, FaceSwap 149, NeuralTextures 144).** Not source videos, but real FF++ fakes: useful as a comparison/sanity set against DF40's FF++-derived generators, not as input to the rebuild. No Face2Face.
4. **H4 / H5 duplicate splits and demos.** Appear to be copies of H1 to H3; add no new information (hashing not done to confirm).
5. **H6 face crops (about 52k jpg, small and low resolution).** Unusable as rebuild input (face-only, 67 to 400 px); only a V1 reference.
6. **H7 V1 code and models.** No data. Possibly reusable for `convert_videos` / `prepare_dataset` ideas; not needed for the rebuild.

## Could not determine
- Whether the folder name `c23` matches the real encoding (no compression-level metadata in the streams), and whether the 150 FF++ originals are the video IDs DF40 uses.
