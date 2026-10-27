# m46: cleanup plan for the Mac (read-only inventory; nothing was deleted)

Sizes are `du` values in GiB (1 GiB = 1,048,576 KiB). Rules applied: KEEP the repo and venv, `frozen/layer1_v1` and every trained run, manifests, reports and result files, the CoCoVideo licence, and anything not downloaded for this project; DELETE only raw videos, archives, extracted data, pixel masters and download leftovers of this project. Where unsure the item is KEEP and marked UNSURE.

**Proposed DELETE: 543.8 GB. KEEP (inventoried items, including 1.1 GB of unrelated Downloads): 39.2 GB.** The data root is 527 GB in total.

| # | item (under ~ unless noted) | size GB | dataset | category | action | note |
|---|---|---|---|---|---|---|
| 1 | `dfd-data/raw/genvidbench/GenVidBench/Pair2` | 186.30 | GenVidBench | ARCHIVE_ZIP | **DELETE** | .rar / .7z.00x archives (HD-VG-130M etc.) |
| 2 | `dfd-data/raw/genvidbench/GenVidBench/Pair1` | 68.94 | GenVidBench | ARCHIVE_ZIP | **DELETE** | .rar archives (pika, ms, t2vz, vc2, vript, ...) |
| 3 | `dfd-data/raw/genvidbench/GenVidBench/6.7m` | 4.66 | GenVidBench | ARCHIVE_ZIP | **DELETE** | zip / tar.gz archives (Sora, OpenSora, keling, ...) |
| 4 | `dfd-data/raw/df40_hf/train` | 41.85 | DF40 | ARCHIVE_ZIP | **DELETE** | per-method .zip files (simswap, blendface, mobileswap, ...) |
| 5 | `dfd-data/raw/cocovideo/CoCoVideo-26K_extracted` | 52.51 | CoCoVideo-26K | RAW_VIDEO | **DELETE** | 25,613 original and generated videos (sample of 100 copied to the demo folder) |
| 6 | `Downloads/CoCoVideo-26K` | 52.51 | CoCoVideo-26K | RAW_VIDEO | **DELETE** | second extracted copy of the same videos (different inodes, same file names as raw/cocovideo) |
| 7 | `dfd-data/raw/df26/{fake,real,frames}` | 3.33 | DF26 | RAW_VIDEO | **DELETE** | fake 2.79 GB, real 0.54 GB, frames 0.16 GB |
| 8 | `dfd-data/raw/ffpp/original_sequences` | 1.81 | FF++ | RAW_VIDEO | **DELETE** | 1,000 original c23 videos |
| 9 | `dfd-data/pixels` | 108.86 | all | PIXEL_MASTER | **DELETE** | r1 pixel masters (GenVidBench 91.2, cocovideo 14.1, DF40 6.9, df26 1.4, ffpp 0.5 GB) |
| 10 | `dfd-data/pixels_n2` | 15.52 | all | PIXEL_MASTER | **DELETE** | r2 pixel masters (basis of all stored-master evaluation numbers) |
| 11 | `dfd-data/eval_degraded` | 7.52 | GenVidBench | PIXEL_MASTER | **DELETE** | fixed degraded evaluation copies, r1 and r2 |
| 12 | `dfd-data/lan_package/pixels_n2` | 25.85 | all | PIXEL_MASTER | **KEEP** | UNSURE: copy of r2 masters built for the ASUS transfer; delete once the ASUS is confirmed to hold them |
| 13 | `dfd-data/lan_package/pixels_n2eval` | 5.59 | all | PIXEL_MASTER | **KEEP** | UNSURE: same reason |
| 14 | `dfd-data/lan_package/{manifests,splits,reports,package_sha256.txt,README.txt}` | 0.03 | all | KEEP_MANIFEST_OR_REPORT | **KEEP** | manifests, splits, hashes of the transfer package |
| 15 | `dfd-data/embeddings` | 2.37 | all | EMBEDDING_CACHE | **KEEP** | UNSURE: frozen-CLIP caches; they can only be rebuilt from the raw videos/masters that this plan deletes (used by m27, m28, the probes) |
| 16 | `dfd-data/scratch/p38_infer_test` | 0.92 | GenVidBench/CoCoVideo/DF26/FF++ | RAW_VIDEO | **KEEP** | UNSURE: the 800 videos of the export test (m38/m39 `dfd.infer` check); needed to repeat it |
| 17 | `dfd-data/scratch/hf_cache` | 0.56 | other | OTHER | **KEEP** | timm CLIP weights cache (model, not a dataset) |
| 18 | `dfd-data/scratch/extract` | 0.11 | DF40/GenVidBench | OTHER | **KEEP** | UNSURE: small extraction scratch (build_df40, build_gvb, df40_faceswap30) |
| 19 | `dfd-data/scratch/(csv, png, fixtures, bench)` | 0.01 | all | KEEP_MANIFEST_OR_REPORT | **KEEP** | backups and small working files |
| 20 | `dfd-data/runs` | 0.32 | - | KEEP_CHECKPOINT | **KEEP** | all trained runs: checkpoints, logits (preds), eval JSONs |
| 21 | `dfd-data/frozen` | 0.01 | - | KEEP_CHECKPOINT | **KEEP** | layer1_v1 and layer1_v1_candidate (checkpoint + sidecar) |
| 22 | `dfd-data/manifests` | 0.23 | all | KEEP_MANIFEST_OR_REPORT | **KEEP** | 54 manifests / inventories / hashes |
| 23 | `dfd-data/meta` | 0.01 | GenVidBench | KEEP_MANIFEST_OR_REPORT | **KEEP** | metadata files |
| 24 | `dfd-data/logs` | 0.01 | - | KEEP_MANIFEST_OR_REPORT | **KEEP** | build, training and evaluation logs |
| 25 | `dfd-data/raw/ffpp/splits` | 0.00 | FF++ | KEEP_MANIFEST_OR_REPORT | **KEEP** | official split files |
| 26 | `dfd-data/raw/df26/{metadata,README.md,LICENSE.md,prompts.csv,dataset-creation-and-evaluation,.cache,...}` | 0.02 | DF26 | KEEP_MANIFEST_OR_REPORT | **KEEP** | metadata, licence, prompts, small HF leftovers (.cache 16 MB: UNSURE) |
| 27 | `dfd-data/raw/cocovideo/{quota_page, rejected_reply.html, CoCoVideo-26K.zip (0 B)}` | 0.00 | CoCoVideo-26K | OTHER | **KEEP** | small access records |
| 28 | `dfd-data/{slice,pixels_n2eval,checkpoints,cache} (empty)` | 0.00 | - | OTHER | **KEEP** | empty folders |
| 29 | `Downloads/CoCoVideo-26K.zip` | 0.00 | CoCoVideo-26K | OTHER | **KEEP** | 1.7 KB stub, not an archive of the data |
| 30 | `Downloads/CoCoVideo_User_License.pdf` | 0.00 | CoCoVideo-26K | OTHER | **KEEP** | the CoCoVideo licence / agreement document |
| 31 | `Downloads/deepfake-layer2-submission(+.zip)` | 0.00 | Layer 2 | OTHER | **KEEP** | Layer 2 project submission, not a dataset |
| 32 | `~/.cache/huggingface/xet` | 0.11 | DF26/GenVidBench | OTHER | **KEEP** | UNSURE: Hugging Face xet chunk cache and logs from the DF26/GenVidBench downloads; cannot tell which entries are still needed |
| 33 | `~/.cache/huggingface/hub (blobs 141.8 MB = faster-whisper-base model, dataset refs empty)` | 0.14 | not a dataset | OTHER | **KEEP** | whisper model for Layer 2; DF26/GenVidBench entries hold only empty refs |
| 34 | `~/.venvs/dfd-v2` | 1.31 | - | KEEP_REPO | **KEEP** | project venv |
| 35 | `projects/dfd-v2 (repo)` | 0.09 | - | KEEP_REPO | **KEEP** | repository |
| 36 | `Desktop/.../layer2-demo/sample_videos/cocovideo_100` | 0.40 | CoCoVideo-26K | OTHER | **KEEP** | the new 100-video sample (+ _unused_from_aborted_runs, 150 stray copies, see below) |
| 37 | `Downloads: everything else (dmg installers, PDFs, docx, Layer 2 documents, personal files)` | 1.11 | not this project | OTHER | **KEEP** | not downloaded for this project |

## What the DELETE rows cost
- **No re-run is possible after the DELETE rows are gone**: with the raw archives, the r1/r2 pixel masters and the degraded copies deleted, no model can be re-evaluated or re-embedded on these datasets without a new download (GenVidBench from Hugging Face; DF40 from Hugging Face; CoCoVideo needs the Xiamen Drive link under the signed EULA, and access can be revoked; DF26 and FF++ per their terms) and a rebuild of the r2 masters (hours; the encoder build also changes scores, m44). What survives: every checkpoint, the per-video logits in `runs/*/preds`, all manifests, the reports and result JSONs, and (kept here) the embedding caches.
- Both CoCoVideo copies are marked DELETE; the Downloads copy is a duplicate of the data-root copy, so deleting only that one frees 52.5 GB with no loss of data.
- The 100-video demo sample (hash-verified copies) is the only CoCoVideo video material that remains.

## Sample copy (part A)
Folder used: `layer2-demo/sample_videos/` existed; the literal name "layer2-demo,sample_videos" did not. The demo `app.py` lists every video file at the top level of `sample_videos` and binds clips only in `real/`, `fake/`, `fake_fullscene/`, so the 100 videos went into a new sub-folder `sample_videos/cocovideo_100/` (with `labels.csv`) to leave the demo's sample list untouched. 50 real and 50 fake, seed 0, fakes spread over the 13 generators (3 or 4 each), originals copied (not the r2 masters), SHA-256 of every copy equals its source (0 mismatches). A real and a fake with the same file name exist for every CoCoVideo pair, so the reals were drawn among names not used by the chosen fakes. The `generator` column of the reals is the folder group of the real video, not a generator. Nothing of the sample is in git. A first attempt aborted on a duplicate file name and a second used a too-strict filter; their copies (150 files) were **moved, not deleted**, into `cocovideo_100/_unused_from_aborted_runs/` (229 MB; the 100 sample videos themselves are about 181 MB).
