# m46 — Cleanup plan for the ASUS (inventory only; NOTHING was deleted)

Machine ASUS, 2026-10-27. Read-only inventory by file-size sums (GB here means GiB (2^30 bytes), rounded to 3 decimals). Proposed actions are for your approval; no file was moved, renamed or deleted, no tag touched. Drive C: used 338.2 GB, free 137.5 GB (single drive).

## Totals

* **Proposed DELETE: 33.19 GB** (of which pixel masters 31.32 GB; scratch and caches 1.86 GB).
* **KEEP, inside `C:\dfd-data`: 7.96 GB** (data root total measured 41.15 GB; rows below sum to 41.15 GB, the difference is rounding of small items).
* KEEP, project-related items outside the data root listed below: 46.64 GB, of which **19.99 GB are UNSURE Celeb-DF copies in Downloads** that you may want to delete after confirming they duplicate the Desktop V1 copy (not counted in the DELETE total).
* Personal files, installers and unrelated projects (for example `Desktop\Vedas Personal folder`, 7.56 GB measured; the rest of Downloads and the other project folders were not summed) are KEEP and not itemised.

## Table

| Item | GB | Dataset / owner | Category | Action | Note |
|---|---:|---|---|---|---|
| `C:\dfd-data\r2_subset\pixels_n2` | 25.755 | GenVidBench, FF++ (r2 train masters, LAN package) | PIXEL_MASTER | **DELETE** | 49,785 files. This is the ASUS training subset: deleting it ends ASUS training/eval on r2 until re-sent from the Mac (package_sha256.txt kept to verify a re-copy). Masters are re-creatable from the Mac store. |
| `C:\dfd-data\r2_subset\pixels_n2eval` | 5.568 | GenVidBench and others (r2 evaluation masters, LAN package) | PIXEL_MASTER | **DELETE** | 10,779 files; same remark. m24/m28/m31 numbers are stored in reports/data, so no result depends on these files. |
| `C:\dfd-data\r2_subset\scratch\hf_cache` | 0.557 | OpenAI CLIP weights (HF cache) | OTHER | **KEEP** | Probably the cache used when r2_subset is the data root (m25/m29 harness); unsure, so kept. |
| `C:\dfd-data\r2_subset\scratch\n2_present_tmp.parquet` | 0.004 | r2 package | SCRATCH | **DELETE** | temporary table. |
| `C:\dfd-data\r2_subset\runs` | 0.226 | m25/m29 PEFT ablation runs (checkpoints, predictions, sidecars) | KEEP_CHECKPOINT | **KEEP** | trained checkpoints and per-run predictions. |
| `C:\dfd-data\r2_subset\{manifests,splits,reports,frozen,package_sha256.txt,README.txt}` | 0.035 | r2 package | KEEP_MANIFEST_OR_REPORT | **KEEP** | n2.parquet, n2_lan.parquet, split CSVs, demo sidecar, package hash list. |
| `C:\dfd-data\pixels\LocalV1` | 0.911 | FF++/Celeb-DF local slice (r1 masters) | PIXEL_MASTER | **KEEP** | 2,080 files. Used by the repo's own tests (test_fit, test_clip_dataset, test_train, test_harness_p20) and by freeze_layer1.py repro-check (100-step smoke on manifests/local_v1_slice.parquet). Deleting it breaks both. |
| `C:\dfd-data\pixels\FFppOriginals` | 0.064 | FF++ originals (r1/r2 masters) | PIXEL_MASTER | **KEEP** | used by tests/test_infer.py (cross-build equivalence gate). |
| `C:\dfd-data\eval_degraded\r1` | 0.261 | local slice, fixed degraded eval copies | PIXEL_MASTER | **KEEP** | LOCKED: evaluation sets keep fixed degraded copies; also used by tests. Unsure, so kept. |
| `C:\dfd-data\runs` | 0.035 | m16/m20/smoke/repro-smoke runs | KEEP_CHECKPOINT | **KEEP** | 20 run folders with checkpoints and logs. |
| `C:\dfd-data\frozen\layer1_v1` | 0.006 | Layer 1 frozen checkpoint + sidecar | KEEP_CHECKPOINT | **KEEP** | best.pt (SHA-256 5b561418...d50c8) and best.pt.layer1.json; also two hidden ._ stubs. |
| `C:\dfd-data\manifests` | 0.001 | local slice | KEEP_MANIFEST_OR_REPORT | **KEEP** | local_v1_slice.parquet and log. |
| `C:\dfd-data\venvs\dfd` | 5.168 | Python environment (torch 2.6.0+cu124) | KEEP_REPO | **KEEP** | the existing environment used for all runs. |
| `C:\dfd-data\{cache,checkpoints,embeddings,raw,slice}` | 0.000 | (empty folders) | OTHER | **KEEP** | 0 bytes. |
| `C:\dfd-data\scratch\m41` | 1.385 | m41 first attempt | SCRATCH | **DELETE** | tag clone + fresh venv with the non-loading torch 2.14.1 (1.35 GB). The finding is documented in reports/m41-asus-fresh-clone.md. |
| `C:\dfd-data\scratch\m41b` | 0.088 | m41b clone of 9a1a0f2, 4 copied videos, repro_check.json | SCRATCH | **KEEP** | repro_check.json (cited by the m41 report) exists only here; copy it into reports/data first, then this folder is DELETE. |
| `C:\dfd-data\scratch\DF40` | 0.217 | DF40 code repository clone (not videos) | SCRATCH | **DELETE** | third-party code/figures cloned during the data hunt; re-clonable. Unsure only in that reports may refer to it. |
| `C:\dfd-data\scratch\bench\celebdf_cache.npy` | 0.224 | Celeb-DF frozen-backbone embedding cache | EMBEDDING_CACHE | **DELETE** | 229.7 MB cache from the m16 benchmark. |
| `C:\dfd-data\scratch\bench (rest: m16/m20/m25/m29/m32 logs, JSON)` | 0.001 | harness benchmarks | SCRATCH | **KEEP** | about 1 MB of raw harness records. |
| `C:\dfd-data\scratch\hf_cache` | 0.557 | OpenAI CLIP weights (HF cache) | OTHER | **KEEP** | required by every model load under this data root (docs/LAYER1_USAGE.md). |
| `C:\dfd-data\scratch\{df40_json,genvidbench_meta}` | 0.048 | DF40 / GenVidBench metadata | KEEP_MANIFEST_OR_REPORT | **KEEP** | label/metadata files used to build manifests. |
| `C:\dfd-data\scratch\{m34_videos,m34_videos_cpu}` | 0.034 | FF++ originals copied for m34 timing | SCRATCH | **DELETE** | 24 copied videos; originals untouched. |
| `C:\dfd-data\scratch\{m20,m42,m44,m46,test_fixtures}` | 0.006 | scratch scripts and fixtures | SCRATCH | **KEEP** | m42_gap.py / m44_logits.py are not in git and the Mac needs them; test_fixtures is used by tests. |
| `C:\dfd-data\scratch\{df40_quota_probe,gdrive_listings,gdrive_probe}.json` | 0.000 | access-blocker probes | KEEP_MANIFEST_OR_REPORT | **KEEP** | evidence for the DF40 / Drive blockers. |
| `C:\dfd-data\scratch\*.out, *.log, *.txt, infer_test.json, m34_infer_*.json, lan_found.flag (28 files)` | 0.000 | logs of earlier tasks | SCRATCH | **DELETE** | each under 1 MB; reports hold the results. |
| `C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\Celeb-DF-v2` | 9.459 | Celeb-DF v2 (V1 project copy) | RAW_VIDEO | **KEEP** | V2 code reads it (DFD_V1_ROOT default in freeze_layer1.py; local slice source). Not downloaded for this project. |
| `C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\data` | 0.985 | FF++ subset (V1 project) | RAW_VIDEO | **KEEP** | source of the FF++ originals/manipulations used in m34/m41/m42/m44. |
| `C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\.git` | 10.754 | V1 repository history | OTHER | **KEEP** | V1 project, not this one. |
| `C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\{final_dataset,processed_master_dataset,*.h5,code}` | 2.552 | V1 project artefacts | OTHER | **KEEP** | V1 project. |
| `C:\Users\nipun\Desktop\Nipun\projects\sample dfd` | 2.037 | V1 demo (training data, demonstration videos) | OTHER | **KEEP** | unclear origin; kept. |
| `C:\Users\nipun\Downloads\Celeb-DF-v2` | 9.459 | Celeb-DF v2 (extracted) | RAW_VIDEO | **KEEP** | UNSURE. Downloaded 2025-09-21, before V2 began; identical size and file count (6,530) to the Desktop V1 copy. Candidate to delete if you confirm it is a duplicate. |
| `C:\Users\nipun\Downloads\Celeb-DF-v2 - Copy` | 1.258 | Celeb-DF v2 (partial copy, 799 files) | RAW_VIDEO | **KEEP** | UNSURE. Candidate to delete if you confirm. |
| `C:\Users\nipun\Downloads\Celeb-DF-v2.zip` | 9.269 | Celeb-DF v2 archive | ARCHIVE_ZIP | **KEEP** | UNSURE. Archive of the extracted copy above. Candidate to delete if you confirm. |
| `C:\Users\nipun\Downloads\{ffmpeg-7.1.1-essentials_build.zip, ffmpeg-7.1.1-essentials_build}` | 0.086 | ffmpeg install archive | ARCHIVE_ZIP | **KEEP** | the ffmpeg build in use (provenance recorded in outputs); kept. |
| `C:\Users\nipun\Downloads\{V2 context documents, papers, reading list}` | 0.020 | V2 project documents (pdf/docx) | KEEP_MANIFEST_OR_REPORT | **KEEP** | reference documents. |
| `C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT (repo, .git, .venv, reports, src ...)` | 0.761 | dfd-v2 repository and its .venv | KEEP_REPO | **KEEP** |  |
| `C:\Users\nipun\.cache\huggingface` | 0.001 | HF client cache | OTHER | **KEEP** | 1 MB. |
| `C:\Users\nipun\Desktop\Vedas Personal folder, other Downloads files, other projects` | 0.000 | not part of this project | OTHER | **KEEP** | personal files/installers/other projects, not downloaded for this project; not itemised or summed. |

## What I was unsure about

1. **`pixels_n2` and `pixels_n2eval` (31.3 GB)** follow your rule (pixel masters: DELETE), but they are the working subset for any further ASUS training or r2 evaluation, and nothing in the repo regenerates them on this machine (the raw GenVidBench/CoCoVideo/DF40 videos are not here). They come back only from the Mac over the LAN. If more ASUS runs are planned (Phase 2 or 3), delete them last.
2. **`pixels\LocalV1`, `pixels\FFppOriginals`, `eval_degraded\r1`** are pixel masters but the repo tests and `freeze_layer1.py repro-check` read them, so I kept them (1.2 GB).
3. **Celeb-DF in Downloads (three items, about 20 GB)** predate this project (V1, September 2025) and are unlabelled duplicates of the Desktop copy by size and file count; I did not hash them. The V2 code reads the Desktop copy.
4. **`scratch\m41b\repro_check.json`** is cited by the m41 report but is not in git; copy it to `reports/data/` before deleting that folder. Likewise `scratch\m42\m42_gap.py` and `scratch\m44\m44_logits.py` are uncommitted and the Mac needs them.
5. **`r2_subset\scratch\hf_cache`** (0.56 GB) is likely a second copy of the CLIP weights that the harness runs used; I kept both caches.
6. **`scratch\DF40`** is a clone of third-party code, marked DELETE; check no report points readers to it.
7. Not inspected: `AppData`, other drives (none exist), browser downloads outside the folders above, and any copy of the datasets on the Mac.
