# m47 — ASUS cleanup executed

Machine ASUS, 2026-10-27. Executed the DELETE rows of `reports/m46-cleanup-plan-asus.md` plus the three Celeb-DF items in Downloads after a full file-by-file check. Deletion was permanent (`shutil.rmtree` / `os.remove`); the Recycle Bin was not touched or emptied. No tag moved. Item list and sizes: `reports/data/m47_cleanup_asus.json`.

## Step 1: commit before deleting
Commit `899d0ea` on main (pushed, `git status` clean, local HEAD = origin/main): `scripts/m42_gap_asus.py`, `scripts/m44_logits_asus.py`, `reports/data/m41_repro_check_asus.json`. The Mac already had different `scripts/m42_gap.py` and `scripts/m44_logits.py` (different content hashes), so the ASUS versions were added under `_asus` names instead of overwriting them.

## Step 2: pre-checks
* Frozen checkpoint SHA-256 `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`: **PASS** (sidecar `6df01d14...67c6` also unchanged).
* Reports (66 `.md`) and result JSONs (76 in `reports/data`) exist in the repo: PASS.
* **MISMATCH with the instruction:** "manifests ... exist in the repo" is not literally true. The repo has no `manifests/` folder (0 tracked files); the manifests live in the data root, as the project rules file says: `C:\dfd-data\manifests\local_v1_slice.parquet` and `C:\dfd-data\r2_subset\manifests\n2.parquet`, `n2_lan.parquet` (all present, none on the delete list). The repo does track `splits/` (13 files). I judged the purpose of the check (the manifests survive) met and continued; nothing on the delete list touches a manifest.

## Step 4: Celeb-DF in Downloads vs the Desktop V1 copy
Reference `Desktop\...\Deepfake detection project\Celeb-DF-v2`: 6,530 files, 10,156,100,196 bytes (9.459 GiB). SHA-256 of every file compared (zip entries hashed in-stream, no extraction).
| Downloads item | Files | Bytes | Files with same relative path and SHA-256 | Result |
|---|---:|---:|---:|---|
| `Celeb-DF-v2` (extracted) | 6,530 | 10,156,100,196 | 6,530 | every file matches: deleted |
| `Celeb-DF-v2 - Copy` | 799 | 1,350,381,155 | 799 | every file matches: deleted |
| `Celeb-DF-v2.zip` | 6,530 entries | 10,156,100,196 | 6,530 | every entry matches: deleted |
The Desktop copy was not modified (still 6,530 files).

## Step 3 + 4: what was deleted (53.173 GiB, 33 items)
| Item | GiB | Category |
|---|---:|---|
| `C:\dfd-data\r2_subset\pixels_n2` | 25.755 | PIXEL_MASTER |
| `C:\dfd-data\r2_subset\pixels_n2eval` | 5.568 | PIXEL_MASTER |
| `C:\dfd-data\scratch\m41` | 1.385 | SCRATCH |
| `C:\dfd-data\scratch\DF40` | 0.217 | SCRATCH |
| `C:\dfd-data\scratch\bench\celebdf_cache.npy` | 0.224 | EMBEDDING_CACHE |
| `C:\dfd-data\scratch\m34_videos` | 0.030 | SCRATCH |
| `C:\dfd-data\scratch\m34_videos_cpu` | 0.004 | SCRATCH |
| `C:\dfd-data\r2_subset\scratch\n2_present_tmp.parquet` | 0.004 | SCRATCH |
| 22 loose log/output files in `C:\dfd-data\scratch` (fit_m25_*.out, infer_test.json, lan_fetch*.out, lan_found.flag, lan_poll.log, m20_export_smoke.out, m34_infer_*.json/.log, pytest_*.txt, repro*.out) | under 0.001 | SCRATCH |
| `C:\Users\nipun\Downloads\Celeb-DF-v2` | 9.459 | RAW_VIDEO |
| `C:\Users\nipun\Downloads\Celeb-DF-v2 - Copy` | 1.258 | RAW_VIDEO |
| `C:\Users\nipun\Downloads\Celeb-DF-v2.zip` | 9.269 | ARCHIVE_ZIP |
Note: the plan said "28 files" of loose logs; I deleted the 22 I could enumerate by name and left the three probe JSONs (`df40_quota_probe`, `gdrive_listings`, `gdrive_probe`), which the plan keeps. Every path was absolute and none contained dfd-v2, frozen, runs, manifests, reports, venvs or the Desktop V1 folder (the script refuses those).

## Step 6: result
* **Free space on C:** 137.44 GiB before, **190.63 GiB after** (+53.19 GiB; matches the 53.17 GiB deleted).
* **`C:\dfd-data` now 7.966 GiB** (39,251 files; was 41.152 GiB): venvs 5.168, pixels 0.975 (LocalV1 + FFppOriginals), r2_subset 0.820 (runs 0.226, scratch/hf_cache 0.557, manifests 0.018, splits, reports, frozen demo), scratch 0.700 (CLIP weight cache 0.557, `m41b` 0.088, metadata, scripts), eval_degraded 0.261, runs 0.035, frozen 0.006.
* Verified after deleting: frozen checkpoint and sidecar hashes unchanged; Desktop Celeb-DF-v2 still 6,530 files.
* **Consequence to remember:** `n2.parquet` / `n2_lan.parquet` now point at pixel files that no longer exist here. Any ASUS run on the r2 data (training or evaluation) needs the masters re-sent from the Mac (`r2_subset\package_sha256.txt` verifies a re-copy). The repo test suite was not re-run after the cleanup; the tests and the repro-check read `pixels\LocalV1`, `pixels\FFppOriginals` and `eval_degraded`, which were kept.
