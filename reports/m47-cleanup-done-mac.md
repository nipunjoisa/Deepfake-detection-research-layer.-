# m47: Mac cleanup executed (from the plan in `reports/m46-cleanup-plan-mac.md`)

Log: `/Users/nipunjoisa/dfd-data/logs/m47_cleanup.log`. Deleted with `rm -rf` (permanent; nothing was moved to the Trash, the Trash was not touched). Every path was taken from the plan, passed an allow-list check (inside `/Users/nipunjoisa/dfd-data`, or the one CoCoVideo folder in Downloads), contained none of `dfd-v2`, `frozen`, `runs`, `manifests`, `reports`, `venv`, `layer2-demo`, `lan_package`, and was a real directory, not a link.

## Pre-checks (all passed, run before deleting)
1. `git status` of dfd-v2: no tracked changes (only an untracked `.DS_Store`); local `main` had nothing unpushed (origin had one newer ASUS commit, pulled fast-forward).
2. `frozen/layer1_v1/best.pt` SHA-256 `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`: equal.
3. `layer2-demo/sample_videos/cocovideo_100`: 100 files; every file's SHA-256 equals a CoCoVideo source file (100 ok, 0 bad); folder is on the Desktop, outside the data root and Downloads.
4. Repo has 64 reports, 75 result JSONs; the data root has 54 manifests (13 manifest/split files tracked in git).

## Deleted (13 folders, 569.7 GiB listed, about 544 GiB actually freed)
| path | size GiB |
|---|---|
| dfd-data/raw/genvidbench/GenVidBench/Pair2 | 186.30 |
| dfd-data/raw/genvidbench/GenVidBench/Pair1 | 68.94 |
| dfd-data/raw/genvidbench/GenVidBench/6.7m | 4.66 |
| dfd-data/raw/df40_hf/train | 41.85 |
| dfd-data/raw/cocovideo/CoCoVideo-26K_extracted | 52.51 |
| Downloads/CoCoVideo-26K | 52.51 |
| dfd-data/raw/df26/fake | 2.66 |
| dfd-data/raw/df26/real | 0.52 |
| dfd-data/raw/df26/frames | 0.15 |
| dfd-data/raw/ffpp/original_sequences | 1.81 |
| dfd-data/pixels | 108.86 |
| dfd-data/pixels_n2 | 41.37 listed, 15.5 freed |
| dfd-data/eval_degraded | 7.52 |

`pixels_n2` is hard-linked with `lan_package/pixels_n2` (the plan's per-folder sizes had counted each shared file once, under `lan_package`). Deleting `pixels_n2` therefore removed only its own directory entries; the 25.9 GiB of shared r2 masters of the S-N2 / FF++ / DF40 sets still exist through `lan_package`, which was kept. The r2 masters of CoCoVideo and DF26 that lived only in `pixels_n2` are gone.

## Free space (`df -h` of the data volume)
Before: 204 GiB available (702 GiB used). After: **748 GiB available** (158 GiB used). Freed about 544 GiB.

## What remains in the data root (du, GiB)
| item | GiB |
|---|---|
| lan_package | 31.47 |
| embeddings | 2.37 |
| scratch (p38_infer_test 0.92, hf_cache 0.56, extract 0.11, small files) | 1.60 |
| runs | 0.32 |
| manifests | 0.23 |
| raw (DF26 metadata/README/LICENSE/prompts/.cache, FF++ splits, CoCoVideo access records, empty dataset folders) | 0.02 |
| meta | 0.01 |
| frozen (layer1_v1, layer1_v1_candidate) | 0.01 |
| logs | 0.01 |

Kept by instruction or by the plan: lan_package (all), embeddings, scratch/p38_infer_test, scratch/extract, scratch/hf_cache, the Hugging Face xet cache, the DF26 `.cache` folder, the CoCoVideo licence PDF and the `CoCoVideo-26K.zip` stub in Downloads, all runs and frozen checkpoints, manifests, logs, the venv, the repo, and the 100-video demo sample (with its `_unused_from_aborted_runs` folder).

## After-checks
`frozen/layer1_v1/best.pt` hash unchanged; `layer1_v1_candidate` checkpoint present; sample folder still 100 videos; `lan_package/pixels_n2` files readable. Nothing in the repo was touched; no tags changed.

## What can no longer be done on this Mac
Re-encoding, re-sampling or re-embedding any dataset, and re-evaluating a model on CoCoVideo or DF26 pixels, needs a new download. Models can still be re-scored on the S-N2 / FF++ / DF40 sets through `lan_package`, and everything stored as logits, embeddings, manifests and reports remains.
