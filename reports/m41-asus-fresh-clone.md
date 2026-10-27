# m41 — ASUS fresh-clone verification of the Layer 1 freeze: ALL STAGES PASS (commit 9a1a0f2, existing environment)

Machine: ASUS (Ryzen 7 3750H, Windows 11 build 10.0.26200, GTX 1660 Ti), 2026-10-27. No token was used or printed; no video, frame, cache, embedding or checkpoint is committed; no other torch wheel was installed; no tag was moved or recreated. This report replaces the earlier m41 report; the earlier torch DLL finding is kept in section 4.

## 1. Stage results
| # | Stage | Result | Detail |
|---|---|---|---|
| 1a | Frozen checkpoint found | **PASS** | `C:\dfd-data\frozen\layer1_v1\best.pt` (1,042,885 bytes) and `C:\dfd-data\frozen\layer1_v1\best.pt.layer1.json` (5,265,766 bytes). `C:\dfd-data\frozen\` directly holds no files, only the `layer1_v1` folder, so that folder was used. Nothing moved or renamed. The folder also holds two hidden 4 KB `._best.pt*` stubs (macOS copy artefacts), untouched. |
| 1b | Checkpoint SHA-256 | **PASS** | `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8` = the value in `reports/m40-final-freeze.md`. |
| 1c | Sidecar SHA-256 | **PASS** | `6df01d144539e3e1c976c8e2ee733c654b233de9f37be272eae789ca7ca567c6`. `m40-final-freeze.md` gives only the prefix `6df01d144539` (matches); the full hash is in `reports/layer1_freeze/layer1_v1/layer1_manifest.json` (line 81) and equals it. |
| 2 | `python scripts/freeze_layer1.py repro-check --deps reuse` run from a fresh clone of `9a1a0f2` (head of the code; local `main` has two docs/report commits on top), existing env `C:\dfd-data\venvs\dfd` (torch 2.6.0+cu124), criteria unchanged | **PASS (every stage)** | Result file: `C:\dfd-data\scratch\m41b\repro_check.json`. Stage list below. matplotlib 3.11.2 was already installed in this environment, so nothing was installed. |
| 3 | `dfd.infer` with the frozen checkpoint on 4 local videos (2 real, 2 fake) | **PASS** (4/4 ok, schema valid, no warnings) | Section 3; `reports/data/asus_infer_check.json`. |

Stage 2 detail (all from the script's own criteria):
| Stage | Result | Seconds |
|---|---|---|
| clone | HEAD `9a1a0f20bbdc0ffb11fcd15624ac281f80d86fd2` | 1.0 |
| venv (dfd imported from the clone's `src`) | pass | 18.0 |
| pytest (whole suite) | **144 passed**, 0 failed | 1,404.4 |
| 100-step smoke training on `manifests/local_v1_slice.parquet` | 100 steps logged, loss 0.6989 (first 5) -> 0.6721 (last 20) | 256.8 |
| calibration fit (`dfd.export.fit`) | sidecar written | 28.1 |
| `dfd.infer` on 3 videos | 3 / 3 ok | 18.4 |
(m37 had 143 tests on `9e2e211`; 144 here at `9a1a0f2`.)

## 2. Versions on this machine
ffmpeg 7.1.1-essentials_build-www.gyan.dev, libavcodec 61.19.101, libx264 core 164 r3204 373697b; PyAV 18.1.0; torch 2.6.0+cu124; open_clip 3.3.0; numpy 2.4.6; Python 3.11.5; Windows-10-10.0.26200. Inference ran on CUDA with recipe r2, model_version `f266067/55f916d2/r2`, calibration temperature 1.3544, threshold logit 1.9634.

## 3. 4-video inference (frozen checkpoint, recipe r2)
Videos copied unchanged into `C:\dfd-data\scratch\m41b\vids` (originals untouched). Source: the FF++ and Celeb-DF files on this machine.
| Video (relative id) | True label | Logit | p_fake | Decision at threshold 1.9634 |
|---|---|---|---|---|
| Celeb-DF-v2/Celeb-real/id0_0000.mp4 | real | 1.60910 | 0.766 | real |
| FF++ original_sequences/youtube/c23/videos/008.mp4 | real | -2.40171 | 0.145 | real |
| FF++ manipulated_sequences/Deepfakes/c23/videos/008_990.mp4 | fake | 0.17427 | 0.532 | real |
| FF++ manipulated_sequences/FaceSwap/c23/videos/033_097.mp4 | fake | 1.91020 | 0.804 | real |

This is a pipeline check on n=4, not a performance result. Observation, not explained: both fakes fall below the 95%-real-TPR threshold (the FaceSwap clip by 0.05 logit) and the Celeb-DF real scores above the FF++ real. The checkpoint is a mixed-domain model whose face validation AUC was 0.781 (`m40`), so low scores on face fakes are not by themselves surprising, but this was not investigated. Unseen-content scores 512.8-611.6 (sidecar p95 on validation 883.9). No cross-machine logit comparison was made, because the Mac's per-video values are not in this repository's `m40` report.

## 4. First attempt (earlier the same day): stopped, torch 2.14.1 in a fresh venv does not load
That attempt cloned tag `layer1-v1` and made a fresh venv.
* Tag check **PASS**: `git rev-parse layer1-v1` = `d78c7c152dfd1c074ceeedcc373f57bca7226171` (annotated, `git cat-file -t` = `tag`); `layer1-v1^{commit}` = `c02d0cf1fdddccbda1ae5806925a0c4a1ac55b5d`.
* Install **PASS** (`pip install -e ".[dev]"`, 290 s, 1.35 GB): unpinned torch resolved to **2.14.1** (CPU-only Windows wheel), torchvision 0.29.1, open_clip_torch 3.3.0, av 18.1.0, numpy 2.4.6.
* `import torch` **FAIL**: `OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed. Error loading ...\torch\lib\c10.dll`. `ctypes.WinDLL` loads `libiomp5md.dll` but `c10.dll` and `torch_cpu.dll` fail on their own; same with a minimal `PATH` and with `KMP_DUPLICATE_LIB_OK=TRUE`; VC++ runtime is current (14.51.36247), CPU has AVX2 (no AVX-512). The existing environment's torch 2.6.0+cu124 imports fine. Cause not determined (a CPU/OS-build incompatibility of that wheel is a guess, untested). No other torch wheel was installed, which is why this verification used the existing environment.
* matplotlib was missing from that venv (the `[dev]` extra at the tag holds only pytest; `9a1a0f2` adds it); matplotlib 3.11.2 was installed there.
* The attempt then stopped because the frozen checkpoint was not on the machine; a second attempt stopped for the same reason at the missing `C:\dfd-data\frozen\layer1_v1\`. The checkpoint has since been copied here, which enabled this run.

## 5. What this does and does not show
Shown: the checkpoint and sidecar on this machine are bit-identical to the manifest; the code at `9a1a0f2` passes its whole test suite, smoke training, calibration fit and inference from a fresh clone on the ASUS with the existing environment. Not shown: a fresh-venv install with the newest torch (blocked by the DLL failure above), and agreement of ASUS logits with the Mac's (no Mac per-video values were available for comparison).
