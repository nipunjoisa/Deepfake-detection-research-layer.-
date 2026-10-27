# m41 (second attempt, 2026-10-27) — STOPPED at step 1: `C:\dfd-datarozen\layer1_v1\` does not exist

Instruction was: verify that directory, hash checkpoint and sidecar against `reports/m40-final-freeze.md` (checkpoint `5b561418...d50c8`), STOP if no match.

| Stage | Result | Detail |
|---|---|---|
| 1. `C:\dfd-datarozen\layer1_v1\` exists, SHA-256 matches manifest | **FAIL / STOP** | The directory is absent. Top-level folders of `C:\dfd-data`: cache, checkpoints, embeddings, eval_degraded, manifests, pixels, r2_subset, raw, runs, scratch, slice, venvs; there is no `frozen`. No `layer1_v1` directory and no sidecar with that name anywhere under the data root (the only `*.layer1.json` files are the m25 harness and repro-smoke sidecars; the only `frozen` folder is `r2_subsetrozen\demo_m25_ln`). Not found on the Desktop or Downloads either. Nothing to hash, so no comparison with `5b561418...d50c8` was possible. |
| 2. Fresh-clone check of `9a1a0f2` in the existing environment | NOT RUN | Stopped at step 1. |
| 3. 4-video `dfd.infer` and `reports/data/asus_infer_check.json` | NOT RUN | Needs the frozen checkpoint and sidecar. |
| 5. Tag `layer1-v1.1` | **NOT CREATED** | Rule: tag only if every stage of step 2 passed; step 2 was not run. |

Also: local `main` is at `e8fe177` (the m41 report commit), which sits on top of `9a1a0f2`; the commit to clone for the check is `9a1a0f2`.

To finish: copy the checkpoint and its `.layer1.json` sidecar from the Mac (`/Users/nipunjoisa/dfd-data/frozen/layer1_v1/`) to `C:\dfd-datarozen\layer1_v1\`.

---

# First attempt (earlier the same day), kept below including the torch DLL finding

# m41 — ASUS fresh-clone verification of `layer1-v1`: STOPPED at step 3 (frozen checkpoint not on this machine)

Machine: ASUS (Ryzen 7 3750H, Windows 11 build 10.0.26200, GTX 1660 Ti), 2026-10-27. No tag was moved or recreated; nothing but this report is committed; no token was used or printed; nothing was downloaded other than the pip install of step 2.

## Stage results
| # | Stage | Result | Detail |
|---|---|---|---|
| 1 | Clone `nipunjoisa/dfd-v2` into a new empty directory (`C:\dfd-data\scratch\m41\repo`), tag `layer1-v1` | **PASS** | `git rev-parse layer1-v1` = `d78c7c152dfd1c074ceeedcc373f57bca7226171` (`git cat-file -t` = `tag`, i.e. annotated); `git rev-parse layer1-v1^{commit}` = `c02d0cf1fdddccbda1ae5806925a0c4a1ac55b5d`; checkout HEAD = `c02d0cf`. All three match the expected values. |
| 2a | Fresh venv, `pip install -e ".[dev]"` | **PASS (install)** | Python 3.11.5; 290 s; venv size 1.35 GB. Unpinned `torch` resolved to **2.14.1** (the Mac's version, a CPU-only Windows wheel: `torch_cpu.dll` 306 MB, no CUDA libraries), `torchvision 0.29.1`, `open_clip_torch 3.3.0`, `av 18.1.0`, `numpy 2.4.6`, `pandas 3.1.0`, `scikit-learn 1.9.1`, `pytest 9.1.1`. |
| 2b | `import torch` in that venv | **FAIL** | `OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed. Error loading ...\torch\lib\c10.dll`. Isolated: `ctypes.WinDLL` loads `libiomp5md.dll` but **`c10.dll` and `torch_cpu.dll` fail on their own**; same failure with a minimal `PATH` and with `KMP_DUPLICATE_LIB_OK=TRUE`. Microsoft VC++ runtime is current (14.51.36247), CPU capability AVX2 (no AVX-512). The existing environment (`torch 2.6.0+cu124`) imports fine. So **torch 2.14.1 does not initialise on this machine**; I did not install another torch wheel (project rule), so the fresh venv cannot run any torch code. Cause not determined (a CPU/OS-build incompatibility of this wheel is my guess, untested). |
| 2c | matplotlib for `tests/test_results_pack.py` | noted | **matplotlib was not in the venv** (the `[dev]` extra at this tag holds only pytest; the later main commit `9a1a0f2` adds matplotlib to the dev extras). I installed **matplotlib 3.11.2** into the venv; it imports. |
| 3 | Locate the frozen checkpoint (from `reports/m40-final-freeze.md`) and verify its SHA-256 | **FAIL: not on this machine, STOP** | The report places it at `/Users/nipunjoisa/dfd-data/frozen/layer1_v1/` (checkpoint + sidecar; also `runs/p36_long_s0/best.pt` = step 10000) on the **MacBook**, expected SHA-256 `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`. On this machine: no `layer1_v1` or `p36_long_s0` directory under `C:\dfd-data`; I hashed all 77 `.pt` files under the data root and **none** equals that SHA-256 (the only `frozen` folder is `C:\dfd-data\r2_subset\frozen\demo_m25_ln`, a harness demo). |
| 4 | `scripts/freeze_layer1.py` fresh-clone check (pytest, 100-step smoke, calibration fit, 3-video infer) | **NOT RUN** | Stopped at step 3 as instructed. (For reference, the same script on the working repo at an earlier commit passed every stage here: m37, 143 tests; that is not a result for this tag.) |
| 5 | `dfd.infer` on the Mac's 4 videos and logit comparison | **NOT RUN** | Needs the frozen checkpoint and its sidecar. The Mac values it would be compared with are in `reports/m40-final-freeze.md` (the 800-video run: pixels bitwise equal to the stored r2 masters 800/800, max logit difference 1.43e-06 on the Mac; the 4-video clone check: logits bitwise equal to that run). **I could not even identify which 4 videos or their Mac logits from that report: it gives no per-video values**, so step 5 also needs them from the Mac (`reports/data/m39_infer_check.json`, `scripts/p38_infer_check.py`). |

## Versions on this machine
ffmpeg 7.1.1-essentials_build-www.gyan.dev (libavcodec 61.19.101, libx264 core 164 r3204 373697b); PyAV 18.1.0 (fresh venv) / 18.1.0 (existing env); torch 2.14.1 (fresh venv, does not load) / 2.6.0+cu124 (existing env); open_clip 3.3.0; numpy 2.4.6; Python 3.11.5. The Mac's ffmpeg and libx264 strings are not recorded in `m40-final-freeze.md` (the provenance record was added after the Mac's pixel masters were built), so a cross-build comparison can only use the gate of m37 (embedding cosine >= 0.995, |logit shift| <= 0.05), not the Mac's bitwise result.

## What is needed to finish
1. **Frozen checkpoint and sidecar from the MacBook**, `/Users/nipunjoisa/dfd-data/frozen/layer1_v1/` (copy over the local network or disk; the files are licensed-data derivatives, never git): checkpoint SHA-256 must equal `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`.
2. **The 4 videos and the Mac's per-video logits** for step 5 (from `m39_infer_check.json`); the videos themselves are licensed data and also have to come from the Mac or from the same sources on this machine (FF++ originals and Celeb-DF are here; GenVidBench, CoCoVideo and DF26 videos are not, only their r2 pixel masters in the LAN package).
3. **A torch that loads for the fresh-venv part.** Either allow a different torch wheel in the fresh venv (for example 2.6.0, the version this machine's checkpoints were built with), or run the stages with the existing environment (`--deps reuse`, as the freeze script does by default). Decide which; I changed nothing.
