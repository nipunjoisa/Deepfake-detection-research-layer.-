# m34 — Layer 1 as a product: inference tool, calibration/unseen-content fitting, freeze script and model card, reproducibility check

Machine: ASUS (GTX 1660 Ti, CUDA, fp32), 2026-10-25. Everything here was built and tested on small data (the stand-in slice, the FF++ originals and the existing LayerNorm / Effort / DevFD checkpoints of m25 and the 20-step smoke checkpoints); **the numbers below are harness checks, not research results**. The Mac plugs in the real checkpoint later: train, then `python -m dfd.export.fit`, `python scripts/freeze_layer1.py freeze`, `python -m dfd.infer`.

## 1. What was built
| Piece | Where | Commit |
|---|---|---|
| Inference tool `python -m dfd.infer` | `src/dfd/infer/` (`video.py` recipe, `predict.py` predictor + sidecar, `schema.py` contract + validator, `__main__.py` CLI) | 31f3a17 |
| Calibration and unseen-content fitting | `src/dfd/export/fit.py` (library + `python -m dfd.export.fit`) | 2d03b31, ed52dbe |
| Freeze script, model card, reproducibility check | `scripts/freeze_layer1.py` (`freeze`, `repro-check`) | 72be958 |
| Tests | `tests/test_infer.py` (10), `tests/test_fit.py` (8), `tests/test_freeze.py` (3) | |
| This report, repro result, demo freeze output | `reports/m34-layer1-product.md`, `reports/data/repro_check.json`, `reports/layer1_freeze/demo_m25_ln/` | final commit |

### Commands
```
# 1. inference (video or folder; recursive; one JSON)
python -m dfd.infer <video or folder> --checkpoint <ckpt.pt> --out out.json [--device auto|cuda|mps|cpu] [--recipe r2|r1] [--sidecar <path>] [--allow-uncalibrated] [--log progress.txt]
# 2. fit the sidecar <ckpt>.layer1.json from several validation datasets (equal weight each)
python -m dfd.export.fit --checkpoint <ckpt.pt> --recipe r2 \
   --dataset "name=genvidbench_val,manifest=manifests/n2_lan.parquet,split=val,split_csv=splits/holdout_r2_primary.csv.gz,split_column=role,max=500" \
   --dataset "name=ffpp,manifest=manifests/n2_lan.parquet,split=val,prefix=ffpp:" [--ood-method mahalanobis|energy]
# 3. freeze: manifest + model card (checkpoint copied to <data root>/frozen/<name>/, never into git)
python scripts/freeze_layer1.py freeze --checkpoint <ckpt.pt> --name <name> --eval-report reports/data/m25_eval_<run>.json
# 3b. reproducibility check: fresh clone + fresh venv + pytest + 100-step smoke + fit + infer on 3 videos
python scripts/freeze_layer1.py repro-check [--deps reuse|install] [--skip-pytest] [--keep]
```
`DFD_DATA_ROOT` selects the data root (manifest paths are relative to it). On the ASUS the r2 subset is `C:\dfd-data\r2_subset`.

## 2. Inference tool (step 1)
**Pipeline** (exactly `scripts/build_n2.py`): `ffmpeg -an -vf "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'" -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p -threads 2` into a temporary file, then the unchanged r1 sampler (PyAV, 8 frames at `np.linspace(0, N-1, 8, dtype=int)`, PIL bicubic stretch to 224 x 224); the temporary file is deleted. The model is rebuilt from the checkpoint's own config (PEFT mode and `peft_kwargs`: LayerNorm, Effort/SVD, DevFD all loaded in tests and on the m25 checkpoints), fp32; device CUDA, else MPS, else CPU. One video at a time (batch of one clip), so a video's output does not depend on the other files in the folder.

**Output** (`dfd.infer.schema`, validated before writing): per video `embedding` (512 floats, mean over the 8 frames), `logit`, `p_fake` (= sigmoid(logit / T), T from the sidecar), `decision` (fake iff logit > the sidecar's operating threshold), `confidence` (calibrated probability of the decided class), `threshold_logit`, `temperature`, `ood_score` (the unseen-content score; Mahalanobis by default, from the sidecar statistics) with `ood_method` and the sidecar's `ood_p95_val`, `model_version` (`<git hash>/<config hash>/<recipe>`), `recipe`, `source` (width, height, fps, duration_s, codec, bitrate_bps, container, file_bytes; audit only, never a model input), `warnings`, `timing_s`. A broken file becomes `{"video", "status": "error", "error"}` and the run continues (exit code 1; 2 on a setup error). Without a sidecar the tool refuses unless `--allow-uncalibrated` (then `confidence` and `ood_score` are null and the result carries a warning).

**Tests (10, all pass):** r2 geometry (short side 256, even sides, aspect kept, 24 fps, h264/yuv420p); r1 vs r2 pixel shapes and timing; schema validation (valid, inconsistent decision, wrong embedding length); **determinism** (same video twice, and across a fresh predictor instance: identical embedding, logit and every field except timing); **CPU vs GPU** (embedding max abs difference < 1e-3, logit < 1e-3, same decision); sidecar of a different checkpoint rejected; uncalibrated mode and error entries; folder CLI with a broken file; and the two frame equivalence tests below.

### Equivalence with the stored pixel masters
| Test | Videos | Result |
|---|---|---|
| r1 (`--recipe r1`) vs the stand-in slice's stored r1 master | 5 (Celeb-DF real, Celeb-DF synthesis, FF++ Deepfakes, FF++ original, Celeb-DF YouTube) | **PSNR > 40 dB** (asserted; bit-identical in practice, as the slice was built with the same code) |
| **r2** (re-encode + sampler) vs the Mac-built r2 master in the LAN package | 5 FF++ originals (071, 008, 033, 035, 101) | PSNR **38.08, 40.29, 40.33, 42.06, 40.35 dB** |

**MISMATCH with the task's 40 dB criterion:** one of the five r2 videos (071) is 38.1 dB, and none is bit-identical. Frame counts and the 8 frame indices are identical to the master's for all five, so selection and resize agree; the difference is the encoder (the Mac's ffmpeg/x264 build vs this machine's ffmpeg 7.1.1 essentials build, both CRF 23 at the same settings), whose quantisation differs between builds. Effect on the model (m25_ln, same checkpoint on our pixels vs the master's): embedding cosine 0.9984 / 0.9994 / 0.9996 / 0.9994 / 0.9993, logit difference at most 0.027, same decision for all five. The test asserts PSNR > 37 dB and cosine > 0.99. Practical consequence: **r2 pixels are reproducible within an encoder build, not across builds**; for bit-exact reproduction the ffmpeg build must be pinned (the freeze manifest records the ffmpeg version string).

### Timings (seconds per video, 20 videos: 16 FF++ originals + 4 Celeb-DF synthesis clips; resolutions 640x480 and up)
| Checkpoint | Device | Total mean / median | Re-encode | Sample (decode + resize) | Model forward |
|---|---|---|---|---|---|
| m25_ln (LayerNorm-only) | GTX 1660 Ti (fp32) | **1.84 / 1.61** | 1.36 / 1.15 | 0.20 / 0.18 | 0.22 / 0.16 |
| m25_effort | GTX 1660 Ti | 1.91 / 1.67 | 1.44 / 1.25 | 0.20 / 0.18 | 0.21 / 0.17 |
| m25_devfd | GTX 1660 Ti | 2.11 / 1.76 | 1.54 / 1.27 | 0.22 / 0.21 | 0.29 / 0.22 |
| m25_ln | CPU (4 videos) | 6.2-7.8 | about 1.2 | about 0.2 | 4.9-5.4 |

The ffmpeg re-encode (CPU, single process with 2 threads) dominates on the GPU: about 75% of the time; the GPU forward is 0.2-0.3 s. The GPU can be in its thermal slow mode (reports/m16); inference is short and bursty, and these timings are with the GPU idle at the start (70 C), so a long folder run may be slower. These runs were separate processes (model load excluded; the first video of a run includes CUDA warm-up).

## 3. Calibration and unseen-content fitting (step 2)
`dfd.export.fit` takes a checkpoint and validation embeddings from several datasets and fits, with **equal total weight per dataset** (1/K, shared equally by its videos): the temperature (weighted NLL), the operating threshold on the logit (the weighted 95% quantile of the real videos' logits, i.e. 95% real TPR on the pooled set; fake iff logit > threshold), and the unseen-content statistics: class-conditional weighted means and one shared covariance with **Ledoit-Wolf shrinkage** generalised to weights (`shrunk_covariance`; checked against scikit-learn for equal weights: same shrinkage within 2%, covariance within 1%), score = squared Mahalanobis distance to the nearer class mean (`--ood-method energy` is available). The sidecar `<ckpt>.layer1.json` (schema `layer1.sidecar/1`, in the data root next to the checkpoint, not in git) holds temperature, threshold, the statistics, the 95th percentile of the score on the pooled validation set (**in-sample, optimistic**; held-out data exceeds it more often, tested), the datasets (name, sizes, SHA-256 of the sorted sample ids, weight), the checkpoint SHA-256, the model version, and the report below.

**Tests (8, all pass):** equal weights per dataset; the small over-confident dataset is not drowned by a 10x larger calibrated one (weighted T clearly above the unweighted pooled T); threshold gives exactly the 95% weighted real TPR (pooled weighted FPR 0.05); report fields per dataset; weighted quantile / ECE basics; shrinkage vs sklearn; Mahalanobis in 512 dimensions with n = 600 (held-out seen > in-sample, unseen > seen, 90% of unseen above the seen 95th percentile); energy method and error cases; the **stand-in slice** with two datasets (Celeb-DF and FF++ validation embeddings from the cached frozen CLIP features and a linear probe: T > 1.5, pooled ECE falls); end to end with the 20-step smoke checkpoint on 24 + 24 slice clips through the CLI.

**Demo fit for the three m25 checkpoints** (harness check; the validation "datasets" are GenVidBench val 120 clips, FF++ originals 120 reals, DF40 120 fakes, each single-source: not a proper multi-dataset validation set). For m25_ln: T = 2.71, threshold logit 0.097, shrinkage 0.079, p95 of the score 330.6. Per dataset, ECE and false-positive rate on reals, before (T = 1, threshold 0) -> after (fitted):

| Dataset (n) | ECE before -> after | FPR on reals before -> after | TPR on fakes before -> after |
|---|---|---|---|
| genvidbench_val (120; 51 real) | 0.098 -> 0.150 | 0.235 -> 0.157 | 0.739 -> 0.725 |
| ffpp_originals (120 real) | 0.265 -> 0.405 | 0.000 -> 0.000 | n/a |
| df40_fakes (120 fake) | 0.744 -> 0.600 | n/a | 0.000 -> 0.000 |
| pooled, equal weight | 0.175 -> **0.057** | 0.070 -> 0.047 | 0.270 -> 0.265 |

Reading, for the harness: the pooled ECE improves a lot while two of the single-class datasets get worse (one temperature cannot fix a dataset-specific shift, and a single-class dataset has no calibration signal of its own); the pooled FPR on reals lands at 5% as designed. The GenVidBench-only checkpoint calls **no** DF40 face-swap fake fake (TPR 0.0), i.e. it was not trained on face data. The real fit on the Mac needs a proper multi-dataset validation pool. The same fit ran for m25_effort (T, threshold in its sidecar) and m25_devfd.

## 4. Freeze script, model card, reproducibility check (step 3)
`freeze` writes `layer1_manifest.json` (git commit and dirty flag, config hash, SHA-256 of the checkpoint / sidecar / manifest / split file, recipe, seeds, evaluation reports by path and SHA-256, ffmpeg and torch versions, notices) and `MODEL_CARD.md` (intended use, model, data sources and licences from the repo's recorded terms: GenVidBench, CoCoVideo EULA with no redistribution, DF40 CC BY-NC 4.0, FF++ ToS, DF26 evaluation only with closed-source generators strictly evaluation-only; recipe; training procedure from the config; calibration; results table read from a given results file, **`<<TBD>>` placeholders when absent**; limitations: closed-source generators weak, metadata shortcuts, thresholds not transferring, single face source; the no-redistribution notice). The checkpoint and sidecar are copied to `<data root>/frozen/<name>/`; the repo-side output holds no checkpoint (test: no `.pt`/`.npz` in the output). 3 tests pass (hashes equal, config hash equal to `dfd.export.layer1.config_hash`, placeholders when no results, sidecar copied and summarised). A demo freeze of m25_ln is in `reports/layer1_freeze/demo_m25_ln/` (PRELIMINARY: seed-0 single run, results from `m25_eval_m25_ln.json`).

**Reproducibility check** (`reports/data/repro_check.json`; run on commit `ed52dbe`, 16:26 on 2026-10-25): **PASS on every stage**.
| Stage | Result | Seconds |
|---|---|---|
| `git clone --local` into a fresh temp dir | HEAD `ed52dbe` | 1 |
| new virtual environment (deps reused through a .pth; clone's `src` first on `PYTHONPATH`) | `dfd` imported from the clone, not from the original repo | 19 |
| `pytest` in the clone | **132 passed** | 1,134 |
| 100-step smoke training (stand-in slice, fp32, batch 4) | 100 steps, loss 0.699 (first 5) -> 0.672 (last 20), finite | 348 |
| `dfd.export.fit` on the smoke checkpoint (24 + 24 clips) | sidecar written | 28 |
| `dfd.infer` on 3 videos with that checkpoint and sidecar | 3 / 3 ok, schema valid | 19 |
**Limit:** `--deps reuse` (used) checks the repo and its tests but not dependency resolution; `--deps install` would `pip install -e .` into the new venv (it downloads torch) and was **not run**, per the project rule against installing other torch wheels.

## 5. Test counts
Whole suite in the fresh clone: **132 passed** (0 failed). New in this prompt: 21 (infer 10, fit 8, freeze 3); the rest were already in the repo or came from the Mac's commits.

## 6. Known gaps
* **The 40 dB equivalence criterion for r2 is not met for every video** (38.1 dB for one of five; none bit-identical), caused by the encoder build; the effect on the model is small (cosine >= 0.998). Pin the ffmpeg build on both machines for bit-exact masters.
* **No real fit yet**: sidecars exist only for harness data; the model's decision threshold, temperature and unseen-content statistics must be fitted on the Mac's real multi-dataset validation pool (equal weight per dataset). The unseen-content 95th percentile is in-sample.
* **Contract fields I could not fill from real data**: none are missing from the output, but `confidence` / `ood_score` / `ood_p95_val` are only meaningful after a proper sidecar fit; `source` values can be null for files whose container lacks a bitrate or fps (e.g. `bitrate_bps`), and are never inputs.
* The m25 checkpoints are LayerNorm / Effort / DevFD seed-0 runs from GenVidBench only: they do not detect DF40 face-swap fakes (0 of 120) and the 20-video demo called 0, 0 and 1 of 20 videos fake (16 FF++ originals, 4 Celeb-DF synthesis).
* Inference re-encodes on the CPU (about 1.2-1.5 s per video, 75% of the total); CPU-only inference of the model is 5 s per video. Videos with fewer than 8 frames or constant frames are flagged in `warnings`, not rejected. MPS inference was not run here (no Mac).
* Batch-of-one inference is deterministic but not identical to batched evaluation at the 1e-5 level (m20).
* `--deps install` of the repro check, a full dependency resolution, and Windows-path assumptions in the optional equivalence tests (they skip when the raw FF++/Celeb-DF folders or the LAN package are absent) are not exercised elsewhere.
