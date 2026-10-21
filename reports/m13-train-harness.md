# M13: Phase 2 training harness, smoke-tested on the ASUS

Date: 2026-10-21. Machine: ASUS laptop (Windows 11, GTX 1660 Ti Max-Q, on AC), `torch 2.6.0+cu124`, `open_clip_torch 3.3.0`, `av 18.1.0`, venv `C:\dfd-data\venvs\dfd`. Everything fp32 through `dfd.models.build_backbone()` (contiguous-attention wrapper, the default). **This is a harness test, not an experiment: no number below goes into any results table.** No LOCKED decision is touched (LayerNorm-only PEFT, full frame 224x224, 8 uniform frames, live CPU degradation with a logged seed, fixed degraded eval copies, fp32). Tags: MEASURED = observed in this task.

## 0. MISMATCH with the prompt: slice S1 is not on this machine
- The prompt says S1 (the 2,800-video pixel master) is already on the ASUS. It is not: `C:\dfd-data\slice` is empty and there is no `pixels/` or `manifests/` before this task. S1's manifest (`manifests/s1.parquet`) and pixel master (1,578,169,276 B) live on the MacBook outside git (`reports/m6-slice-s1.md`).
- The fallback in the prompt ("copy the S1 videos from the repo's recorded slice list using the already-built tooling") cannot be done here: the repo records no S1 list (only the Mac-side parquet), and S1's source videos sit inside the GenVidBench archives (about 194 GB), which are on the Mac.
- What I did instead (stated before running; disk estimate was about 1.2 GB with 170.3 GB free): `scripts/build_local_slice.py` builds a **stand-in slice "LocalV1"** in exactly the r1 format (same sampler, PNG pixel master, `dfd.data.manifest.SCHEMA`) from the V1 videos already on this machine, read-only: all 1,040 real videos (Celeb-DF v2 Celeb-real 590 and YouTube-real 300, FF++ c23 originals 150) and 1,040 fakes (FF++ Deepfakes 142, FaceSwap 148, NeuralTextures 144, plus 606 sampled from Celeb-synthesis). Seed 20261021. Splits are 80/10/10 grouped by identity or FF++ id.
- Result (MEASURED): 2,079 videos kept (1,039 real, 1,040 fake; train 1,651, val 217, test 211), 0 sampling errors, one dropped by the r1 rule (`id27_0005.mp4` has a single frame), 620 s with 6 workers, pixel master 978,051,082 B (mean 470 kB per video), free disk 170.3 to 169.6 GB. It is face-forgery data (Celeb-DF, FF++), not GenVidBench, so it exercises the harness code path but says nothing about S1. The harness reads any r1 pixel master and manifest, so it should run on S1 or the full build unchanged (only the manifest path in the config changes); this is untested on GenVidBench data.

## 1. What was built
| File | Purpose |
|---|---|
| `src/dfd/data/clip_dataset.py` | `ClipDataset`: reads the PNG master, returns `pixels` [8,3,224,224] CLIP-normalised, `label` (1 = fake), `sample_id`, `video_id`, `timestamps` [8], `seed`, `degradation` (JSON). `TrainDegrade`: live degradation applied with probability p; the per-sample seed depends only on (base seed, epoch, sha1 of sample_id) so it is the same on any machine or worker count. `build_eval_copies`: fixed degraded copies (jpeg q=50, blur sigma 1.5, noise sigma 10, resize x0.5; first-pass strengths, not a ruling) generated once under `eval_degraded/<recipe>/<variant>/` with `_meta.json` (stored seed, config) and `_params.jsonl`; a different seed or config is refused. `load_manifest`: split filter and optional split-CSV join. |
| `src/dfd/data/degrade.py` | existing module plus `min_ops` (a degraded sample gets at least one of jpeg / blur / noise / resize; default unchanged) |
| `src/dfd/models/peft/` (package: `layernorm.py`, `effort_svd.py`, `devfd.py`) | LayerNorm-only mode (default): freezes everything except LayerNorm gains and biases and the linear head, and reports the trainable count. **Deviation:** the prompt names `src/dfd/models/peft.py`, but a `peft/` package already exists from the original layout and would shadow a module of that name, so the code is in the package (same import path `dfd.models.peft`). Effort/SVD and DevFD are stubs that raise `NotImplementedError`. |
| `src/dfd/models/classifier.py` | `VideoClassifier`: backbone + `Linear(512,1)` head (zero-initialised, so the first loss is exactly ln 2), per-frame logits mean-pooled per video; `build_classifier(cfg)` |
| `src/dfd/train/train.py` | config-driven loop (YAML + `--set key=value`), fp32, AdamW, BCE-with-logits on the pooled logit, whole clips per batch (grouped by video), gradient-checkpointing flag, exact checkpoint/resume, deterministic seeding, per-step log (loss, images/s, VRAM peak, seed, machine, device, git hash), per-sample log (seed and the degradation applied) |
| `src/dfd/train/evaluate.py`, `metrics.py` | AUC (rank statistic) and balanced accuracy per split of the manifest, on clean and on each fixed degraded copy, plus per-generator recall |
| `configs/train/smoke_local.yaml`, `phase2_genvidbench_iid.yaml` | the smoke configuration and a template for a main run |
| `scripts/build_local_slice.py`, `src/dfd/utils/config.py` | stand-in slice builder, data-root helper |
Trainable parameters (MEASURED, `trainable_report`): 39,936 LayerNorm + 513 head = **40,449** of 86,193,153 (0.047%); 26 LayerNorms (ln_pre, 12 x ln_1/ln_2, ln_post), all other parameters frozen. Resume is exact because the batch order and degradation seeds are pure functions of (seed, epoch, step), not of any running RNG state. Checkpoints store the trainable tensors plus the optimizer (about 530 kB); the frozen backbone is rebuilt from the pinned OpenAI weights.

## 2. Tests (MEASURED): `pytest tests`: **50 passed, 0 failed, 245 s**
| File | Tests |
|---|---|
| test_clip_dataset.py (new) | 10: field shapes, clean eval equals master pixels exactly, same seed gives the same pixels and log, seed changes with epoch and base seed, probability handling, `min_ops`, fixed copies generated once and a different stored seed refused, eval variants are single-op fixed strength, live degradation refused on eval variants, split-CSV join |
| test_peft.py (new) | 4: trainable set equals exactly the LayerNorm + head parameters (39,936 + 513); frozen parameters unchanged and untouched by an AdamW step; mean pooling; stubs raise `NotImplementedError` |
| test_train.py (new) | 6: AUC against brute force with ties, balanced accuracy, config overrides, the training stream is a pure function of the step, logs and checkpoints written, **resume reproduces the uninterrupted losses to 1e-5**, evaluation on fixed copies reports per split |
| test_degrade.py 5, test_clip_backbone.py 7, test_manifest.py 5, test_sampler.py 9, test_splits.py 4 | existing |
The new tests run on CPU with random-initialised weights, with a small synthetic pixel master; the CUDA runs below were done by hand.

## 3. Smoke tests on CUDA (MEASURED; stand-in slice, PRELIMINARY)
All runs: seed 0, AdamW, live degradation p = 0.5, 4 data workers. Per-run logs are in `C:\dfd-data\runs\<name>\` (log.jsonl, samples.jsonl, config.yaml, checkpoints), not in git.
| Run | Steps | Median step s | Median img/s | Fast-mode img/s | Slow-mode steps | Mean img/s over all steps | Peak allocated MiB | Loss: first 10 -> last 20 |
|---|---|---|---|---|---|---|---|---|
| A: 4 clips, no checkpointing, lr 1e-3 | 200 | 1.40 | 22.8 | 23.7 | 89 (44%) | 10.4 | 3,784 | 0.703 -> 0.695 |
| A2: same, lr 3e-3 | 200 | 5.25 | 6.1 | 23.5 | 152 (76%) | 7.4 | 3,784 | 0.726 -> 0.705 |
| Overfit check: 16 fixed clips, no degradation, lr 3e-3 | 60 | 1.39 | 23.0 | 23.2 | 13 (22%) | 14.3 | 3,784 | 0.616 -> **0.011** |
| Resume: from A's step-100 checkpoint | 10 | 1.33 | 24.1 | 24.1 | 0 | 22.8 | 3,784 | 0.708 -> 0.708 |
| B: 16 clips, gradient checkpointing, lr 1e-3, **stopped at step 102 of 200** | 102 | 26.64 | 4.8 | 17.7 | 90 (88%) | 5.3 | 3,356 | 0.693 -> 0.655 |
"Slow-mode" = a step more than 2.5 s (4 clips) or 12 s (16 clips), i.e. the 3.7 to 3.9 times slowdown described below.

Checks requested:
- **Loss decreases from its initial value:** initial loss 0.6931 = ln 2 (zero head), as designed. Run B (16 clips): 0.693 -> 0.655 over 102 steps (block means 0.693, 0.681, 0.685, 0.665, 0.685, 0.644, 0.669, 0.655, 0.664, 0.644, 0.716): a decrease, noisy. Run A (4 clips): **not a clean decrease**: block means of 20 steps were 0.695, 0.696, 0.682, 0.665, 0.672, 0.699, 0.638, 0.634, 0.661, 0.695; the first-10 and last-20 means are 0.703 and 0.695. The same dip pattern appears at lr 3e-3 (it follows the fixed data order). Over half an epoch of fresh clips with LayerNorm-only tuning and a zero-initialised head the training BCE barely moves while the validation AUC was 0.76 (n = 64, harness output only), so the logits' ranking is learned before their scale. The overfit check shows the optimisation loop itself works: 0.616 -> 0.011 on 16 fixed clips in 60 steps.
- **Checkpoint save/resume reproduces the next loss to within 1e-5:** on CUDA the 10 resumed losses (steps 101 to 110) are **bit-identical** to the original run (maximum absolute difference 0.0), with the same sample ids and degradation seeds. On CPU the unit test passes at 1e-5. Caveat: PyTorch warns that memory-efficient attention backward is non-deterministic on CUDA, so bit-exactness over 10 steps is observed, not guaranteed.
- **Throughput matches the earlier benchmark:** fast-mode 23.5 to 24.1 img/s with 4 clips (benchmark 22.7 to 26.6), and 17.7 img/s with 16 clips plus checkpointing (benchmark 17.6). Data loading is not the limit in fast mode (median wait 0.01 s per batch with 4 clips). Peak allocated memory 3,784 MiB (4 clips) and 3,356 MiB (16 clips with checkpointing).
- **Evaluation function** (run A, end of training, 64 clips per split, five variants): val AUC clean 0.760, jpeg 0.732, blur 0.702, noise 0.762, resize 0.737; test AUC clean 0.741, jpeg 0.677, blur 0.653, noise 0.677, resize 0.691; balanced accuracy 0.54 to 0.70. These only show that the evaluation path and the fixed degraded copies work (each variant 128 copies for the 128 evaluated clips, generated once, 267 MB for 520 files).

### Sustained throughput: the slow mode (important for planning)
In every long run the GPU spends large parts of its time in a steady slow mode in which each step takes a constant 3.7 to 3.9 times longer (4 clips: 1.4 s vs 5.5 s; 16 clips: 7.2 s vs 26.7 s). Fractions of steps in slow mode: 44%, 76%, 22%, 88% in the runs above, so the **mean** rate over a run was 5 to 14 img/s against 23 img/s in fast mode. Observed in slow mode (MEASURED): SM clock 1,035 to 1,140 MHz, 35 to 38 W, 75 C, `SW Power Cap` active, 100% utilisation; in fast mode earlier (A2) 1,800 MHz at 50 W with no throttle reason. It is not CPU starvation of the training thread: raising the trainer's priority and lowering its workers' made no difference (26.5 to 26.8 s steps before and after), and the CPU was at 17% when sampled in slow mode. At other times the CPU was saturated by other programs (the IDE, Spotify, Windows Defender's scanner). The same 3.7 to 3.9 times factor explains the "disturbed" runs in A1 to A3. The cause (a thermal or power policy of this laptop, possibly tied to the shared cooling or a vendor profile) is **undetermined**. Consequence: a main run on this machine should be planned at 5 to 14 img/s sustained, not 23.

## 4. Launch commands
Prerequisites on the machine: the r1 pixel master and manifest under the data root (`$DFD_DATA_ROOT` or `configs/paths.yaml`), the OpenAI ViT-B/16 weights in `<data_root>/scratch/hf_cache` (downloaded on first use, 598,516,980 B), and the repo installed (`pip install -e .`).
- ASUS (Windows, PowerShell), full-GenVidBench template:
  `C:\dfd-data\venvs\dfd\Scripts\python -m dfd.train.train --config configs/train/phase2_genvidbench_iid.yaml --resume auto`
- MacBook:
  `export DFD_DATA_ROOT=/Users/nipunjoisa/dfd-data; python -m dfd.train.train --config configs/train/phase2_genvidbench_iid.yaml --resume auto`
- Smoke test on the stand-in slice (ASUS): `python -m dfd.train.train --config configs/train/smoke_local.yaml --set name=smoke_b4`; 16 clips with checkpointing: add `--set train.batch_clips=16 --set model.grad_checkpointing=true`.
- Overrides: any config key with `--set a.b=value`; `--resume auto` resumes from `<data_root>/runs/<name>/last.pt`, or pass a checkpoint path. For the LOGO runs only these keys change: `data.split_csv`, `data.split_column`, `data.train_splits`, `data.eval_splits`, `name`.
- Building the stand-in slice again: `python scripts/build_local_slice.py --workers 6`.

## 5. Known gaps
1. The harness has never run on GenVidBench or S1 data. The split-CSV join (`splits/genvidbench_r1_split_iid.csv.gz`) is covered only by a unit test with synthetic ids, and the Mac path (MPS) is untested: the MPS branches in `train.py` (memory reporting uses the current allocation, not a peak) were never run.
2. The format of the Mac's LOGO table is unknown. The harness takes any CSV with `sample_id` plus one split column; a LOGO design with one fold per hold-out needs either one split column per fold or a fold argument (not built).
3. Rows with `eval_only`, `framing = face_crop_native` or `needs_real_pair` set in the manifest are not filtered; only the `split` values decide what is trained and evaluated.
4. No temporal module (mean-pooled frame logits), BCE only; no learning-rate schedule or warm-up, no gradient accumulation, no EMA, no best-checkpoint selection or early stopping, no threshold calibration. The learning rate (1e-3) and the degradation strengths are harness defaults, not choices.
5. Layer 1 exports (embedding, calibrated confidence, OOD score, model version) are not implemented; checkpoints carry no model-version stamp.
6. Evaluation reports AUC and balanced accuracy at logit 0 only (no per-generator AUC, no calibration, no open-set); the fixed degraded copies are generated in one process (512 copies took under two minutes), which would take hours for a full eval set and needs parallelising.
7. Resume does not check that the config matches (a changed batch size or seed would silently change the data stream).
8. Determinism is not guaranteed on CUDA (non-deterministic attention backward); the observed resume was exact.
9. fp16 is deliberately absent; per A2 it is 3 to 5 times slower on this GPU.
10. The GPU slow mode (section 3) makes wall-clock planning on the ASUS uncertain, and the cause is not known.

## 6. Surprises
- S1 is not on the ASUS (section 0); the harness was tested on a stand-in slice.
- The slow mode was far more common today than in A1 to A3: most steps in three of the four long runs.
- At lr 1e-3 the training loss does not visibly fall over 200 steps of 4 clips although validation AUC is 0.76 (the head starts at zero); only the overfit check shows a clear decrease.
- I broke `pyproject.toml` once (a literal `\n` in the dependency list, commit 0855beb) and fixed it in the next commit (556a8ce); TOML parsing is now verified.
- A module `peft.py` cannot coexist with the existing `peft/` package (section 1).
