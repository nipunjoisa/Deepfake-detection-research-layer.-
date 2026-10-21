# M14: first Layer 1 baseline (Claim A baseline): LayerNorm-only CLIP ViT-B/16 with pre-registered hold-outs

Date: 2026-10-21/22. Machine: MacBook (Apple M5, MPS, fp32), on AC power, lid open, under `caffeinate -i -s`; every heavy step through `scripts/heavy_guard.sh`. **Every number is PRELIMINARY: single seed (0), GenVidBench only, no face data.** No LOCKED decision changed (LayerNorm-only PEFT, full frame 224x224, 8 uniform frames, live degradation, fp32). Run data (not in git): `$DFD_DATA_ROOT/runs/p20_A_pika/`, `runs/p20_B_svd/` (log.jsonl, samples.jsonl, plan.json, val_*.json, best.pt, eval_p20.json, preds/).

## 0. Harness fixes (step 0)
`pytest tests` on the Mac: 50 of 50 passed before changes; **70 pass after** (58 harness + 12 split-file tests). Added: (a) `filter_rows` (eval_only and exclusions.csv removed everywhere; videos with a constant frame removed from training only); (b) per-group learning rates with linear warmup and cosine decay (`dfd.train.schedule.lr_factor`, a pure function of the step); (c) role split files keyed by `video_id`; (d) `dfd.train.sampling.BalancedStream`: every 8-clip batch has 4 real + 4 fake clips, fakes drawn uniformly over the training generators (verified in the logs: 4 fakes in all 5,000 training batches); (e) `dfd.train.metadata_ref`: a metadata-only gradient-boosted-trees AUC in every evaluation output. Also: fixed validation subsets and best-by-val checkpointing, `max_steps: auto` from a time budget (`plan.json`), a uint8 fast evaluation path, and `scripts/train_with_retries.sh` (auto-resume, up to 3 retries). An MPS smoke test on GenVidBench passed before the runs. **Resume is bit-exact on MPS**: steps re-run after two manual restarts reproduced the original losses to 6 decimals (steps 251-253, 501-508).

## 1. N2-eval copies (step 1)
Definition: `ffmpeg -an -vf "fps=24,scale=<short side 256, aspect kept, even>" -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p`, then the unchanged r1 sampler and PNG master. Stated before the build: about 10,500 videos, about 5.5 GB. Built: **10,779 of 10,780** unique videos (Pika 3,000; SVD 3,000; all 2,027 test-split Vript and 1,341 test-split HD-VG reals; a balanced 3,000-video random-test subsample "sub3k": 750 Vript + 750 HD-VG + 187/188 per fake generator), 30 min wall (6 workers, `nice`), 7,921 re-encode worker-seconds, **5.98 GB** in `$DFD_DATA_ROOT/pixels_n2eval/` with `manifests/n2eval.parquet` (re-encoded metadata in the main columns, `orig_*` for the original). One failure: `vript/-B8i0nuIiH0-Scene-010` (all 8 sampled frames constant after the re-encode). The original-r1 pixels of exactly the same videos are the paired comparison.

## 2. Split files (step 2; `splits/p20/`, README there)
| file | train (role) | val | test_seen | hold-out (`in_test_holdout`) | leak-free subset (`holdout_clean`) |
|---|---|---|---|---|---|
| holdout_pika | 102,366 (390 blank-frame -> excluded_blank) | 12,834 | 12,867 | 13,484 Pika fakes + 2,027 test Vript reals | 1,348 + 2,027 |
| holdout_svd | 102,453 (390 -> excluded_blank) | 12,847 | 12,882 | 13,369 SVD fakes + 1,341 test HD-VG reals | 1,333 + 1,341 |
| holdout_pair1 / pair2 | Pair2 / Pair1 train only | | | Pair1 / Pair2 test split | all |
Tests: no hold-out video in train or val; no split group crosses train/val/test_seen. The hold-out sets were never used for model selection, early stopping or tuning (validation = the fixed seen-val subset only). Caveat: Pika (SVD) fakes from train/val groups share their VidProM prompt (HD-VG pair_id) with clips that stay in training, hence the `holdout_clean` rows.

## 3. Training (steps 3-4)
Config `configs/train/p20_holdout.yaml`: LayerNorm-only PEFT + linear head (40,449 trainable of 86,193,153), fp32, MPS, 8 clips (64 images) per step, no gradient checkpointing (memory: 371 MiB current allocation after the step, as reported by MPS), AdamW (LayerNorm lr 1e-4, head lr 1e-3, weight decay 0.01), 300 warmup steps then cosine to 0, live degradation p = 0.5 (at least one op), seed 0, balanced batches, fixed seen-val subset of 3,000 clips (clean) every 500 steps plus the 4 fixed degraded variants on a fixed 500-clip part of it, checkpoint every 250 steps, best by clean seen-val AUC.

**Step counts (exact, and why):**
| | Run A: Pika held out | Run B: SVD held out |
|---|---|---|
| budget | 3.5 h (time_budget_s 12,300 s) | 2.5 h (8,700 s) |
| throughput, first 100 steps | 22.9 img/s (median; the N2-eval build was running concurrently) | 26.6 img/s |
| median step, whole run | 2.43 s (26.4 img/s) | 2.41 s (26.6 img/s) |
| validation cost | 898 s at step 500 (slow path), then 661-669 s | 660-662 s |
| **total steps** | **3,000** | **2,000** |
| why | budget = steps x 2.6 s + (steps / 500) x 600-670 s; 3,000 fits (about 3,236 before rounding down to an evaluation step). The prompt's "about 6,000" does not fit: 6,000 x 2.43 s alone is 4.05 h | same rule: about 2,290 -> 2,000 |
| wall time | 18:49 to 22:11 (3 h 22 min, including two manual restarts, D26) | 22:12 to 00:19 (2 h 07 min) |
| best checkpoint | step 3,000 (val AUC 0.980) | step 2,000 (val AUC 0.987) |
The first automatic plan for Run A gave 2,000 steps because its eval-speed probe ran during the N2 build; I stopped the run inside the warmup (step ~260, where the learning rate does not depend on the total), re-planned to 3,000 and resumed; I stopped it again after step 500 to switch validation to the fast uint8 path (898 s -> 669 s). Both resumes were bit-exact.

**Validation curves (fixed seen-val subset; clean n = 3,000, degraded n = 500; metadata-only reference 1.000 at every point):**
| step | A clean | A jpeg / blur / noise / resize | B clean | B jpeg / blur / noise / resize |
|---|---|---|---|---|
| 500 | 0.933 | 0.842 / 0.848 / 0.861 / 0.878 | 0.973 | 0.897 / 0.904 / 0.913 / 0.941 |
| 1,000 | 0.960 | 0.845 / 0.869 / 0.868 / 0.915 | 0.984 | 0.904 / 0.923 / 0.917 / 0.960 |
| 1,500 | 0.974 | 0.854 / 0.880 / 0.871 / 0.931 | 0.986 | 0.906 / 0.926 / 0.919 / 0.963 |
| 2,000 | 0.979 | 0.857 / 0.892 / 0.877 / 0.943 | 0.987 | 0.907 / 0.928 / 0.920 / 0.965 |
| 2,500 | 0.980 | 0.858 / 0.893 / 0.878 / 0.945 | | |
| 3,000 | 0.980 | 0.858 / 0.894 / 0.878 / 0.946 | | |
Training loss (250-step means): A 0.645 -> 0.499 -> 0.418 -> ... -> 0.311 to 0.341 (steps 2,001-3,000); B 0.626 -> 0.412 -> 0.321 -> ... -> 0.262 to 0.277.

## 4. Evaluation of the best checkpoints (step 5; `scripts/eval_p20.py`)
AUC and balanced accuracy (threshold logit 0) with bootstrap 95% CIs (1,000 resamples, seed 0). "Metadata-only" = 5-fold CV gradient-boosted trees on the set's own metadata (fps, height, width, duration, bitrate, codec; for N2 sets the re-encoded files' metadata). "Frozen floor" = the frozen-CLIP linear probe from reports/m12-logo-floor.md for the same hold-out against same-pair test reals (equivalent to the `holdout_clean` set). Scoring ran at 71 to 80 img/s; each evaluation took 1 h 17 to 1 h 20 min.

**Run A: Pika held out**
| set | n (fake / real) | AUC [95% CI] | bal. acc. [95% CI] | metadata-only AUC | frozen floor |
|---|---|---|---|---|---|
| (a) random test split, full | 10,847 / 3,368 | 0.981 [0.979, 0.983] | 0.925 [0.920, 0.930] | 1.000 | 0.956 (m12 (a)) |
| (b) test_seen | 9,499 / 3,368 | 0.978 [0.976, 0.981] | 0.920 [0.915, 0.925] | 1.000 | |
| (c) hold-out, original r1 | 13,484 / 2,027 | **1.000** [0.999, 1.000] | 0.983 [0.979, 0.987] | 1.000 | 0.996 |
| (c) hold-out, leak-free subset | 1,348 / 2,027 | 1.000 [0.999, 1.000] | 0.983 [0.979, 0.987] | 1.000 | 0.996 |
| (c) hold-out N2-eval set, original r1 pixels | 3,000 / 2,026 | 1.000 [0.999, 1.000] | 0.983 [0.979, 0.987] | 1.000 | |
| (c) **same videos, N2-eval pixels** | 3,000 / 2,026 | **0.974** [0.970, 0.978] | 0.916 [0.909, 0.924] | 1.000 | |
| sub3k, original r1 | 1,500 / 1,499 | 0.976 [0.972, 0.980] | 0.916 [0.906, 0.926] | 1.000 | |
| **sub3k, N2-eval** | 1,500 / 1,499 | **0.841** [0.826, 0.856] | 0.792 [0.779, 0.806] | 0.999 | |

**Run B: SVD held out**
| set | n (fake / real) | AUC [95% CI] | bal. acc. [95% CI] | metadata-only AUC | frozen floor |
|---|---|---|---|---|---|
| (a) random test split, full (includes the held-out SVD test clips) | 10,847 / 3,368 | 0.946 [0.943, 0.950] | 0.889 [0.884, 0.893] | 1.000 | 0.956 |
| (b) test_seen | 9,514 / 3,368 | 0.988 [0.987, 0.989] | 0.940 [0.936, 0.945] | 1.000 | |
| (c) hold-out, original r1 | 13,369 / 1,341 | **0.549** [0.534, 0.566] | 0.506 [0.498, 0.513] | 1.000 | **0.645** |
| (c) hold-out, leak-free subset | 1,333 / 1,341 | 0.542 [0.520, 0.564] | 0.504 [0.494, 0.514] | 1.000 | 0.645 |
| (c) hold-out N2-eval set, original r1 pixels | 3,000 / 1,341 | 0.550 [0.531, 0.569] | 0.508 [0.499, 0.517] | 1.000 | |
| (c) **same videos, N2-eval pixels** | 3,000 / 1,341 | **0.382** [0.365, 0.401] | 0.492 [0.484, 0.500] | 1.000 | |
| sub3k, original r1 | 1,500 / 1,499 | 0.939 [0.931, 0.947] | 0.885 [0.874, 0.896] | 1.000 | |
| **sub3k, N2-eval** | 1,500 / 1,499 | **0.843** [0.829, 0.859] | 0.789 [0.776, 0.803] | 0.999 | |

**(d) Open world (6.7m, eval-only; never trained or validated on).** Threshold = the logit giving 95% real TPR on the fixed seen-val subset (achieved 0.949 in both runs); false-positive rate on test-split Vript reals at that threshold: A 2.5%, B 2.2%.
| generator (n) | A: detection rate | A: AUC vs test Vript | B: detection rate | B: AUC vs test Vript |
|---|---|---|---|---|
| Sora (51, all) | 0.706 | 0.956 | 0.725 | 0.954 |
| Kling (269, all) | 0.613 | 0.917 | 0.569 | 0.927 |
| OpenSora (2,000 of 13,800, seeded) | 0.813 | 0.975 | 0.779 | 0.972 |
Logit quantiles (10/50/90%): A: Sora -1.71 / 2.09 / 3.86, Kling -2.77 / 1.21 / 3.22, OpenSora -0.76 / 2.61 / 4.43, test Vript -4.50 / -3.48 / -1.48. B: Sora -2.21 / 2.12 / 4.36, Kling -2.88 / 0.89 / 3.39, OpenSora -1.37 / 2.51 / 4.50, test Vript -5.05 / -3.93 / -1.99.

**(e) Robustness (fixed degraded copies of a fixed balanced 500-video random-test subsample; 250 / 250)**
| variant | A AUC [95% CI] | B AUC [95% CI] |
|---|---|---|
| clean | 0.984 [0.975, 0.991] | 0.953 [0.933, 0.970] |
| jpeg q50 | 0.860 [0.827, 0.892] | 0.862 [0.830, 0.894] |
| blur sigma 1.5 | 0.890 [0.860, 0.919] | 0.889 [0.859, 0.918] |
| noise sigma 10 | 0.864 [0.829, 0.897] | 0.867 [0.834, 0.899] |
| resize x0.5 | 0.937 [0.915, 0.956] | 0.921 [0.894, 0.946] |

**(f) Blank-frame videos** (all real; 56 in the random test split, 29 / 27 in the hold-out sets): without them, A random test 0.981 (unchanged), A hold-out 1.000 (unchanged); B random test 0.947 (from 0.946), B hold-out 0.552 (from 0.549). No effect beyond the third decimal.

## 5. Reading
- **Seen distribution:** both runs reach 0.978 to 0.988 AUC on test_seen, above the frozen floor of the random split (0.956). Light-touch PEFT learns the seen generators well.
- **Pika hold-out is trivial (1.000):** the frozen floor was already 0.996, and Pika's metadata AUC is 1.000 here. This hold-out does not test generalisation; it confirms m12's warning.
- **SVD hold-out fails (0.549, leak-free 0.542), below the frozen floor (0.645).** Training on the other 7 generators made the unseen SVD clips look *more* real relative to HD-VG reals than a frozen linear probe does. Balanced accuracy is 0.506: almost every SVD fake is called real.
- **Original vs N2-eval gap (what it says about the metadata shortcut):**
  - On the balanced random-test subsample, a common re-encode (24 fps, short side 256, x264 CRF 23) **drops AUC by 0.135 (A) and 0.096 (B)**. A large part of what the model uses on GenVidBench is format (compression history, frame rate, resolution), which the re-encode equalises. The model still reaches 0.84 after it, so content-level signal remains.
  - On the Pika hold-out the drop is 0.026 (1.000 -> 0.974): Pika's separation survives the re-encode.
  - On the SVD hold-out the re-encode inverts the scores (0.550 -> **0.382**): under a shared compression history, SVD fakes now score as more real than HD-VG reals, so what little the model separated on original pixels was format, in the wrong direction once normalised.
  - Caution: metadata-only AUC stays 0.999 to 1.000 even on the N2 sets, because duration and bitrate still differ after re-encoding. N2-eval removes resolution, fps and compression-history differences, not duration.
- **Open world:** 57 to 81% of Sora, Kling and OpenSora clips are detected at 95% real TPR (2.2 to 2.5% false positives on Vript), AUC 0.917 to 0.975 against Vript. These generators were never seen, but they are separated from Vript; the same format caveat applies (no N2 version was evaluated for 6.7m).
- **Robustness:** fixed jpeg, blur and noise cost 0.06 to 0.12 AUC, and resize x0.5 costs 0.03 to 0.05, despite live degradation during training.

## 6. DF40 pairing check (step 6; optional, done)
The ASUS commit with `data/ff_originals_r1_embeddings.npz` (124 FF++ c23 originals, r1 pixels, same frozen backbone) was present. 997 DF40 full-frame fakes have a file name starting with one of the 124 IDs. **0 are confirmed** by the requested rule (cosine > 0.999 on the same frame index for all 8 frames); only one frame of one fake (inswap 572_554, 0.99901) passes 0.999. The rule cannot confirm a manipulated video (the face is changed and FF++ manipulations are often trimmed, so the same index is not the same frame). The file names are nevertheless strong evidence: name-matched mean cosine has median 0.962 (p10 0.801) against 0.514 (p90 0.702) for a random other original. `reports/data/df40_real_pairs.csv` lists all 997 candidates with this evidence and `confirmed = False`; `needs_real_pair` stays True everywhere (a ruling is needed on an acceptable matching rule).

## 7. Limitations
Single seed; GenVidBench only (no face data, no CoCoVideo); two hold-outs, one of them degenerate (Pika); LayerNorm-only PEFT with mean-pooled frame logits (no temporal module); MPS fp32; validation degraded variants on 500 clips; robustness on 500 test clips; open world on a seeded 2,000 of 13,800 OpenSora; the step counts are budget-driven (3,000 and 2,000, not converged schedules chosen on purpose); "frozen floor" numbers come from a different model (frozen backbone + logistic regression on mean embeddings, m12); bootstrap CIs cover test-sample noise only, not seed or training variance.
