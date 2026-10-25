# m31: Run F, a joint multi-source model (Prompt 32 steps 1-3) — ALL NUMBERS PRELIMINARY (single seed)

Code: `configs/train/p32_runF.yaml`, `scripts/build_runf_data.py`, `scripts/eval_xdataset.py`, `scripts/runf_calibration.py`, `scripts/m31_table.py`, `scripts/paired_tests.py`. Raw: `reports/data/m31_xdata.json`, `m31_calibration.json`, `m31_paired.json`, `m31_tables.md`, `eval_{scene,face}_probe_joint3.json`; run dir `runs/p32_F_joint3` (not in git). DF26 was used for evaluation only (never in training, validation, threshold choice or checkpoint selection).

## Setup
- LayerNorm-only CLIP ViT-B/16 + linear head (40,449 trainable), fp32, MPS, seed 0, AdamW (lr 1e-3 LayerNorm and head, weight decay 0.01), cosine schedule, 300 warm-up steps, live degradation p = 0.5, r2 pixels, 8 clips per step = **3 GenVidBench S-N2 + 3 CoCoVideo + 2 face** (fixed slots; within each source a slot is real or fake with probability 0.5 and fakes are drawn uniformly over that source's training generators or methods, so class and generator balance hold in expectation, as in Run E).
- Training pool 62,131 clips after removing 79 blank-frame videos. Removed from training and validation: Mora (GenVidBench), every Jimeng video and the reals of its folder (CoCoVideo; the 45 duplicated stock clips stay in one group), simswap and the 30 unverified DF40 fakes (face; face split by original id). 7 GenVidBench generators, 12 CoCoVideo generators, 9 face methods.
- Validation every 1,000 steps on fixed seeded subsets: 800 GenVidBench, 800 CoCoVideo, and **241 face clips (MISMATCH with the 800 asked: the face val pool has only 241, all used)**; clean only (no degraded validation, to fit the time). Best checkpoint = mean of the three AUCs: step 6000 (0.816 = scene 0.929, CoCoVideo 0.819, face 0.700), still rising at the end (5000: 0.814), so the run is probably not converged.
- **Step count 6,000 (planner: 5.5 h budget incl. validation, projected 17,911 s). Wall time 5 h 01 min (06:04 to 11:05, 18,037 s), one attempt, no retries.** Median step 2.52 s; six validations of about 460 s each. Evaluation took 2 h 35 min (above the 1.5 h estimate: it includes the GenVidBench open-world and robustness sets and fixed degraded face copies).
- **Seen vs zero-shot for Run F** (this differs from Runs C2/E): CoCoVideo test and the Vivago rows are on generators Run F trained on (Vivago is labelled exploratory and is NOT held out for F; its test-split-only row is the cleaner one). **Jimeng is the only held-out CoCoVideo generator.** DF26 is zero-shot for everything; Mora and simswap are held out for everything.
- Baseline "frozen probe, joint3 pool" = frozen mean-pooled CLIP, logistic probe on F's training pool (GenVidBench train without Mora + CoCoVideo train without Jimeng + face train). Metadata-only AUC = 5-fold CV boosted trees on width, height, duration, bitrate of the set's own files (r2: re-encoded). Cells: AUC [95% bootstrap CI, 1,000 resamples, seed 0; clustered by FF++ original id on the face sets]. Duration-stratified AUC exists only for sets where one 4-to-6 s bin has ≥200 reals and ≥200 fakes; there it equals the plain AUC within 0.01 (CoCoVideo test 0.798 vs 0.804, Jimeng 0.772 vs 0.771, DF26 pooled sets within 0.01); the four closed DF26 generators and Vivago-test have no qualifying bin (<200 per class). DF26 per-generator CIs are wide (±0.04 to 0.05).

# Side-by-side tables (Run C2, Run E, Run F, probes)

## r2 pixels

### GenVidBench (seen distribution for all three; Mora held out for all three)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| test_seen | 0.917 [0.91, 0.92] | 0.909 [0.90, 0.92] | 0.921 [0.91, 0.93] | 0.897 [0.89, 0.90] | 1.000 | 3586 / 3367 |
| Mora hold-out | 0.969 [0.96, 0.97] | 0.944 [0.94, 0.95] | 0.931 [0.92, 0.94] | 0.852 [0.84, 0.86] | 0.998 | 4000 / 1341 |
| balanced 3,000 | 0.917 [0.91, 0.93] | 0.907 [0.90, 0.92] | 0.916 [0.91, 0.93] | 0.889 [0.88, 0.90] | 0.999 | 1500 / 1499 |

### CoCoVideo-26K (Run F trained on 12 of its 13 generators: only the Jimeng row is zero-shot for F)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| test split (F: seen distribution) | 0.539 [0.52, 0.56] | 0.529 [0.51, 0.55] | 0.804 [0.79, 0.82] | 0.722 [0.70, 0.74] | 0.952 | 1303 / 1268 |
| Jimeng hold-out (primary; held out for F) | 0.590 [0.57, 0.61] | 0.566 [0.54, 0.59] | 0.771 [0.75, 0.79] | 0.662 [0.64, 0.69] | 0.530 | 1000 / 975 |
| Vivago, all videos (exploratory; SEEN by F) | 0.565 [0.54, 0.59] | 0.556 [0.53, 0.58] | 0.691 [0.67, 0.71] | 0.619 [0.60, 0.64] | 0.995 | 1000 / 1000 |
| Vivago, test split only (exploratory; SEEN by F) | 0.551 [0.47, 0.63] | 0.521 [0.44, 0.60] | 0.667 [0.59, 0.74] | 0.594 [0.50, 0.67] | 0.972 | 103 / 103 |

### DF26 open-weight generators (zero-shot for all; each vs the 271 DF26 reals)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.507 [0.45, 0.55] | 0.442 [0.39, 0.49] | 0.460 [0.42, 0.51] | 0.508 [0.46, 0.55] | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.739 [0.70, 0.78] | 0.772 [0.74, 0.81] | 0.769 [0.73, 0.81] | 0.632 [0.59, 0.68] | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.534 [0.49, 0.58] | 0.528 [0.48, 0.58] | 0.648 [0.60, 0.69] | 0.627 [0.58, 0.67] | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.394 [0.35, 0.44] | 0.386 [0.34, 0.43] | 0.428 [0.38, 0.48] | 0.519 [0.47, 0.57] | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.583 [0.53, 0.63] | 0.570 [0.52, 0.62] | 0.716 [0.68, 0.76] | 0.634 [0.59, 0.68] | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.619 [0.57, 0.66] | 0.649 [0.60, 0.70] | 0.691 [0.65, 0.73] | 0.593 [0.54, 0.64] | 1.000 | 271 / 271 |
| all 6 pooled | 0.563 [0.53, 0.60] | 0.558 [0.52, 0.60] | 0.619 [0.59, 0.65] | 0.585 [0.55, 0.62] | 1.000 | 1626 / 271 |

### DF26 closed-source generators (evaluation only)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| Grok_Imagine | 0.720 [0.67, 0.77] | 0.519 [0.47, 0.57] | 0.468 [0.42, 0.52] | 0.254 [0.21, 0.30] | 1.000 | 199 / 271 |
| Kling_3.0 | 0.665 [0.61, 0.71] | 0.476 [0.42, 0.53] | 0.290 [0.24, 0.34] | 0.281 [0.24, 0.33] | 1.000 | 198 / 271 |
| Veo_3.1 | 0.702 [0.65, 0.75] | 0.555 [0.50, 0.61] | 0.543 [0.49, 0.60] | 0.340 [0.30, 0.39] | 0.984 | 200 / 271 |
| Wan_2.6 | 0.637 [0.58, 0.69] | 0.581 [0.53, 0.63] | 0.745 [0.70, 0.79] | 0.645 [0.59, 0.69] | 0.785 | 197 / 271 |
| all 4 pooled | 0.681 [0.65, 0.71] | 0.533 [0.49, 0.57] | 0.511 [0.47, 0.55] | 0.379 [0.34, 0.42] | 0.936 | 794 / 271 |

### Face side (face_test_seen / simswap hold-out; simswap held out for all three)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| test_seen | 0.548 [0.53, 0.57] | 0.715 [0.67, 0.76] | 0.738 [0.70, 0.78] | 0.586 [0.56, 0.62] | 0.233 | 118 / 140 |
| simswap hold-out | 0.439 [0.42, 0.45] | 0.793 [0.77, 0.82] | 0.751 [0.73, 0.78] | 0.545 [0.53, 0.56] | 0.380 | 275 / 280 |
| all-data secondary | 0.496 [0.48, 0.51] | 0.750 [0.73, 0.77] | 0.735 [0.71, 0.76] | 0.562 [0.55, 0.58] | 0.240 | 494 / 280 |

## r1 pixels

### GenVidBench (seen distribution for all three; Mora held out for all three)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| Mora hold-out | 0.932 [0.93, 0.94] | 0.920 [0.91, 0.93] | 0.837 [0.83, 0.85] | 0.756 [0.74, 0.77] | 1.000 | 4000 / 1341 |
| balanced 3,000 | 0.878 [0.86, 0.89] | 0.872 [0.86, 0.89] | 0.871 [0.86, 0.88] | 0.833 [0.82, 0.85] | 1.000 | 1500 / 1499 |

### CoCoVideo-26K (Run F trained on 12 of its 13 generators: only the Jimeng row is zero-shot for F)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| test split (F: seen distribution) | 0.592 [0.57, 0.61] | 0.590 [0.57, 0.61] | 0.815 [0.80, 0.83] | 0.731 [0.71, 0.75] | 0.998 | 1303 / 1268 |
| Jimeng hold-out (primary; held out for F) | 0.617 [0.59, 0.64] | 0.609 [0.59, 0.63] | 0.783 [0.76, 0.80] | 0.707 [0.68, 0.73] | 0.998 | 1000 / 975 |
| Vivago, all videos (exploratory; SEEN by F) | 0.497 [0.47, 0.52] | 0.514 [0.49, 0.54] | 0.719 [0.70, 0.74] | 0.618 [0.59, 0.64] | 1.000 | 1000 / 1000 |
| Vivago, test split only (exploratory; SEEN by F) | 0.482 [0.40, 0.56] | 0.493 [0.41, 0.57] | 0.697 [0.62, 0.77] | 0.567 [0.48, 0.65] | 1.000 | 103 / 103 |

### DF26 open-weight generators (zero-shot for all; each vs the 271 DF26 reals)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.444 [0.39, 0.49] | 0.448 [0.40, 0.50] | 0.476 [0.43, 0.52] | 0.493 [0.44, 0.54] | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.610 [0.56, 0.66] | 0.781 [0.74, 0.82] | 0.798 [0.76, 0.84] | 0.629 [0.58, 0.67] | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.482 [0.43, 0.53] | 0.523 [0.47, 0.57] | 0.647 [0.60, 0.69] | 0.628 [0.58, 0.67] | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.304 [0.26, 0.35] | 0.368 [0.32, 0.41] | 0.477 [0.43, 0.52] | 0.438 [0.39, 0.49] | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.570 [0.52, 0.62] | 0.606 [0.56, 0.65] | 0.744 [0.70, 0.78] | 0.687 [0.64, 0.73] | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.559 [0.51, 0.61] | 0.639 [0.59, 0.69] | 0.671 [0.62, 0.71] | 0.587 [0.54, 0.63] | 1.000 | 271 / 271 |
| all 6 pooled | 0.495 [0.46, 0.53] | 0.561 [0.53, 0.60] | 0.635 [0.60, 0.67] | 0.577 [0.54, 0.62] | 1.000 | 1626 / 271 |

### DF26 closed-source generators (evaluation only)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| Grok_Imagine | 0.518 [0.46, 0.57] | 0.510 [0.46, 0.56] | 0.505 [0.45, 0.56] | 0.235 [0.20, 0.28] | 1.000 | 199 / 271 |
| Kling_3.0 | 0.436 [0.38, 0.49] | 0.412 [0.36, 0.46] | 0.246 [0.20, 0.29] | 0.146 [0.11, 0.18] | 1.000 | 198 / 271 |
| Veo_3.1 | 0.530 [0.48, 0.58] | 0.530 [0.48, 0.58] | 0.547 [0.49, 0.60] | 0.309 [0.26, 0.36] | 0.993 | 200 / 271 |
| Wan_2.6 | 0.526 [0.47, 0.58] | 0.558 [0.51, 0.61] | 0.748 [0.70, 0.79] | 0.611 [0.56, 0.66] | 0.877 | 197 / 271 |
| all 4 pooled | 0.503 [0.46, 0.54] | 0.502 [0.46, 0.54] | 0.511 [0.47, 0.55] | 0.325 [0.29, 0.36] | 0.969 | 794 / 271 |

### Face side (face_test_seen / simswap hold-out; simswap held out for all three)

| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| test_seen | 0.575 [0.55, 0.60] | 0.748 [0.71, 0.79] | 0.767 [0.73, 0.81] | 0.592 [0.57, 0.62] | 0.796 | 118 / 140 |
| simswap hold-out | 0.475 [0.46, 0.49] | 0.813 [0.79, 0.84] | 0.781 [0.76, 0.80] | 0.554 [0.54, 0.57] | 1.000 | 275 / 280 |
| all-data secondary | 0.522 [0.51, 0.53] | 0.779 [0.76, 0.80] | 0.769 [0.75, 0.79] | 0.569 [0.56, 0.58] | 0.909 | 494 / 280 |

## Thresholds, false-positive rate on reals and ECE (r2)

Thresholds = 95th percentile of the model's logits on the val reals of each dataset (scene 800, coco 800, face 241). FPR = share of an eval set's reals above the threshold (target 5% only on that dataset's own val).

| model | thr scene / coco / face | |
|---|---|---|
| C2 | 0.41 / 4.44 / 0.02 | |
| E | 0.38 / 4.69 / 1.30 | |
| F | 0.71 / 1.40 / 1.32 | |

| set | C2: FPR own-dataset thr / FPR scene thr / ECE | E: FPR own-dataset thr / FPR scene thr / ECE | F: FPR own-dataset thr / FPR scene thr / ECE |
|---|---|---|---|
| scene test_seen r2 (scene) | 0.07 / 0.07 / 0.04 | 0.05 / 0.05 / 0.03 | 0.04 / 0.04 / 0.04 |
| scene Mora hold-out r2 (scene) | 0.03 / 0.03 / 0.12 | 0.04 / 0.04 / 0.13 | 0.03 / 0.03 / 0.14 |
| scene sub3k r2 (scene) | 0.06 / 0.06 / 0.04 | 0.05 / 0.05 / 0.02 | 0.04 / 0.04 / 0.04 |
| face test_seen r2 (face) | 0.14 / 0.01 / 0.15 | 0.03 / 0.16 / 0.09 | 0.04 / 0.12 / 0.08 |
| face simswap hold-out r2 (face) | 0.09 / 0.02 / 0.23 | 0.04 / 0.19 / 0.04 | 0.05 / 0.12 / 0.08 |
| face all-data secondary r2 (face) | 0.09 / 0.02 / 0.32 | 0.04 / 0.19 / 0.11 | 0.05 / 0.12 / 0.12 |
| face overall r2 (face) | 0.09 / 0.02 / 0.57 | 0.04 / 0.16 / 0.25 | 0.04 / 0.11 / 0.26 |
| CoCoVideo test r2 (coco) | 0.08 / 0.46 / 0.27 | 0.06 / 0.52 / 0.30 | 0.08 / 0.14 / 0.04 |
| CoCoVideo Jimeng hold-out r2 (coco) | 0.13 / 0.70 / 0.28 | 0.11 / 0.78 / 0.29 | 0.22 / 0.37 / 0.17 |
| CoCoVideo Vivago (exploratory) r2 (coco) | 0.00 / 0.04 / 0.26 | 0.00 / 0.04 / 0.31 | 0.05 / 0.12 / 0.12 |
| DF26 open-weight pooled r2 (scene (no val set of its own)) | 0.00 / 0.00 / 0.60 | 0.11 / 0.11 / 0.58 | 0.09 / 0.09 / 0.45 |
| DF26 closed-source pooled r2 (scene (no val set of its own)) | 0.00 / 0.00 / 0.45 | 0.11 / 0.11 / 0.51 | 0.09 / 0.09 / 0.42 |

Fake detection rate at the scene threshold, DF26 per generator (r2) is in `reports/data/m31_xdata.json` (`fake_detect_at_thr`, threshold = the scene val threshold of the scene eval json, which is a different 3,000-clip subset than the 800 here).


## Paired comparisons (Run F against Run E and Run C2; 1,000 cluster resamples, seed 0; clip-sampling noise only)

| pair (first − second) | set | n | AUC first | AUC second | Δ AUC [95% CI] | sign flips | verdict |
|---|---|---|---|---|---|---|---|
| F vs E | scene test_seen r2 | 6953 | 0.921 | 0.909 | +0.013 [+0.008, +0.017] | 0.000 | first better |
| F vs E | scene Mora hold-out r2 | 5341 | 0.931 | 0.944 | -0.013 [-0.020, -0.007] | 0.000 | second better |
| F vs E | scene Mora hold-out r1 | 5341 | 0.837 | 0.920 | -0.082 [-0.092, -0.073] | 0.000 | second better |
| F vs E | scene sub3k r2 | 2999 | 0.916 | 0.907 | +0.009 [+0.001, +0.017] | 0.011 | first better |
| F vs E | scene sub3k r1 | 2999 | 0.871 | 0.872 | -0.001 [-0.009, +0.008] | 0.453 | inside noise |
| F vs E | face test_seen r2 | 258 | 0.738 | 0.715 | +0.023 [-0.009, +0.056] | 0.089 | inside noise |
| F vs E | face simswap hold-out r2 | 555 | 0.751 | 0.793 | -0.041 [-0.065, -0.020] | 0.000 | second better |
| F vs E | face all-data secondary r2 | 774 | 0.735 | 0.750 | -0.015 [-0.034, +0.005] | 0.075 | inside noise |
| F vs E | face overall r2 | 8537 | 0.805 | 0.820 | -0.015 [-0.025, -0.006] | 0.001 | second better |
| F vs E | face test_seen r1 | 258 | 0.767 | 0.748 | +0.019 [-0.014, +0.052] | 0.139 | inside noise |
| F vs E | face simswap hold-out r1 | 555 | 0.781 | 0.813 | -0.032 [-0.053, -0.009] | 0.003 | second better |
| F vs E | face all-data secondary r1 | 774 | 0.769 | 0.779 | -0.011 [-0.030, +0.011] | 0.146 | inside noise |
| F vs E | CoCoVideo test r2 | 2571 | 0.804 | 0.529 | +0.275 [+0.263, +0.288] | 0.000 | first better |
| F vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.771 | 0.566 | +0.205 [+0.193, +0.219] | 0.000 | first better |
| F vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.691 | 0.556 | +0.135 [+0.122, +0.149] | 0.000 | first better |
| F vs E | DF26 open-weight pooled r2 | 1897 | 0.619 | 0.558 | +0.061 [+0.031, +0.089] | 0.000 | first better |
| F vs E | DF26 closed-source pooled r2 | 1065 | 0.511 | 0.533 | -0.022 [-0.056, +0.011] | 0.104 | inside noise |
| F vs E | CoCoVideo test r1 | 2571 | 0.815 | 0.590 | +0.225 [+0.212, +0.238] | 0.000 | first better |
| F vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.783 | 0.609 | +0.174 [+0.162, +0.187] | 0.000 | first better |
| F vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.719 | 0.514 | +0.205 [+0.191, +0.220] | 0.000 | first better |
| F vs E | DF26 open-weight pooled r1 | 1897 | 0.635 | 0.561 | +0.074 [+0.048, +0.101] | 0.000 | first better |
| F vs E | DF26 closed-source pooled r1 | 1065 | 0.511 | 0.502 | +0.009 [-0.023, +0.042] | 0.278 | inside noise |
| F vs C2 | scene test_seen r2 | 6953 | 0.921 | 0.917 | +0.005 [-0.000, +0.010] | 0.031 | inside noise |
| F vs C2 | scene Mora hold-out r2 | 5341 | 0.931 | 0.969 | -0.038 [-0.045, -0.032] | 0.000 | second better |
| F vs C2 | scene Mora hold-out r1 | 5341 | 0.837 | 0.932 | -0.094 [-0.105, -0.085] | 0.000 | second better |
| F vs C2 | scene sub3k r2 | 2999 | 0.916 | 0.917 | -0.001 [-0.009, +0.007] | 0.393 | inside noise |
| F vs C2 | scene sub3k r1 | 2999 | 0.871 | 0.878 | -0.006 [-0.016, +0.002] | 0.086 | inside noise |
| F vs C2 | face test_seen r2 | 258 | 0.738 | 0.548 | +0.190 [+0.140, +0.240] | 0.000 | first better |
| F vs C2 | face simswap hold-out r2 | 555 | 0.751 | 0.439 | +0.312 [+0.285, +0.343] | 0.000 | first better |
| F vs C2 | face all-data secondary r2 | 774 | 0.735 | 0.496 | +0.240 [+0.215, +0.267] | 0.000 | first better |
| F vs C2 | face overall r2 | 8537 | 0.805 | 0.509 | +0.296 [+0.283, +0.308] | 0.000 | first better |
| F vs C2 | face test_seen r1 | 258 | 0.767 | 0.575 | +0.192 [+0.142, +0.240] | 0.000 | first better |
| F vs C2 | face simswap hold-out r1 | 555 | 0.781 | 0.475 | +0.306 [+0.282, +0.334] | 0.000 | first better |
| F vs C2 | face all-data secondary r1 | 774 | 0.769 | 0.522 | +0.247 [+0.222, +0.271] | 0.000 | first better |
| F vs C2 | CoCoVideo test r2 | 2571 | 0.804 | 0.539 | +0.265 [+0.252, +0.278] | 0.000 | first better |
| F vs C2 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.771 | 0.590 | +0.181 [+0.168, +0.195] | 0.000 | first better |
| F vs C2 | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.691 | 0.565 | +0.126 [+0.112, +0.142] | 0.000 | first better |
| F vs C2 | DF26 open-weight pooled r2 | 1897 | 0.619 | 0.563 | +0.056 [+0.017, +0.093] | 0.004 | first better |
| F vs C2 | DF26 closed-source pooled r2 | 1065 | 0.511 | 0.681 | -0.170 [-0.209, -0.129] | 0.000 | second better |
| F vs C2 | CoCoVideo test r1 | 2571 | 0.815 | 0.592 | +0.223 [+0.211, +0.236] | 0.000 | first better |
| F vs C2 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.783 | 0.617 | +0.166 [+0.151, +0.180] | 0.000 | first better |
| F vs C2 | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.719 | 0.497 | +0.222 [+0.208, +0.238] | 0.000 | first better |
| F vs C2 | DF26 open-weight pooled r1 | 1897 | 0.635 | 0.495 | +0.141 [+0.101, +0.180] | 0.000 | first better |
| F vs C2 | DF26 closed-source pooled r1 | 1065 | 0.511 | 0.503 | +0.008 [-0.034, +0.051] | 0.341 | inside noise |


## Plain reading
**(i) Does adding CoCoVideo and more generators lift CoCoVideo and DF26?** CoCoVideo: yes, by a lot, and not only because the test split is now in distribution. On the one held-out CoCoVideo generator, Jimeng, Run F gets **0.771 [0.75, 0.79]** (r2; 0.783 r1) against 0.566 for Run E and 0.590 for C2 (Δ +0.205 and +0.181, CIs exclude 0), above its own frozen probe (0.662) and above the floor-table frozen LOGO for Jimeng (0.719, m27); Jimeng's N2 metadata-only AUC is 0.530, so this is not a metadata effect (r1 metadata 0.998). On the CoCoVideo test split F is 0.804 (seen distribution; +0.27 over E). DF26 open-weight: a smaller lift, **0.619 [0.59, 0.65] pooled vs 0.558 (E) and 0.563 (C2)**, Δ +0.061 [+0.031, +0.089] and +0.056 [+0.017, +0.093] (r2; r1 0.635 vs 0.561 and 0.495). Per generator it helps on Wan 2.2 i2v (0.716), LTX i2v (0.648), Wan 2.2 t2v (0.691) and HunyuanVideo t2v (0.769, already 0.77 for E), but HunyuanVideo i2v (0.460) and LTX t2v (0.428) stay at or below chance, and at the scene threshold only 21% of open-weight fakes are flagged. DF26 closed-source: **no lift** (below).
**(ii) Are the closed DF26 generators detected?** Mostly not. Pooled AUC 0.511 [0.47, 0.55] (r2) vs E 0.533 (inside noise) and C2 0.681 (F is worse by 0.170 [0.129, 0.209]). Per generator (r2): **Wan 2.6 0.745 [0.70, 0.79]** (r1 0.748; up from 0.58 / 0.64) is the one clear detection, and it is not the bitrate cue (AUC inside bitrate tertiles 0.70 to 0.79, Spearman(logit, bitrate) 0.05); Veo 3.1 0.543 [0.49, 0.60] (not detected; its duration shortcut is invisible to a per-frame model, m30), Grok 0.468, and **Kling 3.0 0.290 [0.24, 0.34]**: F ranks Kling videos as more real than the real ones. The joint-pool frozen probe is inverted on Grok, Kling, Veo too (0.25, 0.28, 0.34), as in m28. Detection rate at the scene threshold (false-positive rate on reals 0.11): Wan 2.6 36%, Veo 7%, Grok 7%, Kling 4%.
**(iii) Does joint training still cost anything on the face side?** A little, relative to Run E, and a lot relative to face-only. F vs E: face test_seen +0.023 (inside noise), all-data secondary −0.015 (inside noise), simswap hold-out **−0.041 [−0.065, −0.020]** (r2; −0.032 r1), overall −0.015 [−0.025, −0.006]. F vs face-only Run D (m24: simswap hold-out 0.862, overall 0.878): 0.751 and 0.805. So the extra CoCoVideo slots cost about 0.04 on the held-out face method and nothing measurable on seen face methods; the cost of sharing capacity with scene data against D is about 0.1 on the held-out method. On the scene side F pays on held-out GenVidBench: Mora hold-out 0.931 (r2) vs E 0.944 and C2 0.969, and **0.837 on r1 vs 0.920 (E) and 0.932 (C2)** (Δ −0.082 [−0.092, −0.073]); seen GenVidBench (test_seen 0.921, balanced 0.916) is unchanged.
**(iv) Calibration: do thresholds carry across datasets?** Only partly. Per-dataset 95%-real-TPR thresholds from validation differ a lot (F: scene 0.71, CoCoVideo 1.40, face 1.32; C2 and E: CoCoVideo 4.4 to 4.7 vs scene 0.4), because C2 and E have never seen CoCoVideo. With the scene threshold, real FPR on CoCoVideo test is 0.46 (C2) and 0.52 (E) but 0.14 for F (own threshold 0.08), on the Jimeng hold-out 0.70 / 0.78 / 0.37 (own threshold 0.22 for F, target 0.05); on the face sets 0.12 for F and 0.16-0.19 for E (own threshold: 0.04 to 0.05 for F). On DF26 (no validation set, scene threshold) FPR is 0.09 for F, 0.11 for E and 0.00 for C2 (flags almost nothing). ECE: 0.04 on seen scene sets and CoCoVideo test for F (0.27 to 0.30 for C2 and E on CoCoVideo), 0.12 to 0.14 on the Mora hold-out for all three, 0.17 on Jimeng, 0.08 to 0.12 on the face test and hold-out subsets (0.26 on the whole face pool; E 0.04 to 0.11 and 0.25), and **0.42 to 0.60 on DF26 for all models**: DF26 probabilities are confidently wrong, not just shifted. So a threshold set on one dataset's validation reals is a reasonable operating point for the same dataset and a bad one for a new dataset (FPR 2 to 15 times the target).
**(v) Inside the noise.** CIs here are clip-sampling noise only; one seed. F vs E on GenVidBench test_seen (+0.013) and balanced r2 (+0.009) are small even where the CI excludes 0 (m29 seed spread on the ASUS about 0.003, but only two seeds of another configuration). Inside noise: F vs C2 on GenVidBench test_seen and balanced; F vs E on balanced r1, face test_seen and all-data secondary, DF26 closed pooled (both recipes); F vs C2 on DF26 closed r1 pooled. Differences of 0.1 and more (CoCoVideo, F vs C2 on face and on DF26 closed r2, the r1 Mora drop) are far outside it. Per-generator DF26 differences below about 0.08 are inside the noise (CIs ±0.05).

## Surprising or worth checking
1. The frozen floor for Jimeng LOGO (0.719) is lower than F's 0.771, so joint fine-tuning helps beyond what 12 generators give a frozen probe.
2. DF26 Kling is significantly below 0.5 for F, E, D and for all frozen probes; closed-source DF26 transfer was best for C2, the lr 1e-3 scene-only model (0.68), and joint training with more data did not help it.
3. F's r1 weakness on the GenVidBench hold-out (0.837) is not on the other r1 sets (balanced r1 0.871 equals E and C2); not diagnosed.
4. Run F was still improving at step 6000.
