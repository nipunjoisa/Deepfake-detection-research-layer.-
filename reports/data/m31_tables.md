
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
