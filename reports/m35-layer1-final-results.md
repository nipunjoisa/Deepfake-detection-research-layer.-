# m35: Layer 1 final configuration (Effort/SVD), three seeds — PRELIMINARY (3 seeds, 6,000 steps each)

Config: `configs/layer1_final.yaml` (decision `reports/m34-final-config.md`, commit b7694df, made before any seed run). Seed 0 = Run G (`runs/p33_G_effort`, m33); seeds 1 and 2 = `runs/p34_L1_s1`, `p34_L1_s2`, identical in everything but the seed (training stream order, live-degradation seeds, head/initialisation seed); the validation subsets are pinned to the seed-0 draw (`eval.val_seed: 0`; the saved `val_ids.json` of seed 1 equals the seed-0 draw: 1,841 clips). Each seed trained 6,000 steps on the first attempt (seed 1: 22:59 to 04:12, 5 h 13 min; seed 2: 05:23 to 10:39, 5 h 16 min), best checkpoint at step 6000 in all three. Evaluation = the Prompt 37 amendment core sets. Code: `scripts/m35_aggregate.py`, `scripts/eval_core.py`, `scripts/eval_xdataset.py --core`, `scripts/runf_calibration.py`, `scripts/paired_tests.py`. Raw: `reports/data/m35_*`.

Cells: AUC [bootstrap 95% CI over test clips, 1,000 resamples, seed 0]. "spread" = max − min across the three seeds (with three seeds it is a rough, small-sample measure of the training-seed variation: the true variation can be larger). "Joint-pool probe" = frozen mean-pooled CLIP trained on the same pool (one number: it has no training seed). Metadata-only = 5-fold boosted trees on width, height, duration, bitrate of the set's files.

# Per-set results across the three seeds

| set | seed 0 (Run G) | seed 1 | seed 2 | mean | min to max | spread | joint-pool probe | metadata-only |
|---|---|---|---|---|---|---|---|---|
| GenVidBench test_seen r2 | 0.940 [0.93, 0.95] | 0.936 [0.93, 0.94] | 0.939 [0.93, 0.94] | **0.938** | 0.936 to 0.940 | 0.005 | 0.897 | 1.000 |
| GenVidBench Mora hold-out r2 | 0.907 [0.90, 0.92] | 0.929 [0.92, 0.94] | 0.947 [0.94, 0.95] | **0.928** | 0.907 to 0.947 | 0.040 | 0.852 | 0.998 |
| GenVidBench Mora hold-out r1 | 0.780 [0.77, 0.79] | 0.879 [0.87, 0.89] | 0.854 [0.84, 0.86] | **0.838** | 0.780 to 0.879 | 0.100 | 0.756 | 1.000 |
| CoCoVideo test r2 (seen) | 0.863 [0.85, 0.88] | 0.858 [0.84, 0.87] | 0.854 [0.84, 0.87] | **0.858** | 0.854 to 0.863 | 0.010 | 0.722 | 0.952 |
| CoCoVideo Jimeng hold-out r2 | 0.814 [0.79, 0.83] | 0.825 [0.81, 0.84] | 0.810 [0.79, 0.83] | **0.816** | 0.810 to 0.825 | 0.016 | 0.662 | 0.530 |
| CoCoVideo Jimeng hold-out r1 | 0.832 [0.82, 0.85] | 0.828 [0.81, 0.84] | 0.797 [0.78, 0.82] | **0.819** | 0.797 to 0.832 | 0.035 | 0.707 | 0.998 |
| DF26 HunyuanVideo_1.5_14b_i2v r2 | 0.473 [0.43, 0.52] | 0.494 [0.45, 0.54] | 0.489 [0.44, 0.54] | **0.485** | 0.473 to 0.494 | 0.021 | 0.508 | 1.000 |
| DF26 HunyuanVideo_1.5_14b_t2v r2 | 0.716 [0.67, 0.76] | 0.772 [0.73, 0.81] | 0.708 [0.67, 0.75] | **0.732** | 0.708 to 0.772 | 0.064 | 0.632 | 1.000 |
| DF26 LTX_2.3_distilled_i2v r2 | 0.657 [0.61, 0.70] | 0.635 [0.59, 0.68] | 0.688 [0.64, 0.73] | **0.660** | 0.635 to 0.688 | 0.053 | 0.627 | 1.000 |
| DF26 LTX_2.3_distilled_t2v r2 | 0.465 [0.42, 0.51] | 0.509 [0.46, 0.56] | 0.533 [0.49, 0.58] | **0.502** | 0.465 to 0.533 | 0.069 | 0.519 | 1.000 |
| DF26 Wan_2.2_14b_i2v r2 | 0.709 [0.67, 0.75] | 0.698 [0.66, 0.74] | 0.712 [0.67, 0.75] | **0.707** | 0.698 to 0.712 | 0.014 | 0.634 | 1.000 |
| DF26 Wan_2.2_14b_t2v r2 | 0.650 [0.60, 0.70] | 0.627 [0.58, 0.67] | 0.634 [0.59, 0.68] | **0.637** | 0.627 to 0.650 | 0.023 | 0.593 | 1.000 |
| DF26 open-weight pooled r2 | 0.612 [0.58, 0.65] | 0.623 [0.59, 0.66] | 0.628 [0.59, 0.66] | **0.621** | 0.612 to 0.628 | 0.016 | 0.585 | 1.000 |
| DF26 open-weight pooled r1 | 0.608 [0.57, 0.64] | 0.635 [0.60, 0.67] | 0.637 [0.60, 0.67] | **0.627** | 0.608 to 0.637 | 0.029 | 0.577 | 1.000 |
| DF26 Grok_Imagine r2 | 0.342 [0.29, 0.39] | 0.421 [0.37, 0.47] | 0.386 [0.34, 0.44] | **0.383** | 0.342 to 0.421 | 0.079 | 0.254 | 1.000 |
| DF26 Kling_3.0 r2 | 0.280 [0.24, 0.33] | 0.292 [0.25, 0.34] | 0.293 [0.25, 0.34] | **0.289** | 0.280 to 0.293 | 0.013 | 0.281 | 1.000 |
| DF26 Veo_3.1 r2 | 0.344 [0.30, 0.40] | 0.381 [0.33, 0.43] | 0.439 [0.39, 0.49] | **0.388** | 0.344 to 0.439 | 0.096 | 0.340 | 0.984 |
| DF26 Wan_2.6 r2 | 0.703 [0.65, 0.75] | 0.651 [0.60, 0.70] | 0.738 [0.69, 0.78] | **0.698** | 0.651 to 0.738 | 0.087 | 0.645 | 0.785 |
| DF26 closed-source pooled r2 | 0.417 [0.38, 0.45] | 0.436 [0.39, 0.48] | 0.464 [0.42, 0.50] | **0.439** | 0.417 to 0.464 | 0.047 | 0.379 | 0.936 |
| DF26 closed-source pooled r1 | 0.493 [0.45, 0.53] | 0.498 [0.46, 0.54] | 0.478 [0.44, 0.52] | **0.490** | 0.478 to 0.498 | 0.020 | 0.325 | 0.969 |
| face test_seen r2 | 0.784 [0.74, 0.83] | 0.748 [0.71, 0.79] | 0.746 [0.71, 0.79] | **0.759** | 0.746 to 0.784 | 0.038 | 0.586 | 0.233 |
| face simswap hold-out r2 | 0.821 [0.80, 0.85] | 0.815 [0.79, 0.84] | 0.818 [0.79, 0.85] | **0.818** | 0.815 to 0.821 | 0.006 | 0.545 | 0.380 |

Robustness (AUC, 500 balanced GenVidBench test_seen videos, r2):

| variant | seed 0 | seed 1 | seed 2 | mean | spread |
|---|---|---|---|---|---|
| clean | 0.928 | 0.922 | 0.932 | 0.928 | 0.010 |
| jpeg | 0.864 | 0.861 | 0.868 | 0.865 | 0.007 |
| blur | 0.898 | 0.888 | 0.893 | 0.893 | 0.009 |
| noise | 0.857 | 0.840 | 0.845 | 0.847 | 0.016 |
| resize | 0.909 | 0.897 | 0.910 | 0.905 | 0.014 |

Calibration per seed: false-positive rate on reals at the dataset's own 95%-real-TPR threshold (DF26: the GenVidBench scene threshold) / at the scene threshold / ECE (r2):

| set (own dataset) | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| CoCoVideo test r2 (coco) | 0.05 / 0.12 / 0.05 | 0.05 / 0.11 / 0.05 | 0.06 / 0.13 / 0.05 |
| CoCoVideo Jimeng hold-out r2 (coco) | 0.21 / 0.40 / 0.19 | 0.21 / 0.37 / 0.19 | 0.23 / 0.39 / 0.19 |
| DF26 HunyuanVideo_1.5_14b_i2v r2 (scene) | 0.08 / 0.08 / 0.30 | 0.07 / 0.07 / 0.29 | 0.08 / 0.08 / 0.30 |
| DF26 HunyuanVideo_1.5_14b_t2v r2 (scene) | 0.08 / 0.08 / 0.13 | 0.07 / 0.07 / 0.09 | 0.08 / 0.08 / 0.12 |
| DF26 LTX_2.3_distilled_i2v r2 (scene) | 0.08 / 0.08 / 0.18 | 0.07 / 0.07 / 0.19 | 0.08 / 0.08 / 0.14 |
| DF26 LTX_2.3_distilled_t2v r2 (scene) | 0.08 / 0.08 / 0.32 | 0.07 / 0.07 / 0.29 | 0.08 / 0.08 / 0.25 |
| DF26 Wan_2.2_14b_i2v r2 (scene) | 0.08 / 0.08 / 0.14 | 0.07 / 0.07 / 0.15 | 0.08 / 0.08 / 0.13 |
| DF26 Wan_2.2_14b_t2v r2 (scene) | 0.08 / 0.08 / 0.18 | 0.07 / 0.07 / 0.20 | 0.08 / 0.08 / 0.18 |
| DF26 open-weight pooled r2 (scene) | 0.08 / 0.08 / 0.48 | 0.07 / 0.07 / 0.47 | 0.08 / 0.08 / 0.46 |
| DF26 Grok_Imagine r2 (scene) | 0.08 / 0.08 / 0.35 | 0.07 / 0.07 / 0.33 | 0.08 / 0.08 / 0.32 |
| DF26 Kling_3.0 r2 (scene) | 0.08 / 0.08 / 0.37 | 0.07 / 0.07 / 0.38 | 0.08 / 0.08 / 0.36 |
| DF26 Veo_3.1 r2 (scene) | 0.08 / 0.08 / 0.33 | 0.07 / 0.07 / 0.33 | 0.08 / 0.08 / 0.29 |
| DF26 Wan_2.6 r2 (scene) | 0.08 / 0.08 / 0.11 | 0.07 / 0.07 / 0.14 | 0.08 / 0.08 / 0.07 |
| DF26 closed-source pooled r2 (scene) | 0.08 / 0.08 / 0.50 | 0.07 / 0.07 / 0.50 | 0.08 / 0.08 / 0.47 |
| face test_seen r2 (face) | 0.07 / 0.11 / 0.07 | 0.05 / 0.10 / 0.10 | 0.06 / 0.09 / 0.08 |
| face simswap hold-out r2 (face) | 0.06 / 0.18 / 0.07 | 0.05 / 0.11 / 0.05 | 0.06 / 0.11 / 0.05 |

Thresholds (scene / coco / face): seed 0: 0.70 / 2.01 / 1.39; seed 1: 0.87 / 2.01 / 1.56; seed 2: 0.83 / 1.84 / 1.48

Validation AUC at the best checkpoint (mean of three | GenVidBench / CoCoVideo / face): seed 0: 0.8543 (step 6000) | 0.934 / 0.868 / 0.760; seed 1: 0.8470 (step 6000) | 0.935 / 0.849 / 0.757; seed 2: 0.8406 (step 6000) | 0.935 / 0.861 / 0.726


## Paired differences between seeds (same videos; Δ AUC, 95% CI over clips; clip noise only)
A paired CI that excludes 0 between two seeds is a real difference between those two *models*, not between methods: it is the seed effect.

| pair | set | n | AUC first | AUC second | Δ AUC [95% CI] | sign flips | verdict |
|---|---|---|---|---|---|---|---|
| seed 1 − seed 0 | scene test_seen r2 | 6953 | 0.936 | 0.940 | -0.005 [-0.008, -0.002] | 0.002 | second better |
| seed 1 − seed 0 | scene Mora hold-out r2 | 5341 | 0.929 | 0.907 | +0.022 [+0.017, +0.026] | 0.000 | first better |
| seed 1 − seed 0 | scene Mora hold-out r1 | 5341 | 0.879 | 0.780 | +0.100 [+0.091, +0.108] | 0.000 | first better |
| seed 1 − seed 0 | face test_seen r2 | 258 | 0.748 | 0.784 | -0.036 [-0.063, -0.005] | 0.008 | second better |
| seed 1 − seed 0 | face simswap hold-out r2 | 555 | 0.815 | 0.821 | -0.006 [-0.025, +0.013] | 0.281 | inside noise |
| seed 1 − seed 0 | CoCoVideo test r2 | 2571 | 0.858 | 0.863 | -0.005 [-0.011, +0.002] | 0.072 | inside noise |
| seed 1 − seed 0 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.825 | 0.814 | +0.011 [+0.001, +0.021] | 0.012 | first better |
| seed 1 − seed 0 | DF26 open-weight pooled r2 | 1897 | 0.623 | 0.612 | +0.011 [-0.012, +0.032] | 0.151 | inside noise |
| seed 1 − seed 0 | DF26 closed-source pooled r2 | 1065 | 0.436 | 0.417 | +0.020 [-0.007, +0.049] | 0.080 | inside noise |
| seed 1 − seed 0 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.828 | 0.832 | -0.004 [-0.013, +0.005] | 0.213 | inside noise |
| seed 1 − seed 0 | DF26 open-weight pooled r1 | 1897 | 0.635 | 0.608 | +0.027 [+0.005, +0.049] | 0.010 | first better |
| seed 1 − seed 0 | DF26 closed-source pooled r1 | 1065 | 0.498 | 0.493 | +0.005 [-0.022, +0.035] | 0.367 | inside noise |
| seed 2 − seed 0 | scene test_seen r2 | 6953 | 0.939 | 0.940 | -0.002 [-0.005, +0.002] | 0.141 | inside noise |
| seed 2 − seed 0 | scene Mora hold-out r2 | 5341 | 0.947 | 0.907 | +0.040 [+0.035, +0.045] | 0.000 | first better |
| seed 2 − seed 0 | scene Mora hold-out r1 | 5341 | 0.854 | 0.780 | +0.075 [+0.067, +0.082] | 0.000 | first better |
| seed 2 − seed 0 | face test_seen r2 | 258 | 0.746 | 0.784 | -0.038 [-0.063, -0.011] | 0.002 | second better |
| seed 2 − seed 0 | face simswap hold-out r2 | 555 | 0.818 | 0.821 | -0.003 [-0.022, +0.016] | 0.398 | inside noise |
| seed 2 − seed 0 | CoCoVideo test r2 | 2571 | 0.854 | 0.863 | -0.010 [-0.016, -0.003] | 0.004 | second better |
| seed 2 − seed 0 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.810 | 0.814 | -0.004 [-0.013, +0.005] | 0.205 | inside noise |
| seed 2 − seed 0 | DF26 open-weight pooled r2 | 1897 | 0.628 | 0.612 | +0.016 [-0.004, +0.038] | 0.071 | inside noise |
| seed 2 − seed 0 | DF26 closed-source pooled r2 | 1065 | 0.464 | 0.417 | +0.047 [+0.024, +0.072] | 0.000 | first better |
| seed 2 − seed 0 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.797 | 0.832 | -0.035 [-0.043, -0.026] | 0.000 | second better |
| seed 2 − seed 0 | DF26 open-weight pooled r1 | 1897 | 0.637 | 0.608 | +0.029 [+0.006, +0.051] | 0.006 | first better |
| seed 2 − seed 0 | DF26 closed-source pooled r1 | 1065 | 0.478 | 0.493 | -0.015 [-0.041, +0.012] | 0.141 | inside noise |
| seed 2 − seed 1 | scene test_seen r2 | 6953 | 0.939 | 0.936 | +0.003 [-0.000, +0.006] | 0.030 | inside noise |
| seed 2 − seed 1 | scene Mora hold-out r2 | 5341 | 0.947 | 0.929 | +0.018 [+0.014, +0.023] | 0.000 | first better |
| seed 2 − seed 1 | scene Mora hold-out r1 | 5341 | 0.854 | 0.879 | -0.025 [-0.032, -0.018] | 0.000 | second better |
| seed 2 − seed 1 | face test_seen r2 | 258 | 0.746 | 0.748 | -0.002 [-0.027, +0.023] | 0.431 | inside noise |
| seed 2 − seed 1 | face simswap hold-out r2 | 555 | 0.818 | 0.815 | +0.003 [-0.014, +0.021] | 0.372 | inside noise |
| seed 2 − seed 1 | CoCoVideo test r2 | 2571 | 0.854 | 0.858 | -0.005 [-0.011, +0.002] | 0.061 | inside noise |
| seed 2 − seed 1 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.810 | 0.825 | -0.016 [-0.025, -0.006] | 0.000 | second better |
| seed 2 − seed 1 | DF26 open-weight pooled r2 | 1897 | 0.628 | 0.623 | +0.005 [-0.014, +0.025] | 0.313 | inside noise |
| seed 2 − seed 1 | DF26 closed-source pooled r2 | 1065 | 0.464 | 0.436 | +0.027 [+0.004, +0.051] | 0.011 | first better |
| seed 2 − seed 1 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.797 | 0.828 | -0.031 [-0.040, -0.022] | 0.000 | second better |
| seed 2 − seed 1 | DF26 open-weight pooled r1 | 1897 | 0.637 | 0.635 | +0.002 [-0.019, +0.023] | 0.433 | inside noise |
| seed 2 − seed 1 | DF26 closed-source pooled r1 | 1065 | 0.478 | 0.498 | -0.020 [-0.047, +0.007] | 0.064 | inside noise |

## Reference: the LayerNorm-only run (Run F, one seed) against the Effort three-seed range
Run F (m31) has one seed, so its own spread is unknown; the comparison asks only whether the gap exceeds the Effort seed spread.

| set | Run F | Effort mean (range) | gap F − mean | Effort spread | gap larger than spread? |
|---|---|---|---|---|---|
| GenVidBench test_seen r2 | 0.921 | 0.938 (0.936 to 0.940) | −0.017 | 0.005 | yes (small) |
| Mora hold-out r2 | 0.931 | 0.928 (0.907 to 0.947) | +0.003 | 0.040 | no |
| Mora hold-out r1 | 0.837 | 0.838 (0.780 to 0.879) | −0.001 | 0.100 | no |
| CoCoVideo test r2 (seen) | 0.804 | 0.858 (0.854 to 0.863) | −0.054 | 0.010 | yes |
| Jimeng hold-out r2 | 0.771 | 0.816 (0.810 to 0.825) | −0.045 | 0.016 | yes |
| Jimeng hold-out r1 | 0.783 | 0.819 (0.797 to 0.832) | −0.036 | 0.035 | no (equal to the spread) |
| DF26 open-weight pooled r2 | 0.619 | 0.621 (0.612 to 0.628) | −0.002 | 0.016 | no |
| DF26 open-weight pooled r1 | 0.635 | 0.627 (0.608 to 0.637) | +0.008 | 0.029 | no |
| DF26 closed-source pooled r2 | 0.511 | 0.439 (0.417 to 0.464) | +0.072 | 0.047 | yes (F higher; both near or below 0.5) |
| DF26 closed-source pooled r1 | 0.511 | 0.490 (0.478 to 0.498) | +0.021 | 0.020 | no (equal to the spread) |
| face test_seen r2 | 0.738 | 0.759 (0.746 to 0.784) | −0.021 | 0.038 | no |
| face simswap hold-out r2 | 0.751 | 0.818 (0.815 to 0.821) | −0.067 | 0.006 | yes |

## What is established (gap larger than the seed spread)
1. **Fit to the seen distributions is stable across seeds**: GenVidBench test_seen 0.936 to 0.940, CoCoVideo test 0.854 to 0.863, robustness variants within 0.007 to 0.016, face simswap hold-out 0.815 to 0.821 (spread 0.006; face test_seen 0.746 to 0.784 is looser because the set has 258 videos).
2. **The Effort models beat the frozen joint-pool probe on every set where the probe is above chance by margins larger than the spread**: CoCoVideo test (0.858 vs 0.722), Jimeng (0.816 vs 0.662 r2; 0.819 vs 0.707 r1), Mora hold-out (0.928 vs 0.852 r2; 0.838 vs 0.756 r1, the r1 lower end 0.780 still above 0.756), face test_seen (0.759 vs 0.586), simswap (0.818 vs 0.545), DF26 open-weight pooled (0.621 vs 0.585 r2, gap 0.036 against a spread of 0.016; 0.627 vs 0.577 r1).
3. **Held-out CoCoVideo generator Jimeng is detected at 0.81 to 0.83 (r2) in all three seeds**, a metadata-free set at r2 (metadata-only 0.53).
4. **The face simswap hold-out (0.82) and CoCoVideo (+0.05) advantages over LayerNorm-only (Run F) exceed the Effort seed spread**; Jimeng r2 (+0.045) too. The LayerNorm-only side has one seed.
5. **Closed-source DF26 pooled AUC is below 0.5 in every seed** (0.417, 0.436, 0.464 on r2; 0.478 to 0.498 on r1): Kling 0.28 to 0.29 in all three seeds, Grok 0.34 to 0.42, Veo 0.34 to 0.44. These models rank the closed-source clips as more real than the DF26 reals, not as noise.

## What is not established
1. **Effort vs LayerNorm-only on the held-out GenVidBench generator Mora.** The m33 reading (G worse than F by 0.024 on r2 and 0.058 on r1) was one seed: the three Effort seeds give Mora 0.907, 0.929, 0.947 (r2) and 0.780, 0.879, 0.854 (r1); Run F's 0.931 and 0.837 lie inside both ranges. The gap measured in m33 was seed 0's, not the method's.
2. Effort vs LayerNorm-only on DF26 open-weight pooled (both recipes), closed-source r1, Jimeng r1, face test_seen: all inside the Effort spread.
3. Any per-generator DF26 ranking: per-generator spreads are 0.013 to 0.096 and CIs ±0.05; Wan 2.6 (0.651 to 0.738), Veo (0.344 to 0.439), Grok (0.342 to 0.421) and LTX t2v (0.465 to 0.533) are not stable.
4. Whether closed-source DF26 is "detected": Wan 2.6 is the only clearly positive closed generator (0.70 on average, the range 0.65 to 0.74 is wide).
5. Anything about the PEFT selection beyond this one pair: LayerNorm-only has one seed here.

## Limitations
- **Closed-source DF26 generators sit at or below chance** (pooled 0.42 to 0.46 on r2, with Kling, Grok and Veo inverted); ECE on the DF26 sets is 0.46 to 0.50 pooled (confidently wrong). Veo and Grok/Kling carry strong metadata shortcuts (metadata-only 0.98 to 1.00, m30: Veo's duration 4 s vs 5 s), so even a good score on them would need a shortcut check.
- **Thresholds do not transfer across datasets**: the 95%-real-TPR threshold from a dataset's own validation reals gives the target 5% only there (CoCoVideo test 0.05 to 0.06, face 0.05 to 0.07, DF26 at the scene threshold 0.07 to 0.08); on the held-out Jimeng it is 0.21 to 0.23 at its own threshold and 0.37 to 0.40 at the scene threshold, and on the simswap hold-out 0.11 to 0.18 at the scene threshold. The thresholds themselves move between seeds (scene 0.70 to 0.87, CoCoVideo 1.84 to 2.01, face 1.39 to 1.56).
- **Single face source**: the face side is FF++ originals with DF40 forgeries only, the face validation set has 241 clips, and the face test sets have 258 and 555 videos; the hold-out is one method (simswap).
- **Metadata shortcuts**: the metadata-only AUC is 0.95 to 1.00 on nearly every evaluation set (GenVidBench 1.00, CoCoVideo test 0.95, DF26 open 1.00); only Jimeng at r2 (0.53) and the face sets (0.23 to 0.38) are free of it. The re-encoding recipe r2 removes resolution/fps cues but not duration.
- **Recipe sensitivity**: the r1 (original compression) numbers vary much more between seeds (Mora r1 spread 0.10 against 0.04 on r2).
- Three seeds of one configuration, validation on seen distributions only, no seed spread for the LayerNorm-only alternative, and all spreads from n = 3.
