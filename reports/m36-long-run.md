# m36: the final configuration for 12,000 steps (Prompt 38 step 5) — PRELIMINARY (one seed)

Config `configs/layer1_final.yaml` with `train.max_steps=12000`, seed 0 (`runs/p36_long_s0`); everything else as the 6,000-step runs (data mix, hold-outs, validation subsets pinned to the seed-0 draw, cosine schedule with 300 warm-up steps stretched over 12,000 steps, checkpoint every 250, auto-resume up to 3 times). It started 11:51 on Mon 26 Oct (before the 13:00 cut-off for this step), trained on the first attempt, finished at 22:33 (**10 h 42 min** wall, incl. 12 validations of about 8 min; about 40 minutes of that were slowed by the export tests of step 4 sharing the GPU, so it is not a clean cost figure), and was evaluated on the core sets of Prompt 37 (`reports/data/m36_*`, `scripts/m36_table.py`).

**Which checkpoint is evaluated: step 10000, not 12000.** The best-validation rule picks it: mean validation AUC 0.8800 at step 10000, 0.8798 at 11000, 0.8794 at 12000 (a plateau; differences far below any seed spread). Validation at the 6,000-step runs' best checkpoints: 0.8543 (seed 0), 0.8470, 0.8406. So "12k" below means the 12,000-step run's best (step 10000) checkpoint. Validation AUC per domain at step 10000: GenVidBench 0.966, CoCoVideo 0.894, face 0.781 (6,000-step seed 0: 0.934, 0.868, 0.760).

Comparison: paired Δ = AUC(12k) − AUC(6k seed 0) on the same videos (cluster bootstrap, 1,000 resamples; clip-sampling noise only); and where the 12k value lies against the range of the three 6,000-step seeds (m35). The 12k run is one seed, so its own seed variation is unknown; an effect is called reliable here only if the paired CI excludes 0 AND the 12k value lies outside the 6k seed range.

# Results

| set | 6k seed 0 (Run G) | 6k, 3 seeds: mean (range) | 12k seed 0 | 12k − 6k seed 0, paired Δ [95% CI] | 12k vs the 6k seed range |
|---|---|---|---|---|---|
| GenVidBench test_seen r2 | 0.940 | 0.938 (0.936 to 0.940) | 0.970 [0.97, 0.97] | +0.029 [+0.026, +0.033] (12k) | above the range |
| GenVidBench Mora hold-out r2 | 0.907 | 0.928 (0.907 to 0.947) | 0.931 [0.92, 0.94] | +0.023 [+0.020, +0.027] (12k) | inside the range |
| GenVidBench Mora hold-out r1 | 0.780 | 0.838 (0.780 to 0.879) | 0.823 [0.81, 0.83] | +0.043 [+0.037, +0.049] (12k) | inside the range |
| CoCoVideo test r2 (seen) | 0.863 | 0.858 (0.854 to 0.863) | 0.884 [0.87, 0.90] | +0.021 [+0.016, +0.026] (12k) | above the range |
| CoCoVideo Jimeng r2 | 0.814 | 0.816 (0.810 to 0.825) | 0.844 [0.83, 0.86] | +0.031 [+0.024, +0.037] (12k) | above the range |
| CoCoVideo Jimeng r1 | 0.832 | 0.819 (0.797 to 0.832) | 0.826 [0.81, 0.84] | -0.006 [-0.012, +0.000] (noise) | inside the range |
| DF26 HunyuanVideo_1.5_14b_i2v r2 | 0.473 | 0.485 (0.473 to 0.494) | 0.483 [0.44, 0.53] | +0.009 [-0.012, +0.033] (noise) | inside the range |
| DF26 HunyuanVideo_1.5_14b_t2v r2 | 0.716 | 0.732 (0.708 to 0.772) | 0.731 [0.69, 0.77] | +0.015 [-0.005, +0.035] (noise) | inside the range |
| DF26 LTX_2.3_distilled_i2v r2 | 0.657 | 0.660 (0.635 to 0.688) | 0.670 [0.63, 0.71] | +0.013 [-0.006, +0.035] (noise) | inside the range |
| DF26 LTX_2.3_distilled_t2v r2 | 0.465 | 0.502 (0.465 to 0.533) | 0.481 [0.43, 0.53] | +0.016 [-0.006, +0.040] (noise) | inside the range |
| DF26 Wan_2.2_14b_i2v r2 | 0.709 | 0.707 (0.698 to 0.712) | 0.730 [0.69, 0.77] | +0.021 [+0.002, +0.039] (12k) | above the range |
| DF26 Wan_2.2_14b_t2v r2 | 0.650 | 0.637 (0.627 to 0.650) | 0.627 [0.58, 0.67] | -0.023 [-0.043, -0.002] (6k) | below the range |
| DF26 open-weight pooled r2 | 0.612 | 0.621 (0.612 to 0.628) | 0.620 [0.58, 0.66] | +0.009 [-0.007, +0.025] (noise) | inside the range |
| DF26 open-weight pooled r1 | 0.608 | 0.627 (0.608 to 0.637) | 0.626 [0.59, 0.66] | +0.017 [+0.001, +0.034] (12k) | inside the range |
| DF26 Grok_Imagine r2 | 0.342 | 0.383 (0.342 to 0.421) | 0.441 [0.39, 0.50] | +0.099 [+0.075, +0.124] (12k) | above the range |
| DF26 Kling_3.0 r2 | 0.280 | 0.289 (0.280 to 0.293) | 0.308 [0.27, 0.36] | +0.028 [+0.006, +0.051] (12k) | above the range |
| DF26 Veo_3.1 r2 | 0.344 | 0.388 (0.344 to 0.439) | 0.443 [0.39, 0.49] | +0.099 [+0.075, +0.125] (12k) | above the range |
| DF26 Wan_2.6 r2 | 0.703 | 0.698 (0.651 to 0.738) | 0.742 [0.69, 0.78] | +0.039 [+0.017, +0.063] (12k) | above the range |
| DF26 closed-source pooled r2 | 0.417 | 0.439 (0.417 to 0.464) | 0.483 [0.44, 0.52] | +0.066 [+0.049, +0.085] (12k) | above the range |
| DF26 closed-source pooled r1 | 0.493 | 0.490 (0.478 to 0.498) | 0.516 [0.47, 0.55] | +0.023 [+0.004, +0.043] (12k) | above the range |
| face test_seen r2 | 0.784 | 0.759 (0.746 to 0.784) | 0.798 [0.75, 0.84] | +0.014 [-0.006, +0.034] (noise) | above the range |
| face simswap hold-out r2 | 0.821 | 0.818 (0.815 to 0.821) | 0.854 [0.83, 0.88] | +0.032 [+0.018, +0.046] (12k) | above the range |

Robustness (AUC, 500 balanced GenVidBench test_seen videos, r2): 6k seeds 0 / 1 / 2 | 12k:

| variant | 6k seed 0 | 6k seed 1 | 6k seed 2 | 12k |
|---|---|---|---|---|
| clean | 0.928 | 0.922 | 0.932 | 0.959 |
| jpeg | 0.864 | 0.861 | 0.868 | 0.868 |
| blur | 0.898 | 0.888 | 0.893 | 0.907 |
| noise | 0.857 | 0.840 | 0.845 | 0.857 |
| resize | 0.909 | 0.897 | 0.910 | 0.920 |

Calibration (r2; FPR on reals at the dataset's own 95%-real-TPR threshold / at the scene threshold / ECE), 6k seed 0 | 12k:

| set | 6k seed 0 | 12k |
|---|---|---|
| scene test_seen r2 (scene) | 0.05 / 0.05 / 0.03 | 0.05 / 0.05 / 0.04 |
| scene Mora hold-out r2 (scene) | 0.04 / 0.04 / 0.15 | 0.03 / 0.03 / 0.14 |
| face test_seen r2 (face) | 0.07 / 0.11 / 0.07 | 0.04 / 0.12 / 0.12 |
| face simswap hold-out r2 (face) | 0.06 / 0.18 / 0.07 | 0.05 / 0.14 / 0.07 |
| CoCoVideo test r2 (coco) | 0.05 / 0.12 / 0.05 | 0.07 / 0.12 / 0.06 |
| CoCoVideo Jimeng hold-out r2 (coco) | 0.21 / 0.40 / 0.19 | 0.29 / 0.42 / 0.23 |
| DF26 open-weight pooled r2 (scene) | 0.08 / 0.08 / 0.48 | 0.05 / 0.05 / 0.50 |
| DF26 closed-source pooled r2 (scene) | 0.08 / 0.08 / 0.50 | 0.05 / 0.05 / 0.49 |
| DF26 Grok_Imagine r2 (scene) | 0.08 / 0.08 / 0.35 | 0.05 / 0.05 / 0.30 |
| DF26 HunyuanVideo_1.5_14b_i2v r2 (scene) | 0.08 / 0.08 / 0.30 | 0.05 / 0.05 / 0.32 |
| DF26 HunyuanVideo_1.5_14b_t2v r2 (scene) | 0.08 / 0.08 / 0.13 | 0.05 / 0.05 / 0.15 |
| DF26 Kling_3.0 r2 (scene) | 0.08 / 0.08 / 0.37 | 0.05 / 0.05 / 0.38 |
| DF26 LTX_2.3_distilled_i2v r2 (scene) | 0.08 / 0.08 / 0.18 | 0.05 / 0.05 / 0.19 |
| DF26 LTX_2.3_distilled_t2v r2 (scene) | 0.08 / 0.08 / 0.32 | 0.05 / 0.05 / 0.32 |
| DF26 Veo_3.1 r2 (scene) | 0.08 / 0.08 / 0.33 | 0.05 / 0.05 / 0.31 |
| DF26 Wan_2.2_14b_i2v r2 (scene) | 0.08 / 0.08 / 0.14 | 0.05 / 0.05 / 0.16 |
| DF26 Wan_2.2_14b_t2v r2 (scene) | 0.08 / 0.08 / 0.18 | 0.05 / 0.05 / 0.21 |
| DF26 Wan_2.6 r2 (scene) | 0.08 / 0.08 / 0.11 | 0.05 / 0.05 / 0.11 |

Thresholds (scene / coco / face): L: 0.95 / 1.92 / 2.10; G: 0.70 / 2.01 / 1.39

## Plain reading
**What the extra steps buy.** Seen distributions and held-out CoCoVideo get better, reliably: GenVidBench test_seen 0.970 (6k range 0.936 to 0.940; Δ +0.029), CoCoVideo test 0.884 (6k 0.854 to 0.863; +0.021), the held-out CoCoVideo generator **Jimeng 0.844 on r2 (6k 0.810 to 0.825; +0.031 [+0.024, +0.037])**, face simswap hold-out 0.854 (6k 0.815 to 0.821; +0.032), clean robustness subset 0.959 (6k 0.922 to 0.932). Validation rises for all three domains and plateaus by step 10000.
**What it does not buy.** The held-out GenVidBench generator Mora (0.931 r2, 0.823 r1) moves inside the 6k seed range (0.907 to 0.947; 0.780 to 0.879), so the +0.023 / +0.043 paired gains against seed 0 are within seed variation of the 6k runs. Jimeng on r1 (0.826) and the face test_seen (0.798) are inside noise; DF26 open-weight pooled stays at 0.62 (both recipes, inside the 6k range); the corruption variants (jpeg 0.868, noise 0.857) are no better than at 6k.
**Closed-source DF26 remains unsolved.** Pooled r2 rises to 0.483 [0.44, 0.52] from 0.417 (6k range 0.417 to 0.464), now statistically indistinguishable from 0.5 rather than below it; Veo 0.443 and Grok 0.441 (6k seed 0: 0.344 and 0.342; 6k ranges 0.34 to 0.44 and 0.34 to 0.42) and Kling 0.308 are still below 0.5, only Wan 2.6 (0.742; 6k 0.651 to 0.738) is above chance. The paired gain (+0.066) is outside the 6k range only by 0.019, with one 12k seed: weak evidence that longer training helps here.
**Calibration does not improve.** The threshold moves (scene 0.95 vs 0.70, face 2.10 vs 1.39), the false-positive rate on the held-out Jimeng reals gets worse (0.29 at its own threshold, 0.42 at the scene threshold; 6k 0.21 and 0.40), ECE on DF26 stays 0.49 to 0.50. Over-fit to the seen sources shows up as a larger gap between seen and unseen datasets, not a smaller one: seen CoCoVideo test 0.884 and ECE 0.06 against Jimeng 0.844 and ECE 0.23.
**Cost.** 2.0 times the 6k training steps (about 10.7 h wall incl. validation on one Mac, against 5.3 h) for +0.02 to +0.03 AUC on the seen and held-out CoCoVideo and face sets; the deployed model is the same size (74,289 trainable) and the same inference cost.
**Decision left open.** The frozen candidate (`layer1-v1-candidate`, m38) is the 6,000-step seed-0 checkpoint (chosen by the Prompt 38 rule before this run existed). The 12k checkpoint is better on every seen set and on Jimeng and equal on the other held-out sets, but it is one seed and it was not re-frozen; the calibration and the unseen-content fit would have to be redone for it. I did not change the freeze.

## Limitations
One seed for the 12k run; the 6k reference range has three seeds (n = 3); the evaluated checkpoint is step 10000 of the schedule; DF26 per-generator CIs are about ±0.05; metadata shortcuts and the single face source as in m35.
