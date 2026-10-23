# M21: frozen-probe baseline for Run C, and duration-stratified AUC (PRELIMINARY)

Date: 2026-10-23. Machine: MacBook. Code: `src/dfd/eval/frozen_probe.py`, `src/dfd/eval/duration_strat.py` (tests: `tests/test_duration_strat.py`, 4 pass), `scripts/frozen_baselines_c.py`. Data: `reports/data/m21_frozen_baselines.json`. **Single seed, frozen backbone + linear probe vs Run C (LayerNorm-only, r2, Mora held out; m19).**

## Setup
- **Frozen probe:** r2 frozen-CLIP embeddings (`clip_vitb16_frozen_n2`), mean of 8 frames, StandardScaler + `LogisticRegression(C=0.01, class_weight="balanced", random_state=0)` (as in m12/m18). Trained on exactly Run C's training pool: S-N2 train role without Mora, minus the 75 videos with a constant frame after the re-encode: **36,145 videos** (21,719 fake). r1 sets are scored with the r1 cache (so, like Run C, trained on r2 and tested on r1).
- **Run C:** logits from its m19 evaluation (best checkpoint, step 2,000).
- **Duration-stratified AUC:** bins 0, 2, 3, 5, 8, 12, 20, 40, inf seconds; a bin counts only if it holds at least 200 real and 200 fake videos; count-weighted mean over those bins. **Metadata-only:** 5-fold CV gradient-boosted trees on each set's own file metadata (width, height, duration, bitrate). CIs: bootstrap 1,000, seed 0.

## Results
| set | n (fake / real) | frozen probe AUC [95% CI] | probe bal. acc. | probe duration-strat. AUC | Run C AUC [95% CI] | Run C bal. acc. | Run C duration-strat. AUC | metadata-only AUC |
|---|---|---|---|---|---|---|---|---|
| test_seen (r2) | 3,586 / 3,367 | 0.906 [0.899, 0.913] | 0.833 | 0.992 | 0.887 [0.879, 0.894] | 0.827 | 0.994 | 1.000 |
| Mora hold-out (r2) | 4,000 / 1,341 | 0.898 [0.889, 0.907] | 0.815 | not computable | **0.942** [0.936, 0.948] | 0.868 | not computable | 0.998 |
| Mora hold-out (r1 pixels) | 4,000 / 1,341 | 0.830 [0.818, 0.841] | 0.700 | not computable | **0.934** [0.927, 0.941] | 0.850 | not computable | 1.000 |
| balanced subsample (r2) | 1,500 / 1,499 | 0.900 [0.889, 0.911] | 0.831 | not computable | 0.885 [0.873, 0.898] | 0.828 | not computable | 0.999 |
| balanced subsample (r1) | 1,500 / 1,499 | 0.841 [0.826, 0.855] | 0.795 | not computable | 0.869 [0.856, 0.883] | 0.823 | not computable | 1.000 |

**Duration bins (MEASURED).** test_seen (fake / real per bin): 0-2 s 1,521 / 7; 2-3 s 1,025 / 65; **3-5 s 1,040 / 402**; 5-8 s 0 / 1,157; 8-12 s 0 / 712; 12-20 s 0 / 554; 20-40 s 0 / 329; 40+ s 0 / 141. Only 3-5 s qualifies: there Run C scores **0.994** and the probe 0.992. Mora hold-out: all 4,000 Mora clips are 2.4 s (2-3 s bin) against 2 HD-VG reals in that bin, so no bin qualifies; the balanced subsample is the same (no bin with 200 of each). An exploratory threshold of 50 per class adds only test_seen's 2-3 s bin (1,025 / 65; Run C 1.000) and nothing for the hold-out.

## Reading
- **Run C beats its frozen-probe baseline on the hold-out** (0.942 vs 0.898 on r2; 0.934 vs 0.830 on original files), but **not on the seen distribution** (test_seen 0.887 vs 0.906; balanced subsample 0.885 vs 0.900 on r2, both outside each other's CIs at test_seen). Training LayerNorms on r2 helps the unseen Mora and robustness to the original files (the probe drops 0.068 from r2 to r1 on the hold-out, Run C 0.008), and costs a little on the seen mix.
- **Duration cannot be controlled by stratification on GenVidBench:** real and fake durations barely overlap (fakes 1-4 s, reals mostly longer), so at the required 200 per class only one test_seen bin (3-5 s) is usable and no hold-out bin is. Inside that one bin both models stay near 0.99, i.e. they separate real from fake there without duration. For the hold-out the question is unanswerable with this data; a duration-matched evaluation set (trimmed reals) would be needed.
