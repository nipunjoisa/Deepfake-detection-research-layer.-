# m28: zero-shot cross-dataset evaluation on CoCoVideo-26K and DF26 (Prompt 31 steps 3-4)

**ALL NUMBERS PRELIMINARY (single seed).** Evaluation only: no model, threshold or probe was tuned on any of these sets; DF26's closed-source subset was never used for training, tuning or model selection. Code: `scripts/eval_xdataset.py`, `scripts/m28_table.py`. Raw: `reports/data/m28_xdata.json`; full tables incl. detection-at-threshold and duration-stratified AUC: `reports/data/m28_tables.md`. Pre-registered hold-out: Jimeng (commit a7af749).

Models (best checkpoint): Run C (scene, lr 1e-4, step 2000), Run C2 (scene, lr 1e-3, step 2000), Run D (face-only, step 1200), Run E (joint, step 3200). The three m25 ablation checkpoints (LayerNorm, Effort, DevFD) are **not in the repo, nor on this Mac** (only their eval json), so they are skipped. Cells: AUC [bootstrap 95% CI, 1,000 resamples, seed 0]. "probe" = frozen mean-pooled CLIP, logistic probe trained on the matching pool (scene / face / joint, in the order of the three columns Run C-C2 / D / E). "metadata-only" = 5-fold CV boosted trees on width, height, duration, bitrate of that set's own files (r2: re-encoded files; r1: original files). Detection thresholds: 95% real-TPR on each model's own scene validation set (Run C 0.49, C2 0.42, D 0.27, E 0.40 logits).

Set definitions. CoCoVideo: test split (2,571); primary hold-out Jimeng (its 1,000 fakes + the 975 reals of its folder; all splits, since no model trained on CoCoVideo); exploratory hold-out Vivago (the alternate Gate-1 reading, see m27). DF26: each generator's videos against the same 271 reals (so the six open-weight and four closed rows share reals and are not independent); pooled rows are 1,626 and 794 fakes vs 271 reals. DF26 is small (199 to 271 fakes per generator): CIs are about ±0.05.

**Duration-stratified AUC** (bins with ≥200 real and ≥200 fake): in every set only one bin qualifies and it holds almost all videos (after r2 and r1 alike, real and fake durations are 4 to 6 s), so the stratified AUC equals the plain AUC within about 0.015 (see m28_tables.md). DF26 open-weight rows (271 fakes, 271 reals) have that single bin; the four closed rows (197 to 200 fakes) have no qualifying bin, only their pooled row does. Duration stratification therefore adds no information beyond the plain AUC here: durations do not separate these sets after r2/r1.


### CoCoVideo-26K

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| CoCoVideo test split | 0.522 [0.50, 0.54] | 0.539 [0.52, 0.56] | 0.609 [0.59, 0.63] | 0.529 [0.51, 0.55] | 0.583 / 0.577 / 0.585 | 0.952 | 1303 / 1268 |
| primary hold-out Jimeng | 0.561 [0.53, 0.59] | 0.590 [0.57, 0.61] | 0.586 [0.56, 0.61] | 0.566 [0.54, 0.59] | 0.556 / 0.533 / 0.563 | 0.530 | 1000 / 975 |
| exploratory hold-out Vivago | 0.527 [0.50, 0.55] | 0.565 [0.54, 0.59] | 0.552 [0.53, 0.58] | 0.556 [0.53, 0.58] | 0.540 / 0.548 / 0.545 | 0.995 | 1000 / 1000 |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| CoCoVideo test split | 0.547 [0.53, 0.57] | 0.592 [0.57, 0.61] | 0.621 [0.60, 0.64] | 0.590 [0.57, 0.61] | 0.641 / 0.574 / 0.638 | 0.998 | 1303 / 1268 |
| primary hold-out Jimeng | 0.579 [0.55, 0.60] | 0.617 [0.59, 0.64] | 0.595 [0.57, 0.62] | 0.609 [0.59, 0.63] | 0.604 / 0.533 / 0.605 | 0.998 | 1000 / 975 |
| exploratory hold-out Vivago | 0.509 [0.48, 0.54] | 0.497 [0.47, 0.52] | 0.522 [0.50, 0.55] | 0.514 [0.49, 0.54] | 0.544 / 0.523 / 0.546 | 1.000 | 1000 / 1000 |

### DF26 open-weight generators (each vs the 271 DF26 reals)

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.462 [0.41, 0.51] | 0.507 [0.45, 0.55] | 0.417 [0.37, 0.47] | 0.442 [0.39, 0.49] | 0.445 / 0.445 / 0.475 | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.607 [0.56, 0.66] | 0.739 [0.70, 0.78] | 0.581 [0.53, 0.63] | 0.772 [0.74, 0.81] | 0.576 / 0.610 / 0.631 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.501 [0.45, 0.55] | 0.534 [0.49, 0.58] | 0.533 [0.49, 0.58] | 0.528 [0.48, 0.58] | 0.531 / 0.529 / 0.539 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.464 [0.41, 0.51] | 0.394 [0.35, 0.44] | 0.418 [0.38, 0.47] | 0.386 [0.34, 0.43] | 0.456 / 0.400 / 0.498 | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.501 [0.45, 0.55] | 0.583 [0.53, 0.63] | 0.610 [0.56, 0.66] | 0.570 [0.52, 0.62] | 0.521 / 0.587 / 0.567 | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.602 [0.55, 0.65] | 0.619 [0.57, 0.66] | 0.600 [0.56, 0.65] | 0.649 [0.60, 0.70] | 0.487 / 0.522 / 0.578 | 1.000 | 271 / 271 |
| all 6 pooled | 0.523 [0.49, 0.56] | 0.563 [0.53, 0.60] | 0.527 [0.49, 0.56] | 0.558 [0.52, 0.60] | 0.502 / 0.516 / 0.548 | 1.000 | 1626 / 271 |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.431 [0.38, 0.48] | 0.444 [0.39, 0.49] | 0.416 [0.37, 0.47] | 0.448 [0.40, 0.50] | 0.441 / 0.441 / 0.466 | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.557 [0.51, 0.61] | 0.610 [0.56, 0.66] | 0.604 [0.55, 0.65] | 0.781 [0.74, 0.82] | 0.576 / 0.609 / 0.619 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.480 [0.43, 0.53] | 0.482 [0.43, 0.53] | 0.529 [0.48, 0.58] | 0.523 [0.47, 0.57] | 0.541 / 0.502 / 0.545 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.406 [0.36, 0.45] | 0.304 [0.26, 0.35] | 0.399 [0.35, 0.45] | 0.368 [0.32, 0.41] | 0.360 / 0.327 / 0.393 | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.500 [0.45, 0.55] | 0.570 [0.52, 0.62] | 0.688 [0.65, 0.73] | 0.606 [0.56, 0.65] | 0.572 / 0.615 / 0.613 | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.627 [0.58, 0.67] | 0.559 [0.51, 0.61] | 0.583 [0.54, 0.63] | 0.639 [0.59, 0.69] | 0.465 / 0.477 / 0.549 | 1.000 | 271 / 271 |
| all 6 pooled | 0.500 [0.46, 0.54] | 0.495 [0.46, 0.53] | 0.537 [0.50, 0.57] | 0.561 [0.53, 0.60] | 0.493 / 0.495 / 0.531 | 1.000 | 1626 / 271 |

### DF26 closed-source generators (evaluation only)

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| Grok_Imagine | 0.858 [0.82, 0.89] | 0.720 [0.67, 0.77] | 0.401 [0.35, 0.46] | 0.519 [0.47, 0.57] | 0.321 / 0.280 / 0.316 | 1.000 | 199 / 271 |
| Kling_3.0 | 0.689 [0.64, 0.74] | 0.665 [0.61, 0.71] | 0.369 [0.32, 0.42] | 0.476 [0.42, 0.53] | 0.353 / 0.254 / 0.310 | 1.000 | 198 / 271 |
| Veo_3.1 | 0.718 [0.67, 0.76] | 0.702 [0.65, 0.75] | 0.370 [0.32, 0.42] | 0.555 [0.50, 0.61] | 0.351 / 0.234 / 0.374 | 0.984 | 200 / 271 |
| Wan_2.6 | 0.622 [0.57, 0.67] | 0.637 [0.58, 0.69] | 0.532 [0.48, 0.58] | 0.581 [0.53, 0.63] | 0.533 / 0.331 / 0.574 | 0.785 | 197 / 271 |
| all 4 pooled | 0.722 [0.69, 0.75] | 0.681 [0.65, 0.71] | 0.418 [0.38, 0.46] | 0.533 [0.49, 0.57] | 0.389 / 0.275 / 0.393 | 0.936 | 794 / 271 |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real
| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| Grok_Imagine | 0.846 [0.81, 0.88] | 0.518 [0.46, 0.57] | 0.370 [0.32, 0.42] | 0.510 [0.46, 0.56] | 0.267 / 0.296 / 0.277 | 1.000 | 199 / 271 |
| Kling_3.0 | 0.586 [0.53, 0.64] | 0.436 [0.38, 0.49] | 0.307 [0.26, 0.36] | 0.412 [0.36, 0.46] | 0.209 / 0.258 / 0.180 | 1.000 | 198 / 271 |
| Veo_3.1 | 0.660 [0.61, 0.71] | 0.530 [0.48, 0.58] | 0.292 [0.24, 0.34] | 0.530 [0.48, 0.58] | 0.272 / 0.218 / 0.307 | 0.993 | 200 / 271 |
| Wan_2.6 | 0.588 [0.53, 0.63] | 0.526 [0.47, 0.58] | 0.496 [0.44, 0.55] | 0.558 [0.51, 0.61] | 0.500 / 0.349 / 0.549 | 0.877 | 197 / 271 |
| all 4 pooled | 0.670 [0.64, 0.70] | 0.503 [0.46, 0.54] | 0.366 [0.33, 0.40] | 0.502 [0.46, 0.54] | 0.312 / 0.280 / 0.328 | 0.969 | 794 / 271 |

## Plain reading
**Which models transfer?** Almost none, at the level that matters. On CoCoVideo (test 0.52 to 0.61, Jimeng 0.56 to 0.59, Vivago 0.53 to 0.56 on r2) every trained model is at or below the frozen probe of its own pool (0.53 to 0.64), and far below what metadata alone gives (0.95 to 1.00 on the test split). The best CoCoVideo number is Run D (face-only) at 0.609 [0.59, 0.63] on r2, which is within 0.03 of the scene probe (0.583). On DF26's open-weight generators pooled, all four models are 0.52 to 0.56 (CIs 0.49 to 0.60): chance. Only HunyuanVideo t2v (Run C2 0.739 and Run E 0.772 on r2; 0.610 and 0.781 on r1) stands out among open-weight sets; LTX t2v is significantly below 0.5 for C2, D and E (0.39, 0.42, 0.39 on r2). The one place a fine-tuned scene model beats the frozen probe clearly is DF26 closed-source: Run C pooled 0.722 [0.69, 0.75] against probe 0.389, Run C2 0.681 [0.65, 0.71].

**Closed generators without a metadata shortcut (Veo 3.1, Wan 2.6)?** MISMATCH with the premise for Veo: the N2 metadata-only AUC is **0.984 for Veo 3.1** (r1 0.993), (cause not diagnosed; DF26 Veo durations span 4 to 6 s, the reals 5.0 s); only **Wan 2.6** is moderate (0.785 r2, 0.877 r1). Grok and Kling are 1.000. Detection: Run C scores Veo 0.718 [0.67, 0.76] and Wan 2.6 0.622 [0.57, 0.67] on r2 (0.660 and 0.588 on r1): above chance but weak, and at the 95%-real-TPR threshold only 9% (Veo) and 4% (Wan 2.6) of the fakes are flagged (Run C Grok 24%, Kling 5%). Run C2 is 0.702 and 0.637 on r2 but 0.530 and 0.526 on r1: it did not carry to the other pixel recipe. Run D is below 0.5 on Grok, Kling and Veo (0.37 to 0.40, CIs exclude 0.5) and Run E is at chance (0.48 to 0.58). A Wan 2.6 AUC of 0.62 where the metadata is not decisive is the cleanest closed-generator evidence here, and it is modest and not robust to the pixel recipe (0.59 r1).

**Face to scene, and the reverse.** Face-trained models do not transfer to full-scene data in any useful way: Run D CoCoVideo 0.609/0.621 (r2/r1), DF26 closed 0.42 pooled; Run E 0.529/0.590, closed 0.533. Run D's CoCoVideo edge over Run C is about 0.09 on r2 (CIs disjoint) but the face probe is at 0.577 and metadata is 0.95, so it is better described as barely above the frozen-feature floor. The reverse also fails (from m24, face sets, r2): scene-only Runs C and C2 are at 0.50 and 0.51 overall on the face data (hold-out simswap 0.48 and 0.44), while Run D reaches 0.88 and Run E 0.82. Joint training (E) does not buy full-scene transfer beyond what C gets, and its face number is below D's (0.82 vs 0.88).

**Inside the noise.** On CoCoVideo test, C vs C2 (0.522 vs 0.539, CIs overlap) and C2 vs E (0.539 vs 0.529) are indistinguishable; the same for most DF26 open-weight pairs, where CIs are ±0.05. Differences of ≲0.04 here are noise (CIs are independent-bootstrap, not paired; a paired test was not run). r2 vs r1 shifts of the same model (e.g. Run C on Kling 0.689 vs 0.586; C2 on Grok 0.720 vs 0.518) are 0.10 to 0.20, about twice the CI half-width, and indicate recipe sensitivity, especially for C2. The 95%-real-TPR thresholds do not carry across datasets: real FPR on DF26 is 0.00 for C and C2 (too strict, almost nothing flagged), 0.03 to 0.11 for D and E; on the Jimeng hold-out C2 flags 82% of fakes but also 70% of reals. Thresholds from GenVidBench validation are not a usable operating point here.

## Surprises
1. Frozen probes are often significantly **below 0.5** on DF26 closed (scene probe 0.32 to 0.35 on Grok, Kling, Veo; face probe 0.23 to 0.28): closed-source fakes look more "real" to frozen CLIP features than DF26's own reals do, a consistent inversion rather than noise. Run D inherits it.
2. Run C is the only model with a signal on closed DF26 (0.72) and has none on the open-weight DF26 (0.52).
3. Metadata alone (N2 re-encoded) separates DF26 and CoCoVideo test sets at 0.95 to 1.00 in most sets (exceptions: Jimeng 0.53, DF26 Wan 2.6 0.79), so any high number on these sets must be read against it.
4. The ablation checkpoints are missing, so ablation models are not evaluated here.
