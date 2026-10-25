# m33: Run G, Effort/SVD at scale against Run F (LayerNorm-only), Prompt 37 — ALL NUMBERS PRELIMINARY (single seed)

Code: `configs/train/p33_runG.yaml`, `scripts/eval_core.py`, `scripts/eval_xdataset.py --core`, `scripts/runf_calibration.py`, `scripts/paired_tests.py`, `scripts/m33_table.py`. Raw: `reports/data/m33_xdata.json`, `m33_calibration.json`, `m33_paired.{json,md}`, `m33_tables.md`; run dir `runs/p33_G_effort` (not in git). DF26 was evaluation-only throughout.

## Step 0: Effort on MPS
Effort runs on MPS without any code change (the SVD is done once on CPU at build time). Smoke test (50 steps, batch 8, the real mixed stream): no NaN, loss 0.693 to 0.684, 371.5 MiB, median 23.6 img/s (2.72 s/step; Run F 2.52 s/step). Equivalence at initialisation: the 512-d backbone embeddings of the Effort model and the unmodified model differ by at most **1.9e-5 absolute** on MPS (1.5e-5 on CPU) with embeddings of magnitude about 10, i.e. relative about 2e-6. That is above the literal 1e-5 but below the unmodified model's own MPS-versus-CPU difference (4.6e-5), so it is float reassociation (fused q/k/v GEMM, W_main + dW), not a defect. (The logit difference is exactly 0 only because the head starts at zero: do not read it as evidence.) 74,289 trainable = 73,776 residual factors in 48 attention matrices (rank 767 frozen + 1 trainable) + 513 head; LayerNorm gains are frozen in Effort.
`reports/m32-peft-selection.md` exists but was stopped early: one run only (LayerNorm lr 1e-3, 1,000-step validation AUC 0.887), nothing evaluated, rule not applied.

## Step 1: Run G
Identical to Run F (`diff` of the two configs: the name and `peft: effort_svd`): 3 GenVidBench + 3 CoCoVideo + 2 face clips per step, Mora, Jimeng and simswap held out, p = 0.5 live degradation, cosine with 300 warm-up steps, seed 0, validation every 1,000 steps on the same fixed subsets (800 / 800 / 241), checkpoint every 250, best by the mean of the three validation AUCs, lr 1e-3 for the adapted parameters and the head, AdamW weight decay 0.01. **Step count 6,000 (planner, 5.5 h budget: projected 18,749 s; median step 2.66 s; six validations about 470 s each). Wall time 5 h 17 min (15:42 to 20:59, 19,060 s), one attempt, no retries.** Best checkpoint step 6000.

| validation AUC at the best checkpoint (step 6000) | Run F (LayerNorm) | Run G (Effort) |
|---|---|---|
| GenVidBench (800 clips) | 0.929 | 0.934 |
| CoCoVideo (800) | 0.819 | 0.868 |
| face (241) | 0.700 | 0.760 |
| **mean (selection metric)** | **0.816** | **0.854** |

Validation was higher for G at every checkpoint (mean: step 1000 0.754 vs 0.728, 3000 0.833 vs 0.790, 5000 0.853 vs 0.814).

## Step 2 (amended: core sets only)
Evaluated: GenVidBench test_seen and Mora hold-out (r2 and r1), CoCoVideo test (r2) and Jimeng hold-out (r2, r1), DF26 per generator (r2) and pooled open / closed (r2, r1), face test_seen and simswap hold-out (r2), robustness on 500 test_seen videos. Skipped: balanced subsample, Vivago, open-world sets, DF26 per-generator r1. The frozen joint-pool probe is the Run F one (same pool, same embeddings). Cells: AUC [95% bootstrap CI, 1,000 resamples, seed 0; face sets clustered by FF++ original id]; paired Δ = AUC(G) − AUC(F) on the same videos (cluster bootstrap, 1,000 resamples, clip-sampling noise only). CoCoVideo test is seen by both F and G; Jimeng, Mora, simswap and all of DF26 are not.

# Side-by-side table (Run F, Run G, joint-pool probe)

| set | Run F (LayerNorm) | Run G (Effort) | G − F paired Δ AUC [95% CI] | joint-pool probe | metadata-only | n fake / real |
|---|---|---|---|---|---|---|
| GenVidBench test_seen r2 | 0.921 [0.91, 0.93] | 0.940 [0.93, 0.95] | +0.019 [+0.015, +0.023] (G) | 0.897 [0.89, 0.90] | 1.000 | 3586 / 3367 |
| GenVidBench Mora hold-out r2 | 0.931 [0.92, 0.94] | 0.907 [0.90, 0.92] | -0.024 [-0.029, -0.018] (F) | 0.852 [0.84, 0.86] | 0.998 | 4000 / 1341 |
| GenVidBench Mora hold-out r1 | 0.837 [0.83, 0.85] | 0.780 [0.77, 0.79] | -0.058 [-0.067, -0.049] (F) | 0.756 [0.74, 0.77] | 1.000 | 4000 / 1341 |
| CoCoVideo test r2 (seen by F and G) | 0.804 [0.79, 0.82] | 0.863 [0.85, 0.88] | +0.059 [+0.050, +0.068] (G) | 0.722 [0.70, 0.74] | 0.952 | 1303 / 1268 |
| CoCoVideo Jimeng hold-out r2 | 0.771 [0.75, 0.79] | 0.814 [0.79, 0.83] | +0.043 [+0.031, +0.053] (G) | 0.662 [0.64, 0.69] | 0.530 | 1000 / 975 |
| CoCoVideo Jimeng hold-out r1 | 0.783 [0.76, 0.80] | 0.832 [0.82, 0.85] | +0.049 [+0.039, +0.059] (G) | 0.707 [0.68, 0.73] | 0.998 | 1000 / 975 |
| DF26 HunyuanVideo_1.5_14b_i2v r2 | 0.460 [0.42, 0.51] | 0.473 [0.43, 0.52] | +0.014 [-0.025, +0.051] (noise) | 0.508 [0.46, 0.55] | 1.000 | 271 / 271 |
| DF26 HunyuanVideo_1.5_14b_t2v r2 | 0.769 [0.73, 0.81] | 0.716 [0.67, 0.76] | -0.053 [-0.086, -0.018] (F) | 0.632 [0.59, 0.68] | 1.000 | 271 / 271 |
| DF26 LTX_2.3_distilled_i2v r2 | 0.648 [0.60, 0.69] | 0.657 [0.61, 0.70] | +0.008 [-0.026, +0.044] (noise) | 0.627 [0.58, 0.67] | 1.000 | 271 / 271 |
| DF26 LTX_2.3_distilled_t2v r2 | 0.428 [0.38, 0.48] | 0.465 [0.42, 0.51] | +0.036 [-0.000, +0.074] (noise) | 0.519 [0.47, 0.57] | 1.000 | 271 / 271 |
| DF26 Wan_2.2_14b_i2v r2 | 0.716 [0.68, 0.76] | 0.709 [0.67, 0.75] | -0.007 [-0.039, +0.027] (noise) | 0.634 [0.59, 0.68] | 1.000 | 271 / 271 |
| DF26 Wan_2.2_14b_t2v r2 | 0.691 [0.65, 0.73] | 0.650 [0.60, 0.70] | -0.042 [-0.074, -0.006] (F) | 0.593 [0.54, 0.64] | 1.000 | 271 / 271 |
| DF26 open-weight pooled r2 | 0.619 [0.59, 0.65] | 0.612 [0.58, 0.65] | -0.007 [-0.033, +0.019] (noise) | 0.585 [0.55, 0.62] | 1.000 | 1626 / 271 |
| DF26 open-weight pooled r1 | 0.635 [0.60, 0.67] | 0.608 [0.57, 0.64] | -0.027 [-0.055, -0.001] (F) | 0.577 [0.54, 0.62] | 1.000 | 1626 / 271 |
| DF26 Grok_Imagine r2 | 0.468 [0.42, 0.52] | 0.342 [0.29, 0.39] | -0.126 [-0.165, -0.087] (F) | 0.254 [0.21, 0.30] | 1.000 | 199 / 271 |
| DF26 Kling_3.0 r2 | 0.290 [0.24, 0.34] | 0.280 [0.24, 0.33] | -0.009 [-0.047, +0.026] (noise) | 0.281 [0.24, 0.33] | 1.000 | 198 / 271 |
| DF26 Veo_3.1 r2 | 0.543 [0.49, 0.60] | 0.344 [0.30, 0.40] | -0.199 [-0.237, -0.161] (F) | 0.340 [0.30, 0.39] | 0.984 | 200 / 271 |
| DF26 Wan_2.6 r2 | 0.745 [0.70, 0.79] | 0.703 [0.65, 0.75] | -0.042 [-0.080, -0.004] (F) | 0.645 [0.59, 0.69] | 0.785 | 197 / 271 |
| DF26 closed-source pooled r2 | 0.511 [0.47, 0.55] | 0.417 [0.38, 0.45] | -0.094 [-0.123, -0.065] (F) | 0.379 [0.34, 0.42] | 0.936 | 794 / 271 |
| DF26 closed-source pooled r1 | 0.511 [0.47, 0.55] | 0.493 [0.45, 0.53] | -0.018 [-0.048, +0.012] (noise) | 0.325 [0.29, 0.36] | 0.969 | 794 / 271 |
| face test_seen r2 | 0.738 [0.70, 0.78] | 0.784 [0.74, 0.83] | +0.045 [+0.013, +0.077] (G) | 0.586 [0.56, 0.62] | 0.233 | 118 / 140 |
| face simswap hold-out r2 | 0.751 [0.73, 0.78] | 0.821 [0.80, 0.85] | +0.070 [+0.047, +0.092] (G) | 0.545 [0.53, 0.56] | 0.380 | 275 / 280 |

Robustness (AUC on fixed degraded copies of 500 balanced GenVidBench test_seen videos, r2):

| variant | Run F | Run G |
|---|---|---|
| clean | 0.913 [0.89, 0.94] | 0.928 [0.90, 0.95] |
| jpeg | 0.832 [0.80, 0.87] | 0.864 [0.83, 0.90] |
| blur | 0.874 [0.84, 0.91] | 0.898 [0.87, 0.93] |
| noise | 0.835 [0.80, 0.87] | 0.857 [0.82, 0.89] |
| resize | 0.884 [0.85, 0.91] | 0.909 [0.88, 0.94] |

Thresholds (val 95% real TPR: scene / coco / face): F: 0.71 / 1.40 / 1.32; G: 0.70 / 2.01 / 1.39

| set (own dataset) | F: FPR own thr / FPR scene thr / ECE | G: FPR own thr / FPR scene thr / ECE |
|---|---|---|
| face test_seen r2 (face) | 0.04 / 0.12 / 0.08 | 0.07 / 0.11 / 0.07 |
| face simswap hold-out r2 (face) | 0.05 / 0.12 / 0.08 | 0.06 / 0.18 / 0.07 |
| CoCoVideo test r2 (coco) | 0.08 / 0.14 / 0.04 | 0.05 / 0.12 / 0.05 |
| CoCoVideo Jimeng hold-out r2 (coco) | 0.22 / 0.37 / 0.17 | 0.21 / 0.40 / 0.19 |
| DF26 open-weight pooled r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.45 | 0.08 / 0.08 / 0.48 |
| DF26 closed-source pooled r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.42 | 0.08 / 0.08 / 0.50 |
| DF26 Grok_Imagine r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.23 | 0.08 / 0.08 / 0.35 |
| DF26 HunyuanVideo_1.5_14b_i2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.28 | 0.08 / 0.08 / 0.30 |
| DF26 HunyuanVideo_1.5_14b_t2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.09 | 0.08 / 0.08 / 0.13 |
| DF26 Kling_3.0 r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.35 | 0.08 / 0.08 / 0.37 |
| DF26 LTX_2.3_distilled_i2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.17 | 0.08 / 0.08 / 0.18 |
| DF26 LTX_2.3_distilled_t2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.33 | 0.08 / 0.08 / 0.32 |
| DF26 Veo_3.1 r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.20 | 0.08 / 0.08 / 0.33 |
| DF26 Wan_2.2_14b_i2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.11 | 0.08 / 0.08 / 0.14 |
| DF26 Wan_2.2_14b_t2v r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.13 | 0.08 / 0.08 / 0.18 |
| DF26 Wan_2.6 r2 (scene (no val set of its own)) | 0.09 / 0.09 / 0.08 | 0.08 / 0.08 / 0.11 |


## Plain reading
**(i) Does Effort at scale beat LayerNorm-only on held-out generators, unseen datasets and closed-source DF26?** No, not across the board; it splits by where the data comes from. Better: the held-out CoCoVideo generator **Jimeng +0.043 [+0.031, +0.053] (r2: 0.814 vs 0.771; r1 +0.049)**, the seen CoCoVideo test split +0.059, and the face side (below). Worse: the held-out GenVidBench generator **Mora −0.024 [−0.029, −0.018] on r2 and −0.058 [−0.067, −0.049] on r1** (0.907 and 0.780; still above the joint-pool frozen probe, 0.852 and 0.756; the Mora r1 gap is the largest G-negative gap in the table), and DF26 closed-source **pooled r2 −0.094 [−0.123, −0.065]** (0.417 vs 0.511): Veo 3.1 0.344 (F 0.543, Δ −0.199) and Grok 0.342 (F 0.468, Δ −0.126) go below 0.5 with CIs that exclude it, Kling stays at 0.28 (F 0.29), and only Wan 2.6 remains clearly above chance (0.703 vs 0.745, Δ −0.042 [−0.080, −0.004]). On the r1 pooled closed-source set the two are inside noise (0.493 vs 0.511). DF26 open-weight pooled: inside noise on r2 (0.612 vs 0.619, Δ −0.007) and slightly worse on r1 (−0.027 [−0.055, −0.001]); per generator the only differences outside the CI are HunyuanVideo t2v (−0.053) and Wan 2.2 t2v (−0.042), both for F. The joint-pool frozen probe is still inverted on Grok, Kling and Veo (0.25 to 0.34), as for F. Seen GenVidBench test_seen: 0.940 vs 0.921 (+0.019 [+0.015, +0.023]), a gap of the size treated as unreliable. Robustness (500 test_seen videos, jpeg / blur / noise / resize): G is 0.02 to 0.03 higher on every variant (0.864 / 0.898 / 0.857 / 0.909 vs 0.832 / 0.874 / 0.835 / 0.884); the CIs (about ±0.035) overlap.
**(ii) Does it cost anything on the face side?** No: the face side improves. Face test_seen 0.784 vs 0.738 (+0.045 [+0.013, +0.077]); simswap hold-out (a held-out method) 0.821 vs 0.751 (**+0.070 [+0.047, +0.092]**). It recovers most of the cost F paid against Run E (0.793 on the simswap hold-out): G is above E there. The false-positive rate at the scene threshold on the simswap hold-out is higher (0.18 vs 0.12; at its own face threshold 0.06 vs 0.05).
**(iii) Training and evaluation cost.** Training: 5 h 17 min against 5 h 01 min for the same 6,000 steps (+5% per step: 2.66 vs 2.52 s; Effort recomputes the effective q/k/v/out weights every forward). Trainable parameters 74,289 vs 40,449 (+84%); memory about 371 MiB for both (the MPS counter is current allocation, not peak). Evaluation forward throughput is the same (31.6 vs 31.5 img/s in the planner's probe; 75 img/s over the cross-dataset sets); the amended core evaluation took about 72 min of scoring for G (core sets 43 min, cross-dataset sets 23 min, threshold set 6 min). Not measured: inference latency of an exported model.
**(iv) Inside the noise (training-seed variation is not measured; gaps under about 0.02 are unreliable).** Unreliable: GenVidBench test_seen (+0.019), DF26 open-weight pooled r2 (−0.007), all per-generator DF26 gaps below 0.05 (Hunyuan i2v +0.014, LTX i2v +0.008, LTX t2v +0.036, Wan 2.2 i2v −0.007, Kling −0.009), DF26 closed pooled r1 (−0.018), the robustness gaps. Probably real (large against the CIs): Jimeng +0.043 / +0.049, CoCoVideo test +0.059, face simswap +0.070, Mora −0.024 / −0.058, DF26 closed pooled r2 −0.094 and its Veo and Grok parts, though a single training seed per method can move any of them by an amount I cannot bound (m29's two LayerNorm seeds differed by 0.003 on one configuration, which is not a bound for this one).
**Calibration** (r2): the thresholds are nearly the same on scene (F 0.71, G 0.70) and face (1.32, 1.39) and differ on CoCoVideo (1.40 vs 2.01). False-positive rates on reals at each dataset's own threshold: CoCoVideo test 0.05 (G) vs 0.08, Jimeng 0.21 vs 0.22, face 0.06 to 0.07 vs 0.04 to 0.05; at the scene threshold DF26 reals 0.08 vs 0.09. ECE: DF26 closed pooled 0.50 vs 0.42 (G more confidently wrong), CoCoVideo test 0.05 vs 0.04, Jimeng 0.19 vs 0.17, face 0.07 vs 0.08. The cross-dataset conclusion from m31 stands for both: a threshold set on one dataset's validation reals does not hold on a new dataset.
**(v) What this adds to the PEFT selection rule (highest mean validation AUC across seeds at the method's best lr; ties to fewest trainable parameters; pre-registered in m32 as 43b6709).** Applied to these two runs on the Run F validation protocol (mean of three seen-distribution validation AUCs, one seed each, one lr each), Effort wins clearly: 0.854 vs 0.816, a gap of 0.038, well beyond the 0.005 tie width of the rule, so there is no tie and the parameter count does not decide. Three cautions, none of which changes the arithmetic. (1) The m32 rule was written for the 1,000-step, batch-4, single-subset protocol and m32 never completed (one run); this is a different protocol with one seed each, so the rule's seed-averaging clause is not satisfied (equal seed counts of one, but no spread to compare the gap with; m29's LayerNorm spread, 0.006 on the old protocol, is far smaller than 0.038). (2) The validation sets are seen distributions with the held-out generators removed, so the criterion measures fit to what was trained on, and it rewards exactly where G is better (CoCoVideo +0.049, face +0.060 on validation); it does not see the held-out generators where G is worse (Mora, DF26 closed). Rule item 5 forbids using test sets to choose, so these results do not override the rule; they say the rule's criterion and generalisation to unseen generators can disagree for this pair. (3) On the held-out sets the evidence is split (G ahead on Jimeng and the face hold-out; F ahead on Mora and closed-source DF26), so a rule that picked on held-out generators would not pick clearly either way. The choice between a selection rule that follows validation AUC (Effort here) and one that includes a held-out-generator criterion is the open question; I did not change the rule.

## Surprising or worth checking
1. Effort loses 0.058 AUC on the Mora hold-out in r1 but 0.024 in r2: the model trained on r2 pixels degrades more on original-compression pixels, the same r1 weakness F showed against E (m31, not diagnosed).
2. Both models score the DF26 Veo and Grok clips as more real than the DF26 reals (below 0.5) and G does so more; the frozen probe does too, so this looks like a property of the features, not of the PEFT method.
3. Every number here is a single seed; the largest apparent effects (Jimeng, simswap, Mora) are the ones to repeat first with a second seed.
