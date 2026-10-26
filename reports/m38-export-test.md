# m38: Layer 1 export test with the real checkpoint (Prompt 38 step 4) — PRELIMINARY

Checkpoint: seed 0 of the final configuration (Run G, `runs/p33_G_effort/best.pt`, step 6000), the seed with the highest validation AUC (0.8543 vs 0.8470 and 0.8406; no tie). The ASUS export code (`src/dfd/export/{fit,layer1}.py`, `src/dfd/infer`, `scripts/freeze_layer1.py`) was already in the repo when this step started, so there was no 2 h wait and no fall-back to an older export module. Code of this step: `scripts/p38_fit_eval.py`, `scripts/p38_stage_infer.py`, `scripts/p38_infer_check.py`; raw: `reports/data/m38_export_fit.json`, `reports/data/m38_infer_check.json`. The sidecar (`best.pt.layer1.json`) and the checkpoint stay in the data root.

## 1. Calibration and operating point (fit on validation only)
Fitted with `dfd.export.fit` on pooled validation embeddings, **equal weight per dataset**: GenVidBench 800, CoCoVideo 800 (no Jimeng), face 241 (the fixed validation subsets of the training runs). Temperature **T = 1.305**; operating threshold on the logit **1.456** (95% real TPR on the pooled set; fake iff logit > threshold). The logits from the export path equal the evaluation-path logits on the fit clips (max difference 0.0e+00).

Fit sets (in-sample; ECE with 15 bins on the predicted-class confidence; before = T 1, threshold 0; after = fitted):

| dataset | n | ECE before | ECE after | FPR on reals before | FPR on reals after | TPR on fakes after |
|---|---|---|---|---|---|---|
| genvidbench_val | 800 | 0.040 | 0.042 | 0.088 | 0.026 | 0.771 |
| cocovideo_val | 800 | 0.048 | 0.040 | 0.194 | 0.069 | 0.526 |
| face_val | 241 | 0.146 | 0.116 | 0.357 | 0.050 | 0.446 |
| pooled (equal weight per dataset) | 1841 | 0.064 | 0.048 | 0.227 | 0.050 | 0.598 |

**Not used in fitting** (cached evaluation logits of the same checkpoint, fitted T and pooled threshold; DF26 and the Jimeng hold-out never entered any fit):

| set | n (fake / real) | AUC | ECE, T = 1 | ECE, fitted T | FPR on reals at the pooled threshold | TPR on fakes |
|---|---|---|---|---|---|---|
| scene test_seen r2 | 3586 / 3367 | 0.940 | 0.010 | 0.033 | 0.020 | 0.764 |
| scene Mora hold-out r2 | 4000 / 1341 | 0.907 | 0.047 | 0.025 | 0.016 | 0.559 |
| CoCoVideo test r2 | 1303 / 1268 | 0.863 | 0.056 | 0.024 | 0.073 | 0.541 |
| CoCoVideo Jimeng hold-out r2 | 1000 / 975 | 0.814 | 0.151 | 0.110 | 0.280 | 0.762 |
| face test_seen r2 | 118 / 140 | 0.784 | 0.085 | 0.061 | 0.064 | 0.297 |
| face simswap hold-out r2 | 275 / 280 | 0.821 | 0.062 | 0.040 | 0.057 | 0.495 |
| DF26 open-weight pooled r2 | 1626 / 271 | 0.612 | 0.364 | 0.321 | 0.041 | 0.096 |
| DF26 closed-source pooled r2 | 794 / 271 | 0.417 | 0.491 | 0.446 | 0.041 | 0.037 |
| DF26 Grok_Imagine r2 | 199 / 271 | 0.342 | 0.321 | 0.274 | 0.041 | 0.005 |
| DF26 Kling_3.0 r2 | 198 / 271 | 0.280 | 0.334 | 0.294 | 0.041 | 0.000 |
| DF26 Veo_3.1 r2 | 200 / 271 | 0.344 | 0.312 | 0.261 | 0.041 | 0.005 |
| DF26 Wan_2.6 r2 | 197 / 271 | 0.703 | 0.113 | 0.073 | 0.041 | 0.137 |

Reading: the pooled threshold does what it was fitted for (5% false positives on the pooled validation reals) and gives 0.02 on GenVidBench, 0.06 on face, 0.04 on DF26 reals, 0.07 on CoCoVideo test; but on the **held-out Jimeng it gives 0.28**, so the operating point does not carry to an unseen generator's reals (the Jimeng reals score higher than the other CoCoVideo reals; the cause was not diagnosed). The temperature lowers the ECE on every held-out set except GenVidBench test_seen (0.010 to 0.033), but ECE stays 0.32 to 0.45 on DF26: the probabilities there are confidently wrong, not just miscalibrated. Recall at this threshold is low where the AUC is weak (DF26 open-weight 0.096, closed-source 0.037; Wan 2.6 0.137; Grok, Kling and Veo 0.00 to 0.005).

## 2. Unseen-content score (Mahalanobis distance to the nearer class mean; shared shrunk covariance fitted on the pooled validation embeddings)
Reference percentile of the score on the fit pool (in-sample): 882. AUROC for separating each unseen group (positive) from in-distribution videos (negative), two comparators: the fit pool itself (in-sample, optimistic) and a **held-out in-distribution sample** (600 GenVidBench test_seen + 600 CoCoVideo test + 258 face test_seen videos, never used in the fit):

| unseen group (positives) | n | AUROC vs the fit pool (in-sample) | AUROC vs held-out in-distribution | median score | share above the in-sample p95 |
|---|---|---|---|---|---|
| df26_closed_fakes | 794 | 0.868 | 0.605 | 792 | 0.300 |
| jimeng_fakes | 1000 | 0.494 | 0.263 | 471 | 0.052 |
| jimeng_reals | 975 | 0.711 | 0.439 | 637 | 0.160 |
| df26_open_fakes | 1626 | 0.835 | 0.574 | 763 | 0.293 |
| df26_reals | 271 | 0.832 | 0.575 | 764 | 0.280 |

In-distribution references: fit pool median 477 (share above p95 0.065); held-out in-distribution median 706 (share above p95 **0.313**).

**What it shows: the unseen-content score is not a usable detector of unseen generators here.** (1) Against the in-sample pool, DF26 closed-source fakes score 0.87, but so do DF26 **reals** (0.83) and DF26 open-weight fakes (0.84): it flags the DF26 dataset (different sources and encoding), not the closed-source generators; against held-out in-distribution videos all three fall to 0.57 to 0.60, near chance. (2) The in-sample reference is misleading: the fit pool's median (477) is far below that of held-out in-distribution videos (706), and 31% of held-out in-distribution videos exceed the in-sample p95 (5 to 7% of the fit pool does). (3) The held-out CoCoVideo generator Jimeng is **not flagged at all** (fakes 0.49 in-sample and 0.26 vs held-out, i.e. they look more typical than held-out seen videos; only 5% above the p95): a new generator in a source the model was trained on is invisible to the score. A threshold on the in-sample p95 would flag a third of ordinary seen-distribution videos and miss Jimeng. Use the score, if at all, as a coarse dataset-shift signal, and fit its reference on held-out validation embeddings rather than the fit pool.

## 3. `dfd.infer` on 800 real videos (200 each from GenVidBench, CoCoVideo, DF26, FF++/DF40)
Selection (`scripts/p38_stage_infer.py`, seeded, no model involved), each video chosen among those with a cached evaluation score: GenVidBench 100 test_seen fakes over the 7 seen generators + 100 Vript reals (the HD-VG reals sit in a nested 7z that is not extracted); CoCoVideo 100 reals + 100 fakes (80 seen-generator test fakes + 20 Jimeng); DF26 100 reals + 100 fakes (40 open-weight, 60 closed-source); FF++/DF40 100 FF++ originals + 100 DF40 fakes. The tool was run as `python -m dfd.infer <folder> --checkpoint best.pt --out ...` on the raw files (re-encode with this machine's ffmpeg/libx264, then the sampler), with the sidecar above.

| group | videos ok | max abs logit difference vs evaluation | mean | max abs p_fake difference | decision agreement | pixels bitwise equal to the stored r2 master (PSNR) | tool time per video |
|---|---|---|---|---|---|---|---|
| genvidbench | 200 / 200 | 9.5e-07 | 1.4e-07 | 5.4e-08 | 1.000 | 200 / 200 (identical, PSNR infinite) | about 0.5 s |
| cocovideo | 200 / 200 | 9.5e-07 | 1.2e-07 | 4.3e-08 | 1.000 | 200 / 200 (identical, PSNR infinite) | about 0.5 s |
| df26 | 200 / 200 | 2.4e-07 | 1.0e-07 | 4.5e-08 | 1.000 | 200 / 200 (identical, PSNR infinite) | about 0.5 s |
| ffpp_df40 | 200 / 200 | 4.8e-07 | 9.6e-08 | 6.6e-08 | 1.000 | 200 / 200 (identical, PSNR infinite) | about 0.9 s |

**All 800 videos: pixels bitwise identical to the stored masters, maximum logit difference 9.5e-07, decisions identical (100%).** This is the acceptance rule of `dfd.infer.equiv` for the same machine and encoder build. It says nothing about other machines: a different ffmpeg/x264 build shifts scores slightly (m37: cosine >= 0.998, logit shift <= 0.027). The tool flagged 5 GenVidBench videos with a warning (not diagnosed here; they still scored identically to the evaluation). Tool time was about 0.5 s per video with the model loaded while a training run shared the GPU (FF++/DF40 about 0.9 s; not investigated).

## Limitations of this test
The 800 videos have cached evaluation scores, so they test the tool's reproduction of the evaluation pipeline, not new content; the staged GenVidBench reals come from one archive (Vript); the unseen-content analysis uses the single seed-0 checkpoint; the operating point and temperature were fitted once on 1,841 validation videos.
