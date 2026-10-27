# m40: Layer 1 final freeze (Prompt 39) — PRELIMINARY research artefact

**Frozen model: `layer1_v1` = the step-10000 best checkpoint of the 12,000-step run `p36_long_s0` (single seed 0), adopted by the ruling in `reports/m39-adoption-ruling.md` (a: +0.0327 validation AUC; b: Mora r2 +0.0029, Jimeng r2 +0.0283, simswap +0.0352; all PASS).** The previous candidate (6,000-step seed 0, tag `layer1-v1-candidate`, commit `f266067`) is kept unchanged.

## Final configuration
- Config `configs/layer1_final.yaml` with `train.max_steps=12000` (CLIP ViT-B/16, open_clip OpenAI weights; Effort/SVD: rank 767 frozen + 1 trainable in the 48 attention matrices, 74,289 trainable incl. the 513-parameter head; lr 1e-3, AdamW wd 0.01, cosine, 300 warm-up steps, batch 8 clips x 8 frames, fp32 on MPS, seed 0; live degradation p=0.5; r2 pixels). Training stream per step: 3 GenVidBench (S-N2, Mora held out) + 3 CoCoVideo (Jimeng held out) + 2 face (FF++/DF40, simswap held out). DF26 never used for training, validation, tuning or selection.
- Checkpoint: `runs/p36_long_s0/best.pt` = step 10000, validation AUC 0.8800 (GenVidBench 0.966, CoCoVideo 0.894, face 0.781). SHA-256 `5b561418cebbc4940febddc1bc2c7786564049b5a04b2be78a1d8bbe617d50c8`; frozen copy `/Users/nipunjoisa/dfd-data/frozen/layer1_v1/` (checkpoint + sidecar; not in git). Sidecar SHA-256 prefix `6df01d144539` (full hash in the manifest). Checkpoint trained at commit `f266067` per its own record.
- Calibration (refit on this checkpoint, same pooled validation sets and settings as the 6k fit: GenVidBench val 800, CoCoVideo val 800 without Jimeng, face val 241, equal weight per dataset, 1,841 clips; `dfd.export.fit`): temperature **1.354** (6k: 1.305), operating threshold **logit 1.963** = 95% real TPR on the pooled validation set (6k: 1.456); unseen-content score = Ledoit-Wolf Mahalanobis, in-sample p95 reference 883.9 (6k: 882.0). Export-path vs evaluation-path logits on the validation clips: max difference 0.0.
- Seeds: train 0, validation-subset 0, degradation 20261021. Hashes, versions and paths: `reports/layer1_freeze/layer1_v1/layer1_manifest.json`; model card: `reports/layer1_freeze/layer1_v1/MODEL_CARD.md`.

## Results: six sets x {6k seeds 0, 1, 2 (mean, range), 12k single seed}
AUC. 12k CIs: plain/cluster bootstrap, 1,000 resamples. 6k seeds from `m35`, 12k from `m36` (same sets and code).

**The six sets**

| set | 6k seed 0 | 6k seed 1 | 6k seed 2 | 6k mean | 6k range (min to max) | 12k, 1 seed [95% CI] | 12k − 6k mean |
|---|---|---|---|---|---|---|---|
| GenVidBench test_seen, r2 | 0.940 | 0.936 | 0.939 | 0.938 | 0.936 to 0.940 | 0.970 [0.966, 0.973] | +0.031 |
| GenVidBench Mora hold-out, r2 | 0.907 | 0.929 | 0.947 | 0.928 | 0.907 to 0.947 | 0.931 [0.924, 0.937] | +0.003 |
| CoCoVideo test, r2 (seen) | 0.863 | 0.858 | 0.854 | 0.858 | 0.854 to 0.863 | 0.884 [0.872, 0.896] | +0.026 |
| CoCoVideo Jimeng hold-out, r2 | 0.814 | 0.825 | 0.810 | 0.816 | 0.810 to 0.825 | 0.844 [0.827, 0.861] | +0.028 |
| face test_seen, r2 | 0.784 | 0.748 | 0.746 | 0.759 | 0.746 to 0.784 | 0.798 [0.755, 0.842] | +0.039 |
| face simswap hold-out, r2 | 0.821 | 0.815 | 0.818 | 0.818 | 0.815 to 0.821 | 0.854 [0.831, 0.879] | +0.035 |

**Further sets (same sources)**

| set | 6k seed 0 | 6k seed 1 | 6k seed 2 | 6k mean | 6k range (min to max) | 12k, 1 seed [95% CI] | 12k − 6k mean |
|---|---|---|---|---|---|---|---|
| GenVidBench Mora hold-out, r1 | 0.780 | 0.879 | 0.854 | 0.838 | 0.780 to 0.879 | 0.823 [0.810, 0.833] | -0.015 |
| CoCoVideo Jimeng hold-out, r1 | 0.832 | 0.828 | 0.797 | 0.819 | 0.797 to 0.832 | 0.826 [0.808, 0.844] | +0.007 |
| DF26 open-weight pooled, r2 | 0.612 | 0.623 | 0.628 | 0.621 | 0.612 to 0.628 | 0.620 [0.584, 0.656] | -0.000 |
| DF26 closed-source pooled, r2 | 0.417 | 0.436 | 0.464 | 0.439 | 0.417 to 0.464 | 0.483 [0.441, 0.520] | +0.044 |

Reading: the Mora hold-out delta (+0.003 on r2) is described as "not worse", not as a gain: it lies inside the 6k seed spread (0.907 to 0.947). The 12k value is above the 6k seed range on test_seen, CoCoVideo test, Jimeng r2, face test_seen (by +0.014 over the best seed, CI [0.755, 0.842] overlapping the 6k range) and simswap, and inside the range on Mora (r2 and r1) and DF26 open-weight. With one 12k seed its own spread is unknown; the held-out generators vary by up to 0.10 between 6k seeds (Mora r1), so only differences clearly outside that spread carry weight.

## Calibration at the pooled threshold (logit 1.963) and ECE after the fitted temperature (r2), 12k against the 6k fit of m38
| set | n real | FPR reals, 6k | FPR reals, 12k | detection of fakes, 6k | detection of fakes, 12k | ECE fitted, 6k | ECE fitted, 12k | AUC, 12k |
|---|---|---|---|---|---|---|---|---|
| scene test_seen r2 | 3367 | 0.020 | 0.018 | 0.764 | 0.807 | 0.033 | 0.047 | 0.970 |
| scene Mora hold-out r2 | 1341 | 0.016 | 0.010 | 0.559 | 0.548 | 0.025 | 0.020 | 0.931 |
| CoCoVideo test r2 | 1268 | 0.073 | 0.065 | 0.541 | 0.553 | 0.024 | 0.031 | 0.884 |
| CoCoVideo Jimeng hold-out r2 | 975 | 0.280 | 0.280 | 0.762 | 0.809 | 0.110 | 0.138 | 0.844 |
| face test_seen r2 | 140 | 0.064 | 0.057 | 0.297 | 0.364 | 0.061 | 0.083 | 0.798 |
| face simswap hold-out r2 | 280 | 0.057 | 0.064 | 0.495 | 0.495 | 0.040 | 0.060 | 0.854 |
| DF26 open-weight pooled r2 | 271 | 0.041 | 0.015 | 0.096 | 0.065 | 0.321 | 0.331 | 0.620 |
| DF26 closed-source pooled r2 | 271 | 0.041 | 0.015 | 0.037 | 0.031 | 0.446 | 0.416 | 0.483 |
| DF26 Grok_Imagine r2 | 271 | 0.041 | 0.015 | 0.005 | 0.005 | 0.274 | 0.250 | 0.441 |
| DF26 Kling_3.0 r2 | 271 | 0.041 | 0.015 | 0.000 | 0.000 | 0.294 | 0.295 | 0.308 |
| DF26 Veo_3.1 r2 | 271 | 0.041 | 0.015 | 0.005 | 0.005 | 0.261 | 0.238 | 0.443 |
| DF26 Wan_2.6 r2 | 271 | 0.041 | 0.015 | 0.137 | 0.117 | 0.073 | 0.062 | 0.742 |

- **Jimeng reals: 0.280 false positives at the pooled threshold** for both the 6k and the 12k fit. The figure 0.29 asked for in the model card is **not** this number: 0.29 is the 12k false-positive rate at the CoCoVideo-validation 95%-real-TPR threshold (m36), 0.42 at the scene threshold. The card states 0.28 (pooled threshold) and mentions 0.29.
- DF26 reals: 0.015 (6k: 0.041). Pooled validation reals 0.048.
- Closed-source DF26 is near chance: pooled AUC 0.483 [0.441, 0.520]; Kling 0.308, Grok Imagine 0.441, Veo 3.1 0.443, Wan 2.6 0.742; ECE 0.25 to 0.42. In every 6k seed the pooled AUC is below 0.5 (0.417 to 0.464).

## Unseen-content score: flags the dataset, not the generator
| unseen-content positives | AUROC vs held-out in-distribution, 6k | 12k | AUROC vs the fit pool (in-sample), 6k | 12k |
|---|---|---|---|---|
| df26_closed_fakes | 0.605 | 0.642 | 0.868 | 0.888 |
| df26_open_fakes | 0.574 | 0.629 | 0.835 | 0.871 |
| df26_reals | 0.575 | 0.628 | 0.832 | 0.866 |
| jimeng_fakes | 0.263 | 0.246 | 0.494 | 0.444 |
| jimeng_reals | 0.439 | 0.439 | 0.711 | 0.701 |

DF26 closed-source fakes score 0.64 against held-out in-distribution videos, but DF26 open-weight fakes score 0.63 and DF26 *reals* 0.63, i.e. the score separates DF26 from the training distribution regardless of real or fake and regardless of generator access. The held-out generator Jimeng is scored as less unseen than ordinary held-out videos (0.25). 32% of held-out in-distribution videos exceed the in-sample p95 reference. The score is not a usable new-generator alarm (same conclusion as m38, now with the 12k checkpoint).

## Export test (800 videos, `dfd.infer`, step-10000 checkpoint; same machine and encoder build)
200 videos each from GenVidBench, CoCoVideo, DF26, FF++/DF40 (the same 800 as m38): pixels bitwise identical to the stored r2 masters **800/800**; maximum |tool logit − evaluation logit| **1.43e-06** (GenVidBench 1.43e-06, CoCoVideo 9.5e-07, DF26 4.8e-07, FF++/DF40 4.8e-07); decision agreement **100%**; 5 GenVidBench videos carry `dfd.infer` warnings (all decoded and scored). `reports/data/m39_infer_check.json`.

## Reproducibility check and tags
**The freeze script's own fresh-clone check FAILED on this machine** (`python scripts/freeze_layer1.py repro-check`, `reports/data/m40_repro_check.json`; clone of commit `49f86fd5ab7d57b5822830c3ee0aa9804b3c4e3b`, the commit that holds the manifest and model card): clone PASS, fresh venv PASS (imports `dfd` from the clone), pytest FAIL, 100-step smoke training FAIL, calibration fit and 3-video `dfd.infer` FAIL (skipped because the smoke checkpoint does not exist). Causes, read from the kept logs: (1) pytest stops at collection because `tests/test_results_pack.py` imports matplotlib, which is not installed in the Mac venv; (2) the smoke stage needs `manifests/local_v1_slice.parquet` (the LocalV1 stand-in slice of the ASUS machine), which does not exist in this data root (`FileNotFoundError`), and the infer stage looks for Celeb-DF/FF++ videos under a Windows path. These are environment gaps, not a defect found in the frozen model; the script's pass criteria were not changed.

**What I ran instead on a fresh `git clone --local` of the same commit** (new directory, `PYTHONPATH` = the clone's `src`, import checked to come from the clone), same Python environment:
1. `pytest tests --ignore=tests/test_results_pack.py`: **125 passed, 15 skipped**.
2. Frozen checkpoint SHA-256 equals the manifest value (`5b561418...d50c8`).
3. `python -m dfd.infer` from the clone on 4 videos (one per source) with the frozen checkpoint and its sidecar: 4/4 ok, logits **bitwise equal** (difference 0.0) to the logits of the 800-video run made from the working repo.
This is a partial substitute: it shows the committed code plus the frozen files reproduce the export, but it does not repeat the script's training-smoke, calibration-fit or from-scratch stages.

**Tags.** `layer1-v1` is the commit that contains this report (hash in the git tag; a commit cannot contain its own hash); the commit `49f86fd5ab7d57b5822830c3ee0aa9804b3c4e3b` is the one the manifest/card were checked from, and the manifest records `git.commit` = `4e2f6ebd1a1c3996e6651857a0e0d09991526fc7` (HEAD at freeze time, 0.5 min earlier, clean tree), `checkpoint_trained_at` = `f266067`. `layer1-v1-candidate` is unchanged at `f266067ca86658d8453d0b7810f85065d6ebcf2a`.

## Limitations
One seed for the frozen checkpoint (seed spread known only for the 6k configuration, n = 3); the adoption rule was applied as stated; The rule was fixed by the project driver in chat on 26 Oct 2026 at 12:27 IST, after the long run started (11:51 IST) and before any of its results existed. It is ruled before results, not pre-registered.; the table's "6k" numbers use the seed-0..2 6,000-step runs, not 12k replicates; DF26 per-generator CIs about ±0.05; metadata-only classifiers reach 0.95 to 1.00 AUC on GenVidBench/CoCoVideo test sets, so shortcuts are not excluded; single face source; thresholds do not transfer across datasets.

Raw: `reports/data/m39_export_fit.json`, `m39_infer_check.json`, `m39_card_results.json`, `m40_table.md`; code `scripts/p38_fit_eval.py --run p36_long_s0 --key L --tag m39`, `scripts/p38_infer_check.py --run p36_long_s0 --tag m39`, `scripts/p39_card_results.py`, `scripts/m40_table.py`.

## Cross-machine check (Mac vs ASUS)
ASUS values: `reports/data/asus_infer_check.json` (commit `bdaf088`; clone of `9a1a0f2`, frozen checkpoint SHA-256 `5b561418...d50c8` and sidecar `6df01d14...` as on the Mac, `dfd.infer`, r2, CUDA). Mac: `dfd.infer` with `/Users/nipunjoisa/dfd-data/frozen/layer1_v1/best.pt`, MPS, same repo state. Only **1 of the 4 videos exists on this Mac**; nothing was fetched.

| video (ASUS id) | on this Mac | ASUS logit | Mac logit | difference | ASUS / Mac decision |
|---|---|---|---|---|---|
| FF++ original `008.mp4` (c23) | yes: `raw/ffpp/original_sequences/youtube/c23/videos/008.mp4` | -2.4017 | -2.6134 | **0.2117** | real / real (agree) |
| FF++ Deepfakes `008_990.mp4` | **missing** | 0.1743 | – | – | real (fake missed) / – |
| FF++ FaceSwap `033_097.mp4` | **missing** | 1.9102 | – | – | real (fake missed) / – |
| Celeb-DF-v2 `id0_0000.mp4` | **missing** | 1.6091 | – | – | real / – |

Missing videos: the Mac holds no FF++ manipulated_sequences and no Celeb-DF-v2. A DF40 file named `blendface/008_990.mp4` exists in the manifests, but it is a different manipulation method and encode (342x256 in the r2 master), not the FF++ Deepfakes video, so it was not used.

**Max logit difference (n = 1): 0.2117. Decision agreement: 1/1** (the only video compared is far below the threshold 1.963 on both machines). Out-of-distribution score: Mac 473.05, ASUS 512.75.
This difference is **larger than the project's cross-build acceptance gate (logit shift <= 0.05; earlier measurement <= 0.027)**. It is one video, so I cannot say how typical it is, and I have not diagnosed the cause. Candidate differences, not tested: ffmpeg/libx264 builds (below), GPU vs MPS arithmetic, decoder. I also could not confirm the Mac `008.mp4` is byte-identical to the ASUS copy (the ASUS file reports no hash); Mac SHA-256 `b2bf7a47ad63091730b9aaeeeb658fac3953af501084c3a6943cdb25513d6fe5`, 1,037,577 bytes, 640x480, 25 fps, 25.48 s.

| | Mac | ASUS |
|---|---|---|
| ffmpeg | 9.0.2 | 7.1.1-essentials_build-www.gyan.dev |
| libavcodec | 63.1.102 | 61.19.101 |
| libx264 | core 165 r3222 b35605a | core 164 r3204 373697b |
| PyAV | 18.1.0 | 18.1.0 |
| torch | 2.14.1 (MPS) | 2.6.0+cu124 (CUDA) |
| open_clip / numpy | 3.3.0 / 2.4.6 | 3.3.0 / 2.4.6 |
| python / platform | 3.11.17, macOS 26.6 arm64 | 3.11.5, Windows 10.0.26200 |
