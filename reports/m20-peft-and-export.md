# m20 — PEFT variants (Effort/SVD, DevFD) and the Layer 1 export contract

Machine: ASUS (GTX 1660 Ti, Windows, torch 2.6.0+cu124, fp32), 2026-10-22. Everything here was built and tested on small data (the stand-in slice LocalV1 of Celeb-DF / FF++ c23 clips, and the FF++ original embeddings) so that the Mac can use it on the full data. **No number in this report is a research result; all training numbers are harness tests.**
Commits: step 1 `78b87cc`, step 2 `a1f8e07`, step 3 `eff9fc2`, step 4 `49b56ca`, step 5 `5785838`, this report in the final commit.

## 1. Summary

| Item | Result |
|---|---|
| Tests | full suite **96 passed** (70 at the start of the session; this prompt adds 14 PEFT-variant tests and 8 export tests; the other 4 came with Mac commits pulled in meanwhile, I did not check which) |
| Trainable parameters | LayerNorm-only **40,449**; Effort/SVD **74,289** (73,776 residual factors + 513 head); DevFD **1,475,073** (1,474,560 LoRA + 513 head), default settings |
| Effort | implemented from the ICML 2025 paper and the authors' official code (github.com/YZY-stack/Effort-AIGI-Detection); 48 attention matrices, one trainable singular component each |
| DevFD | **identified** with reasonable but not full confidence: Zhang et al., NeurIPS 2025, arXiv:2509.19230. No public code found. Implemented from the paper text; several details are my choices (section 4) |
| Smoke (200 steps, batch 4, fp32) | all three variants run and train without NaN; fast-mode cost versus LayerNorm: Effort about 8 % slower, DevFD about 6 % slower; VRAM peak 3.78 / 4.07 / 4.75 GiB |
| Export | `src/dfd/export/layer1.py`: embedding, decision + temperature-scaled confidence, OOD score (Mahalanobis default, energy optional), model version |
| Small-data check | temperature scaling lowers ECE (0.277 -> 0.149 on held-out Celeb-DF test, from a 92-video calibration set); OOD scores: unseen FF++ exceeds the fitting set and the held-out seen set, Mahalanobis AUROC 0.81 vs energy 0.61 |

## 2. Step 1: housekeeping
`scikit-learn` added to `pyproject.toml` (the Mac's `dfd.train.metadata_ref` imports it). Full suite: 70 passed, nothing to fix. At the end of the session the suite was re-run: 96 passed (888 s on the ASUS, GPU idle).

## 3. Step 2: Effort / SVD PEFT (`src/dfd/models/peft/effort_svd.py`)

Sources read: arXiv:2411.15633 (v4 title "Orthogonal Subspace Decomposition for Generalizable AI-Generated Image Detection"; ICML 2025) and the official `DeepfakeBench/training/detectors/effort_detector.py`. No code was copied; the details the paper does not give were taken from the official code or decided here (all in the module docstring).

What is adapted (CLIP ViT-B/16, open_clip layout from `build_backbone()`):

| Item | Value |
|---|---|
| Layers | the 4 attention projections (q, k, v, out) of all 12 blocks = **48 matrices of 768 x 768**. MLP not adapted (as in the paper). open_clip packs q, k, v in `in_proj_weight`; it is split into three 768 x 768 matrices |
| Decomposition | W = U S V^T (float64 SVD). Frozen main part = all but the last singular component; trainable residual = the smallest singular value with its singular vectors |
| Rank | n = 768, **r = 767 frozen, n - r = 1 trainable** per matrix (paper's tuned setting; the official code uses 1023 of 1024) |
| Trainable | per matrix U_res (768) + S_res (1) + V_res (768) = 1,537; x 48 = **73,776**; head 513; **total trainable 74,289** of 86,266,929 |
| Official ViT-L/14 for comparison | 24 blocks x 4 x 2,049 = 196,704 (the paper's "0.19M") — consistent with this implementation's rule |
| Regularisers | paper's L_orth and L_ksv are implemented and unit-tested but **off by default** (the paper gives no lambdas and the official code trains with cross-entropy only). `model.peft_kwargs.lam_orth/lam_ksv > 0` turns them on via `model.peft_aux_loss` |

Tests (`tests/test_peft_variants.py`): output at initialisation equals the unmodified model's to 1e-5 (random weights **and** the pretrained OpenAI weights; tolerance 1e-5, asserted); the trainable set is exactly the 48 x 3 residual tensors plus the head; frozen parameters do not move after optimiser steps; main + residual reproduces the original weight; the frozen part has rank n - k; regularisers are ~0 at init and positive after perturbation; EffortMHA matches ContiguousMHA.

Deviation from the official code that you should know: the frozen part is `W - dW` computed in float64 (equal to the top-r reconstruction up to float error) so that equality at initialisation is exact to about 1e-6.

## 4. Step 3: DevFD (`src/dfd/models/peft/devfd.py`)

**Identification.** Searched arXiv, the NeurIPS poster page and the web. The only match for the name is **DevFD: Developmental Face Forgery Detection by Learning Shared and Orthogonal LoRA Subspaces** (Zhang, Gao, Peng, Zhu, Lei; NeurIPS 2025; arXiv:2509.19230): a Developmental Mixture of Experts of LoRA modules (one Real-LoRA, one Fake-LoRA per forgery type) in the FFN of a frozen CLIP-pretrained ViT-B/16 (Appendix D.3), with an orthogonal loss between Fake-LoRAs and a label-guided localized balancing loss. Related but different papers seen: MoE-FFD (LoRA + Adapter experts on a frozen ViT). **Confidence and mismatches:** the name, the LoRA mixture-of-experts, and the ViT-B/16 CLIP backbone match. DevFD is however a *continual-learning* method (tasks arrive in sequence), not a joint-training PEFT; the paper promises code but I found no repository; the main text calls the backbone a ViT pre-trained on FF++ reals with self-blended images while the appendix says CLIP-pretrained. If you meant a different paper, this step needs redoing; the candidates are listed above.

What is implemented (full list and reasons in the module docstring): Real-LoRA (expert 0) + `n_fake` Fake-LoRAs in both FFN matrices (c_fc, c_proj) of all 12 blocks, frozen backbone, soft per-token routing, orthogonality loss between the newest Fake-LoRA and earlier ones, the balancing loss (var/mean of the label-weighted response matrix, delta 0.15, lambda 0.2 from the paper), and `set_active_fake(t)` to freeze earlier Fake-LoRAs.

| Item | Value |
|---|---|
| Layers | 24 FFN linears (c_fc 768->3072 and c_proj 3072->768 in each of 12 blocks) |
| Rank / experts | **rank 8** (my choice, the paper's rank is not in the text) x 2 experts (Real + 1 Fake) by default |
| Trainable | 24 x 2 x 8 x (in + out) = **1,474,560** LoRA + 513 head = **1,475,073** of 87,667,713 |
| Not implemented | the gradient-orthogonality term (needs a per-layer SVD of batch features) and the lambda1/lambda2 epoch schedule; the paper's scalar "response" and mixture weights are underspecified (choices 3-4 in the docstring) |

Tests: output at initialisation equals the unmodified model's to 1e-5; trainable set exactly the A and B tensors of the 24 linears plus the head; counts for two settings; the efficient routing formula equals a naive reference implementation (within 1e-5); response rows sum to 1; both auxiliary losses are finite with gradients; developmental mode produces **zero gradient on the frozen Fake-LoRA**. This last test found a real bug in my first version (the orthogonality loss leaked gradient into the frozen expert); fixed by detaching the earlier expert's factor.

## 5. Step 4: smoke runs (harness tests, not results)
200 steps, batch 4 clips x 8 frames, fp32, LocalV1 stand-in slice, no checkpoint, no eval, seed 0, one process per config (`scripts/m20_smoke.ps1`, `m20_smoke_rerun.ps1`, `m20_smoke_summary.py`; `reports/data/m20_smoke.json`; `reports/figures/m20_smoke_loss.png`). "shared lr" = config default 1e-3 for everything; "paper lr" = Effort backbone 2e-4, DevFD backbone 1e-4, head 1e-3.

| Run | Trainable | Loss 1-20 | 21-100 | 101-180 | 181-200 | fast-mode img/s (p90) | median img/s | steps in slow mode | VRAM peak |
|---|---|---|---|---|---|---|---|---|---|
| LayerNorm-only, shared lr | 40,449 | 0.695 | 0.679 | 0.658 | 0.695 | **23.6** | 6.1 | 71 % | 3,784 MiB |
| Effort, shared lr | 74,289 | 0.695 | 0.680 | 0.663 | 0.696 | 21.5 | 5.7 | 79 % | 4,072 MiB |
| Effort, paper lr | 74,289 | 0.695 | 0.680 | 0.663 | 0.698 | 21.7 | 5.7 | 70 % | 4,072 MiB |
| DevFD, shared lr | 1,475,073 | 0.708 | 0.706 | 0.706 | 0.711 | 22.3 | 21.5 | 36 % | 4,746 MiB |
| DevFD, paper lr | 1,475,073 | 0.698 | 0.682 | 0.659 | 0.703 | 22.1 | 21.4 | 36 % | 4,746 MiB |

Reading it honestly:
* **img/s is dominated by the ASUS GPU slow mode** (reports/m16-asus-gpu-diagnosis.md), not by the variant. The median differs because the DevFD runs happened to spend 64 % of their steps in fast mode and the others 21-30 %. The fair cost comparison is the fast-mode reference (90th percentile): Effort about 8 % and DevFD about 6 % slower than LayerNorm-only. At the planned ASUS rate (about 6 img/s sustained) all three are in the same slow-mode regime.
* **Loss curves are not informative:** 200 steps at batch 4 on noisy per-batch losses; all runs start at ln 2 = 0.693 (DevFD 0.695 because its logged loss includes the auxiliary term; the trainer now logs `aux_loss` separately from the next run on). Nothing here ranks the variants. The one visible signal: DevFD at lr 1e-3 does not learn in 200 steps (0.706 throughout), at lr 1e-4 it behaves like the others. Treat that as "do not use 1e-3 for the DevFD LoRAs", not as a finding.
* No NaNs; no checkpoints were written (ckpt_every 0), so resume of the new variants was not exercised by these runs.
* The first attempt of the two "shared lr" runs crashed at once because `--set optim.lr=1e-3` was parsed as a string (YAML 1.1). They were rerun without the override; `apply_overrides` in `train.py` now converts such strings to numbers.

## 6. Step 5: Layer 1 export contract (`src/dfd/export/layer1.py`)

Given a trained checkpoint (`last.pt` / `ckpt_*.pt` as written by `dfd.train.train`; the model is rebuilt from the checkpoint's own config, including `peft` and `peft_kwargs`, then its trainable tensors are loaded) it returns, per video:

| Field | Definition |
|---|---|
| `embedding` | mean over the clip's 8 frames of the adapted backbone's 512-d frame embedding (the vector the head reads) |
| `decision`, `confidence`, `p_fake`, `logit` | p_fake = sigmoid(logit / T); decision = fake if p_fake >= 0.5; confidence = probability of the decided class. **T is fitted on a held-out calibration set** (NLL minimisation over T in [0.05, 50]); the export stores T and the ECE / NLL before and after (`Layer1Exporter.calibration`, `save()` writes JSON) |
| `ood_score`, `ood_method` | config flag `Layer1Config.ood_method`: **`mahalanobis` (default)** = min over {real, fake} of the squared Mahalanobis distance of the mean-frame embedding to the class mean, one shared Ledoit-Wolf-shrunk covariance, fitted on the seen-distribution **validation** set; or `energy` = -tau log(1 + exp(logit / tau)) (the energy score of the logits [0, logit]). Higher = more out of distribution |
| `model_version` | `<git hash of the training commit (+dirty)>/<config hash>/<recipe>`, e.g. `a1f8e07/3c9d41b2/r1` (config hash = 8 hex chars over model, data, degrade, optim, seed and batch size; run name and step counts do not change it) |

**Why Mahalanobis is the default:** with a one-logit sigmoid head the energy score is a monotone function of the logit, so it measures closeness to the decision boundary; a confidently classified out-of-distribution video looks "in distribution". The class-conditional Mahalanobis distance looks at the embedding itself and does not depend on the head. The small-data check below is consistent with that (AUROC 0.81 vs 0.61) but is one surrogate, not proof; both are implemented so the full data can decide.

Unit tests (`tests/test_export_layer1.py`, 8 tests): temperature recovers a known over-confidence (true 3.0, fitted within [2.4, 3.7], ECE 0.1+ -> < 0.05), leaves a calibrated model alone, rejects tiny or one-class calibration sets; ECE basics; energy = -logsumexp and monotone; Mahalanobis separates a shifted set; version format and sensitivity; end-to-end export from a tiny checkpoint (random-init LayerNorm-only classifier, 2 frames per clip) for both OOD methods, logits identical to the model's own forward, saved JSON state carries the temperature, errors for a missing OOD-fit set and an unknown method.

### Small-data check on the stand-in slice and the FF++ originals (`scripts/m20_export_smoke.py`, `reports/data/m20_export_smoke.json`)
Frozen-CLIP mean embeddings of all 2,079 slice videos (the frozen backbone stands in for the adapted one; a logistic-regression head fitted on Celeb-DF train stands in for a trained head, C = 100). Seen distribution = Celeb-DF rows; unseen = the 584 FF++ rows of the slice and the 124 originals from `data/ff_originals_r1_embeddings.npz`.

* **Consistency:** the slice's 124 FF++ original videos versus the committed npz: minimum cosine 0.9999998, maximum abs difference 9.3e-4 (fp16 storage), so the committed file is the same representation as a fresh computation.
* **Calibration** (Celeb-DF val split halved: 92 calibration videos, 93 OOD-fit videos; test = 136 Celeb-DF test videos): fitted T = **19.7** (the linear probe on 512-d is extremely over-confident). On the calibration set ECE 0.340 -> 0.145, NLL 3.47 -> 0.64. On the held-out test set **ECE 0.277 -> 0.149**. The remaining 0.149 is an accuracy shift (calibration-set accuracy 0.64, test 0.73) that temperature scaling cannot repair; ECE with ~100-videos is itself uncertain by a few points.
* **OOD, fit on the 93-video val half** (smaller than the 512-d embedding, so in-sample scores are tiny): median Mahalanobis fit set 80.6, held-out seen test 1,304.7, unseen FF++ slice videos 1,694.7, unseen originals 1,762.8. "Unseen exceeds the fitting set" holds (AUROC 1.0), but that comparison is inflated by the over-fit; the honest one is unseen vs held-out seen: AUROC Mahalanobis 0.73 (slice) / 0.75 (npz), energy 0.56 / 0.63.
* **OOD, fit on the Celeb-DF train split (1,174 videos, n >> d, shrinkage 0.04):** median Mahalanobis in-sample 329, held-out seen val+test 781, unseen FF++ slice 1,374, unseen originals 1,390; AUROC unseen vs held-out seen **0.81 (slice) / 0.82 (npz)**; vs the fitting set 0.997; energy 0.61. So **the OOD score of the unseen-looking set exceeds that of the fitting set, and also that of held-out seen data**, and the margin depends strongly on the size of the fit set: with n < d the statistics over-fit. The full-data validation set must be much larger than 512 videos per class or the fit should use a bigger split.

## 7. Commands (both machines)
The config templates are `configs/train/smoke_local.yaml` (stand-in slice) and `configs/train/phase2_genvidbench_iid.yaml` (main run); PEFT options are `--set` overrides. Use the project's Python (ASUS: `C:\dfd-data\venvs\dfd\Scripts\python.exe`; Mac: the project environment). ASUS planning values from m16: batch 4 clips, fp32, `train.ckpt_every=250`, plan for about 6 img/s sustained, no duty cycling, do not change system settings.

```
# LayerNorm-only (LOCKED default)
python -m dfd.train.train --config <config.yaml>

# Effort / SVD (paper lr 2e-4 on the residual factors, head 1e-3)
python -m dfd.train.train --config <config.yaml> --set model.peft=effort_svd --set optim.lr_backbone=2e-4 --set optim.lr_head=1e-3 \
    [--set model.peft_kwargs.residual_rank=1] [--set model.peft_kwargs.lam_orth=0.0] [--set model.peft_kwargs.lam_ksv=0.0]

# DevFD (1e-4 on the LoRAs, head 1e-3; the paper used Adam 1e-4)
python -m dfd.train.train --config <config.yaml> --set model.peft=devfd --set optim.lr_backbone=1e-4 --set optim.lr_head=1e-3 \
    [--set model.peft_kwargs.n_fake=1] [--set model.peft_kwargs.rank=8] [--set model.peft_kwargs.lam_llb=0.2]
```
Smoke versions used `--set train.max_steps=200 --set train.ckpt_every=0 --set eval.final=false`. On Windows PowerShell write each `--set` value without quotes; paths with spaces need quoting.

Export (Python, on the Mac with the full data):
```python
from dfd.export.layer1 import Layer1Config, fit_layer1_export, iter_clip_batches
ex = fit_layer1_export(ckpt, calib=iter_clip_batches(calib_df, root), ood_fit=iter_clip_batches(val_df, root), config=Layer1Config())  # ood_method="energy" needs no ood_fit
ex.save("export/layer1_state.json")                      # temperature, ECE before/after, OOD statistics, model version
rows = ex.export(iter_clip_batches(test_df, root))       # list of dicts, one per video
```

## 8. Known gaps
* **No tuned hyperparameters** for Effort or DevFD (rank, learning rates, lambdas, tau, delta, `n_fake`); the lrs above are the papers' values (Effort 2e-4, DevFD 1e-4) used as defaults. The smoke runs say nothing about quality.
* **Effort:** regulariser weights unknown (the paper omits them, official code uses none); frozen-part SVD is recomputed on each machine from the pretrained weights, so checkpoints (which store only trainable tensors) carry about 1e-7 cross-machine differences in the frozen part; the 4-attention-matrix choice follows the paper and was not ablated; only residual rank 1 and 2 were unit-tested.
* **DevFD:** identification is not certain (section 4); implemented without public code; rank, FFN matrices, router, response scalar, mixture normalisation are my choices; gradient-orthogonality term and the lambda schedule missing; developmental (one Fake-LoRA per task) training is only unit-tested (frozen slice gets no gradient), not run end to end; frozen slices are still seen by the optimiser (use weight decay 0); the DevFD backbone here is the project's OpenAI CLIP, not the paper's FF++-pre-trained ViT; the loss logged in the smoke runs includes the auxiliary term.
* **Export:** only exercised with a tiny LayerNorm-only random-init checkpoint and with arrays from frozen embeddings; **not yet run on a trained Effort/DevFD checkpoint or on the full data**. The OOD score is untested on the full data and needs a validation set much larger than the 512-d embedding. The decision threshold is fixed at 0.5 (no operating-point choice); ECE uses 15 equal-width bins; calibration sets in the check were about 90 videos, which makes T and ECE noisy; the export does not apply the robustness variants. The FF++ originals npz holds frozen-CLIP embeddings: it is comparable to the adapted-backbone embeddings only after re-embedding with the adapted backbone.
* `train.py` change: it adds `model.peft_aux_loss(y)` to the BCE loss when a PEFT mode provides it, logs `aux_loss`, and converts numeric `--set` strings; the Mac's P20 code path is otherwise untouched (96 tests pass).

## 9. Files
`src/dfd/models/peft/effort_svd.py`, `src/dfd/models/peft/devfd.py`, `src/dfd/export/layer1.py`, `src/dfd/models/classifier.py` (peft_kwargs), `src/dfd/train/train.py` (aux loss, `--set` numbers), `tests/test_peft_variants.py`, `tests/test_export_layer1.py`, `tests/test_peft.py`, `scripts/m20_smoke*.ps1`, `scripts/m20_smoke_summary.py`, `scripts/m20_export_smoke.py`, `reports/data/m20_smoke.json`, `reports/data/m20_export_smoke.json`, `reports/figures/m20_smoke_loss.png`. Raw smoke logs (not in git): `C:\dfd-data\runs\m20_*`, `C:\dfd-data\scratch\bench\m20\`. Frozen slice embeddings cache (not in git): `C:\dfd-data\scratch\m20\slice_frozen_embeddings.npz`.
