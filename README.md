# Deepfake Detection V2 — Layer 1

**Can one CLIP-based detector, adapted with parameter-efficient fine-tuning (PEFT) and trained jointly on face-forgery video and full-scene AI-generated video, generalize to generators and domains it never saw?**

This repository holds the code, configs, splits, measurement reports and frozen-model documentation for an undergraduate research project (Dept. of Computer Science and Engineering, AI & ML, RNS Institute of Technology). It is a **feasibility study**, not a validated product. All numbers below are research measurements with the caveats stated in [Limitations](#limitations).

> **Status:** Layer 1 frozen as `layer1_v1` (research artefact). Single-seed final model; the seed spread was measured on the earlier 6,000-step configuration. No dataset or model weights are included in this repository (see [Data and licences](#data-and-licences)).

---

## Contents
- [Summary](#summary)
- [Research question and claims](#research-question-and-claims)
- [Data](#data)
- [Method](#method)
- [Evaluation protocol](#evaluation-protocol)
- [Results](#results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Reproducing the work](#reproducing-the-work)
- [Data and licences](#data-and-licences)

---

## Summary

- **Model:** CLIP ViT-B/16 (OpenAI weights via `open_clip_torch` 3.3.0) with Effort/SVD PEFT, full-frame 224×224 input, 8 uniformly sampled frames per video, mean-pooled embedding and a linear head.
- **Training data:** GenVidBench-143k (full-scene AI video), CoCoVideo-26K (full-scene commercial-generator video) and DeepFake-40 (DF40) face-forgery video plus FF++ originals. Each training step mixes scene, CoCoVideo and face clips.
- **Held-out tests:** one GenVidBench generator (Mora), one CoCoVideo generator (Jimeng) and one face-swap method (SimSwap) were never used for training, tuning or selection. DF26 (recent talking-head video from open-weight and closed-source generators) is evaluation-only.
- **Headline result (frozen `layer1_v1`, 12,000-step run, one seed):** AUC **0.970** on the seen GenVidBench mix, **0.931** on the held-out Mora generator, **0.884** on seen CoCoVideo, **0.844** on held-out Jimeng, **0.854** on held-out SimSwap faces.
- **Main negative result:** on closed-source DF26 generators the detector is at or below chance (pooled AUC 0.483; Kling 0.31, Veo 3.1 0.44, Grok Imagine 0.44). Wan 2.6 is the only clearly positive closed-source generator (0.74).
- **Claim B** (transfer across the face / full-scene boundary on real AI video) is **not established**. Only a pilot with an earlier, smaller configuration was run for the cross-boundary question, and the evidence is mixed.

---

## Research question and claims

The project started from a measured gap: state-of-the-art detectors lose much of their accuracy when moved from academic benchmarks to in-the-wild content (Deepfake-Eval-2024), so in-distribution accuracy alone is not evidence of a working detector. The project therefore frames the goal as **measuring generalization under an audited protocol**.

- **Claim A (background, to be re-tested):** unifying face-forgery and full-scene training does not cost accuracy in either domain. Closest prior evidence is UNITE (CVPR 2025), which trains on FF++ plus GTA-V game footage and tests one direction only. The project treats Claim A as plausible background, not as established for CLIP with PEFT on real AI video.
- **Claim B (central empirical question):** a representation trained on synthetic media generalizes across manipulation types and unseen domains, specifically across the face-forgery / full-scene boundary on real AI-generated video, via lightweight PEFT.

**Shortcut audit as part of the question.** The project also asks whether the measurement itself can be trusted. Container metadata (resolution, fps, duration, bitrate, codec) alone predicts real vs. fake at AUC 0.98–1.00 on most GenVidBench and CoCoVideo splits, so every result is reported next to a metadata-only reference line.

---

## Data

No dataset files are included in this repository. Splits, sample-ID lists and exclusion lists are tracked; videos are not.

| Role | Source | Notes |
|---|---|---|
| Training, full-scene (primary) | **GenVidBench-143k** | Labelled set: 141,995 videos (33,547 real, 108,448 fake) from eight generators in two pairs. Pair 1 (real: Vript; fake: ModelScope, Pika, Text2Video-Zero, VideoCrafter2) and Pair 2 (real: HD-VG-130M; fake: CogVideo, Mora, MuseV, SVD). Training uses an S-N2 subset of 52,000 videos. **Mora is held out.** |
| Training, full-scene (secondary) | **CoCoVideo-26K** | 13 commercial generators with semantically aligned real–fake pairs. **Jimeng is held out.** |
| Training, face | **FF++ originals** + **DF40** full-frame face-swap / reenactment methods | Only full-frame DF40 methods are used; face-sized crops are excluded because the input is the full frame. **SimSwap is held out.** |
| Evaluation only | **DF26** (271 real and 2,420 generated 1280×720 talking-head clips from 7 generators, open-weight and closed-source) | Gated Hugging Face release; never used for training, validation, tuning or selection. |

**Why the chosen held-out generators matter.** The two GenVidBench pairs use disjoint generators and disjoint real sources, so holding out a generator also holds out its real source. Jimeng is the only CoCoVideo set where metadata alone is near chance (metadata-only AUC 0.53 at re-encoding r2); the face sets are also near or below chance on metadata.

---

## Method

### Preprocessing (recipes r1 and r2)
- **r1 (original files):** 8 frames by `np.linspace(0, N-1, 8, dtype=int)` over the decoded frames, whole frame stretched to 224×224 with PIL bicubic. No letterboxing, no crop.
- **r2 (re-encoded, used by the final model):** each video is re-encoded first with `fps=24`, short side 256 (aspect kept), H.264 CRF 23, yuv420p, audio dropped. The same r1 sampler is then applied. r2 removes resolution, fps and compression-history differences but not duration or bitrate.
- Frames are stored as a clean pixel master. Degradation (JPEG, blur, noise, resize) is applied **live** in the data loader with a logged seed per sample, at probability 0.5.

Recipes are versioned (`extraction_recipe_version`). Any change to r1 is a new recipe, never an overwrite. Configs: [configs/extraction.yaml](configs/extraction.yaml), [configs/datasets.yaml](configs/datasets.yaml).

### Model
- **Backbone:** CLIP ViT-B/16, OpenAI weights, frozen except for PEFT parameters.
- **PEFT:** Effort (SVD-based). Each of the 48 attention weight matrices is decomposed by SVD; 767 components stay frozen and one is trainable. The full model has 74,289 trainable parameters, including the 513-parameter head.
- **Head:** mean over the 8 per-frame embeddings, then a linear classifier. The module exposes a 512-d embedding, a calibrated probability and an unseen-content score.

**PEFT selection.** LayerNorm-only PEFT was compared with Effort/SVD. Effort was chosen on mean best-checkpoint validation AUC before any seed runs were made ([reports/m34-final-config.md](reports/m34-final-config.md)). Full fine-tuning was rejected up front.

### Training
- Optimizer AdamW (lr 1e-3, weight decay 0.01), cosine schedule with 300 warm-up steps, batch of 8 clips × 8 frames, fp32.
- Each step draws **3 scene (GenVidBench) + 3 CoCoVideo + 2 face clips**.
- Training backpropagates through a live CLIP forward pass on every step. PEFT is never trained on cached embeddings.
- Checkpoints every 250 steps; the best checkpoint is selected by mean validation AUC across the three validation domains.
- Final run: 12,000 steps (plateau reached); the selected checkpoint is step 10,000.

---

## Evaluation protocol

- **Axes reported separately:** seen mix; generator held out within a pair; whole-pair held out; real-source held out; cross-domain (face ↔ scene); cross-generator within DF26.
- **Metric:** ROC AUC with 95% cluster bootstrap CIs (1,000 resamples).
- **Seed variation:** the earlier 6,000-step configuration was trained with three seeds. Paired per-video AUC differences were used to separate model-seed effects from clip noise.
- **Baselines:**
  - frozen CLIP embeddings + logistic regression trained on the same pool (a probe with no PEFT);
  - metadata-only gradient-boosted trees on width, height, duration and bitrate (shortcut reference).
- **Robustness:** fixed degraded copies of 500 balanced test videos (JPEG, blur, noise, resize).
- **Calibration:** temperature scaling; operating threshold at 95% real TPR on the pooled validation set; ECE and false-positive rate on reals reported per set.
- **Discipline:** validation subsets are pinned to a seed; DF26 is excluded from every fit, threshold and selection step; the adoption rule for the 12k run was fixed before its results existed (recorded in the report, though not pre-registered).

---

## Results

### Frozen model `layer1_v1` (12,000-step run, step 10,000, seed 0)
AUC with 95% CI (cluster bootstrap). The right-hand column is the 6,000-step configuration over three training seeds (mean, range), shown for comparison.

| Set | `layer1_v1` (12k, 1 seed) | 6k config, 3 seeds: mean (range) |
|---|---|---|
| GenVidBench test (seen), r2 | 0.970 [0.966, 0.973] | 0.938 (0.936 to 0.940) |
| GenVidBench Mora hold-out, r2 | 0.931 [0.924, 0.937] | 0.928 (0.907 to 0.947) |
| GenVidBench Mora hold-out, r1 | 0.823 [0.810, 0.833] | 0.838 (0.780 to 0.879) |
| CoCoVideo test (seen), r2 | 0.884 [0.872, 0.896] | 0.858 (0.854 to 0.863) |
| CoCoVideo Jimeng hold-out, r2 | 0.844 [0.827, 0.861] | 0.816 (0.810 to 0.825) |
| CoCoVideo Jimeng hold-out, r1 | 0.826 [0.808, 0.844] | 0.819 (0.797 to 0.832) |
| Face test (seen), r2 (258 videos) | 0.798 [0.755, 0.842] | 0.759 (0.746 to 0.784) |
| Face SimSwap hold-out, r2 (555 videos) | 0.854 [0.831, 0.879] | 0.818 (0.815 to 0.821) |
| DF26 open-weight pooled, r2 | 0.620 [0.584, 0.656] | 0.621 (0.612 to 0.628) |
| DF26 closed-source pooled, r2 | 0.483 [0.441, 0.520] | 0.439 (0.417 to 0.464) |

Per-generator DF26 AUCs (r2) for the 12k model: open-weight Hunyuan 1.5 i2v 0.483 / t2v 0.731, LTX 2.3 i2v 0.670 / t2v 0.481, Wan 2.2 i2v 0.730 / t2v 0.627; closed-source Wan 2.6 0.742, Grok Imagine 0.441, Veo 3.1 0.443, Kling 3.0 0.308. Per-generator spreads across the 6k seeds are wide (0.01–0.10), so only the closed-source ordering above is stable in sign.

Robustness on 500 balanced GenVidBench test videos (r2): clean 0.959, JPEG 0.868, blur 0.907, noise 0.857, resize 0.920 (12k). The 6k seed means were 0.928 / 0.865 / 0.893 / 0.847 / 0.905.

### What is established vs. not
**Established (gap larger than the measured seed spread):**
1. Fit to the seen distributions is stable across seeds. GenVidBench test varies 0.936–0.940 across the three 6k seeds; CoCoVideo test 0.854–0.863; robustness variants within 0.007–0.016.
2. The PEFT model beats the frozen joint-pool probe on CoCoVideo test (0.858 vs 0.722 at 6k), Jimeng (0.816 vs 0.662 r2), Mora hold-out (0.928 vs 0.852 r2), face test (0.759 vs 0.586) and SimSwap (0.818 vs 0.545).
3. Held-out CoCoVideo generator Jimeng is detected at 0.81–0.83 (6k, r2) and 0.84 (12k), with no metadata shortcut at r2 (metadata-only 0.53).
4. Closed-source DF26 pooled AUC is below 0.5 in every 6k seed (0.417–0.464 on r2). Kling, Grok and Veo rank the closed-source clips as more real than the DF26 reals. This is inverted ranking, not noise.

**Not established:**
1. The 12k run has one seed; its own seed spread is unknown. Only the 6k configuration has a measured spread (n = 3).
2. Effort vs. LayerNorm-only on the held-out Mora generator: the earlier one-seed gap was inside the Effort seed range (0.907–0.947 on r2), so it is not a method difference.
3. Any per-generator ranking on DF26. Per-generator spreads across seeds are 0.01–0.10, with CIs of about ±0.05.
4. Whether closed-source DF26 is detected at all. Only Wan 2.6 is clearly positive.

### Calibration
At the pooled operating threshold (logit 1.963, 95% real TPR on the pooled validation set), `layer1_v1` gives false-positive rates on reals of 0.018 (GenVidBench test), 0.010 (Mora hold-out), 0.065 (CoCoVideo test), **0.280 (Jimeng)**, 0.057 (face test), 0.064 (SimSwap) and 0.015 (DF26 reals). Thresholds do not transfer across datasets: the 95%-real-TPR threshold from one dataset's own reals gives the target 5% only on that dataset. After temperature scaling, DF26 closed-source pooled ECE is 0.42 (Kling, Grok and Veo 0.24–0.30; Wan 2.6 0.06), so these scores are confidently wrong.

### Cross-boundary pilot (Claim B, earlier configuration, single seed)
This pilot used LayerNorm-only PEFT for 2,000–3,200 steps, not the final configuration. It is evidence for the question, not for `layer1_v1`.

| Model (training data) | GenVidBench Mora hold-out (AUC) | SimSwap face hold-out (AUC) | Face test (AUC) |
|---|---|---|---|
| Scene-only (Run C) | 0.942 | 0.481 | 0.514 |
| Face-only (Run D) | 0.543 | 0.862 | 0.742 |
| Joint (Run E) | 0.944 | 0.793 | 0.715 |

Scene-only training does not transfer to faces (near chance). Face-only training does not transfer to held-out scene generators. Joint training keeps the scene hold-out (no measured cost) but gives up accuracy on SimSwap relative to face-only (0.793 vs 0.862). Claim B remains open. See [reports/m23-claim-b-scene-to-face.md](reports/m23-claim-b-scene-to-face.md) and [reports/m24-claim-ab-pilot.md](reports/m24-claim-ab-pilot.md).

### Reproducibility checks
- **Export path:** the frozen checkpoint's inference tool reproduced evaluation-path logits with a maximum difference of 1.4×10⁻⁶ on 800 videos (200 each from GenVidBench, CoCoVideo, DF26 and FF++/DF40; same machine), with 100% decision agreement.
- **Cross-machine (CUDA vs. MPS):** on the one video both machines could read, the logit differed by 0.21 (decision agreed). This is larger than the project's 0.05 gate, and its cause was not diagnosed. Outputs are reproducible within one encoder build, not across builds.
- **Fresh-clone freeze check:** the full automated check failed on environment gaps (a missing plotting dependency in the test stage and a missing local slice manifest), not on the model. A partial check passed: a fresh clone's test suite (125 passed, 15 skipped, excluding the one failing module) and a bit-exact logit match on 4 videos.

Reports: [reports/m35-layer1-final-results.md](reports/m35-layer1-final-results.md) (6k, three seeds), [reports/m36-long-run.md](reports/m36-long-run.md) (12k run), [reports/m40-final-freeze.md](reports/m40-final-freeze.md) (freeze), [model card](reports/layer1_freeze/layer1_v1/MODEL_CARD.md).

---

## Limitations
- **Preliminary:** the final model is one seed. The seed spread was measured only for the 6,000-step configuration (n = 3).
- **Closed-source generators:** DF26 closed-source is at or below chance on average. Kling, Grok and Veo are inverted; these are not measured as detected.
- **Shortcuts remain:** metadata-only classifiers reach 0.95–1.00 AUC on GenVidBench, CoCoVideo test and DF26 open-weight. r2 removes resolution and fps cues but not duration, so shortcut exposure is reduced, not excluded.
- **Single face source:** face data is FF++ originals with DF40 forgeries. The face validation set has 241 clips, and the SimSwap hold-out is one method.
- **Thresholds and calibration do not transfer** across datasets (see Calibration). The unseen-content score flags the DF26 dataset, not the generator, so it is not a usable new-generator alarm.
- **Input:** the frame is stretched to 224×224 (no letterboxing or crop). Native-resolution processing may recover accuracy on high-resolution video; this was not tested.
- **Recipe sensitivity:** r1 (original compression) numbers vary much more across seeds than r2 (Mora r1 spread 0.10 vs. 0.04 on r2).
- **Claim B is not established**, and Claim A is background only.
- **Not a product.** Layer 2 (an orchestration platform) is out of scope until Layer 1 is frozen, and it is not in this repository.

---

## Repository layout
- `src/dfd/`: model, sampler, training, evaluation, calibration, inference tool (`dfd.infer`).
- `scripts/`: training launchers, evaluation, data building, freeze and reproducibility check.
- `configs/`: final config ([configs/layer1_final.yaml](configs/layer1_final.yaml)), recipes, dataset definitions, per-run configs. `configs/paths.example.yaml` is the local-path template.
- `splits/`: split files (IDs and roles only).
- `reports/`: one measurement report per task (`mNN-*.md`), data outputs under `reports/data/`, freeze manifests and model cards under `reports/layer1_freeze/`.
- `docs/`: the locked decision record and data-preparation spec. [docs/layer1_context.md](docs/layer1_context.md) is the source of truth for decisions and datasets; [docs/corrections.md](docs/corrections.md) records later corrections and should be read before older text.
- `docs/LAYER1_USAGE.md`: inference tool usage.
- `tests/`: unit and integration tests.
- `research/paper_analysis/`: literature analyses that motivated the design.

---

## Reproducing the work

Requires Python 3.10 or later, ffmpeg built with libx264, and a GPU (CUDA or Apple MPS) or CPU.

```bash
git clone <this-repo>
cd dfd-v2
python -m venv .venv && source .venv/bin/activate
pip install -e .                     # torch is unpinned; install the build for your platform first
cp configs/paths.example.yaml configs/paths.yaml   # set data_root (gitignored)
pytest tests
```

Dependencies pinned for consistency: `open_clip_torch==3.3.0`. PyTorch is left unpinned because CUDA and MPS builds differ.

**Inference (requires a checkpoint and its sidecar, which are not in this repository):**
```bash
python -m dfd.infer clip.mp4 --checkpoint <ckpt.pt> --out out.json
python -m dfd.infer videos/ --checkpoint <ckpt.pt> --out out.json --log progress.txt
```

**Training (requires the datasets, obtained under their own terms):**
```bash
scripts/train_with_retries.sh configs/layer1_final.yaml --set name=... --set seed=0
```

Each run writes its checkpoints and reports under the data root, never into git (`/runs/`, `/checkpoints/`, `*.pt`, `*.parquet` are ignored).

---

## Data and licences
This repository contains no videos, no model weights and no training data, and it should not be used to redistribute any of them. Obtain each dataset under its own terms:

- **GenVidBench-143k:** check the dataset's terms.
- **CoCoVideo-26K:** EULA with no redistribution; a signed licence is required from the authors.
- **DF40:** CC BY-NC 4.0 (noncommercial).
- **FaceForensics++:** its Terms of Service apply.
- **DF26:** gated on Hugging Face, evaluation only. The closed-source generators are evaluation-only in all cases.

Because several of these licences are noncommercial or prohibit redistribution, **this project is for research use only**. Check the terms before reuse.
