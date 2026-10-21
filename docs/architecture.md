# DEEPFAKE DETECTION V2

## Current Architecture — Detailed Explanation

**Companion document to:** Layer 1 Project Context Document (v4.4), Section 8. That section states the architecture as a labelled diagram; this document explains **why each component is what it is** — the evidence behind each choice, what was considered and rejected, and exactly what remains open.

**Team:** Nipun Joisa · Prathyush Rao · Rahul R · Rajath Maiya — RNS Institute of Technology, Dept. of CSE (AI & ML) · Guide: Dr. Ramesh Babu H. S.

**Date: 20 October 2026 (v1.3; v1.2 14 October 2026; originally 19 September 2026)**

# Correction C-1 (v1.1)

**What changed.** Version 1.0 described an architecture that caches embeddings once and trains PEFT on them. That cannot work: LayerNorm tuning, Effort/SVD and DevFD all change parameters *inside* the backbone, so training runs a live CLIP forward-and-backward pass on every step. The persistent cache is therefore the **pixel-tensor cache**, and embeddings are derived from it per checkpoint (valid for frozen-backbone work only: the DF40 ViT-L/14 baseline, the origin probe on frozen CLIP, and Phase 2’s temporal head over the finished Phase 1 backbone). The degradation decision (6A.3) was reopened for the same reason and has since been ruled: live degradation on cached clean pixels (Section 2.6). The diagram below is redrawn to show this.

# Full Architecture, Exploded

<img src="media/rId22.png" style="width:5.83333in;height:8.75in" />

The remainder of this document walks the diagram top to bottom, one stage at a time.

# 1. Input

Video from three training sources — DF40 (face-forgery), GenVidBench-143k (full-scene), CoCoVideo-26K (full-scene, paired) — plus a set of evaluation-only sources that never enter training: RedFace, DigiFakeAV, DiffFace-Edit, Deepfake-Eval-2024, RobustSora, and AIGVDBench. This asymmetry is deliberate: only three sources are ever trained on, so that a strong result on the much larger evaluation set is genuine evidence of generalization rather than a a product of having trained on everything available.

# 2. Preprocessing

Status: structure locked; the normalisation question is resolved in v4.4 — no pixel-level normalisation, shortcut controlled by the audit.

## 2.1 Full-frame input, not face crops

The model receives the entire frame, never a cropped face region, even for face-forgery samples where a face detector could easily provide a tight crop. This is not a simplification — it is a direct defence against a specific failure mode. If face-forgery samples arrived as tight crops and full-scene samples arrived as wide frames, the model could learn “is this a face crop?” as a proxy for which domain a sample belongs to, and score well on domain-membership without learning anything about forgery evidence at all. UNITE’s own diagnosis of **attention collapse** — where cross-entropy training alone causes attention heads to converge almost entirely on face regions regardless of where manipulation actually occurs — is the direct evidence behind this decision.

## 2.2 Frame extraction recipe

Eight frames per video, uniformly sampled across duration, resized to 224×224. This is GenVidBench’s own recipe, deliberately adopted across *all three* training datasets rather than only GenVidBench — DeepfakeBench’s central finding is that inconsistent preprocessing invalidates cross-dataset comparison, so using one recipe everywhere is what makes the project’s cross-domain claim measurable at all, not an arbitrary standardisation.

## 2.3 Ordered, timestamped extraction

Frames are stored as an ordered sequence with timestamps, not as an unordered set. This costs nothing today and is specifically what keeps the temporal-modelling question (Section 5 below) open for Phase 2 without requiring any dataset to be re-extracted, whichever way that question resolves.

## 2.4 Duration/resolution/watermark normalisation — corrective, not cosmetic

This step exists because of two specific findings, not general good practice. VidGuard-R1 documented that GenVideo and GenVidBench contain duration and resolution differences that correlate with the real/fake label strongly enough that a classifier using *only* that metadata reaches over 96% accuracy — meaning an unnormalised pipeline risks a model that has learned nothing about visual content. RobustSora documented a second, independent shortcut: commercial generators’ visible watermarks, which a detector can key on instead of any visual forgery evidence. This preprocessing step is the direct countermeasure to both. Measured in October 2026 on a 2,800-video slice (Context Document Section 5.7): container metadata alone separates real from fake with AUC 0.98 to 1.00 on every split, but frame rate and duration cannot be seen in a single frame, and re-scaling every video to a common resolution or re-encoding it with a common codec changed the frozen-CLIP signal by only 0.01 to 0.05.

## 2.5 Face detection retained as metadata only

A face detector still runs on every frame, but its output — a bounding box — is stored as a manifest field, never used to crop the model’s input. This costs nothing at extraction time and preserves the option for future spatial-localisation work without reopening the shortcut risk that full-frame input (Section 2.1) exists to close.

## 2.6 Degradation handling (6A.3 — LOCKED, Option 2)

The NTIRE 2026 degradations — JPEG compression, blur, noise, resize — are applied to pixels *before* the backbone sees them. v1.0 resolved this by precomputing five cached variants per sample, on the premise that training would run on cached embeddings and so could not apply live augmentation. Correction C-1 withdraws that premise: PEFT training runs the live backbone on cached pixel tensors every step, so degradation can equally be applied to the clean cached pixels at load time. The two options — precompute five variants, or keep a clean master and degrade live — and their storage consequences are set out in the Data Preparation Specification, Section 5. The team ruled on 14 October 2026 for live degradation (Option 2): the clean pixel cache is the only stored master, the degradations run in the dataloader on the CPU, and the CPU cost on the ASUS is measured on the slice before the full cache is built (contingency if it starves the GPU: a small precomputed variant set for the ASUS working subset only). Fixed degraded copies of the evaluation sets are kept so robustness numbers are exactly reproducible.

Resolved in v4.4: the exact normalisation method is no pixel-level normalisation. Recipe r1 (a whole-frame 224×224 stretch) stays, and the duration / frame-rate / resolution / watermark correlation is controlled through the audit rather than by re-processing pixels: the metadata-only AUC is reported as a reference line next to every result, hold-outs are reported separately within and across GenVidBench’s pairs, and a fixed sampling window plus relative timestamps for any temporal module are candidates for a later recipe r2 (Phase 2). A common re-encode is kept only as an optional re-encoded evaluation axis.

# 3. Backbone — CLIP ViT-B/16

**Status: locked.**

## 3.1 Why a CLIP backbone at all

Ojha, Li & Lee’s UnivFD paper supplies the mechanism, not just an observation: a classifier trained end-to-end for real/fake classification develops what they call the **sink-class problem** — the fake class becomes a narrow region defined by one generator family’s specific fingerprint, while the real class becomes a diffuse catch-all that silently absorbs anything lacking that fingerprint, including fakes from a generator the model has never seen. Classifying instead inside a **frozen** CLIP feature space — never trained to separate real from fake — avoids this dynamic because the representation was never given the chance to specialise on one generator’s fingerprint in the first place. This is not a marginal improvement: CLIP-pretrained encoders qualitatively outperform ImageNet-supervised encoders of equal or greater size on this exact generalization test, not merely by a larger margin.

## 3.2 Why ViT-B/16, not ViT-L/14

DF40’s own backbone ablation (Section 5.4 of that paper) found CLIP-large “generally outperforms” CLIP-base — a real, if modest, accuracy trade-off, accepted here specifically for hardware feasibility on a 6 GB GPU. This justification is sourced to DF40 deliberately, correcting an earlier draft of this project’s reasoning that mistakenly attributed it to UnivFD — UnivFD’s own backbone comparison never tests CLIP ViT-B/16 at all, only CLIP ViT-L/14, CLIP ResNet-50, and ImageNet-pretrained (not CLIP-pretrained) variants.

## 3.3 The zero-cost validation of that trade-off

Rather than accepting DF40’s general finding on faith, this project runs DF40’s own released CLIP ViT-L/14 checkpoint — used in NTIRE 2026 by submission ZEKE with no training or fine-tuning at all — directly on its own evaluation suite. This produces an empirical, project-specific measurement of the ViT-B/16-vs-L/14 gap at zero training cost, rather than relying on a number computed in a different paper’s setting.

# 4. Adaptation — PEFT, a Three-Way Ablation

**Status: LayerNorm-only locked as the default; the choice among three candidates is an open, planned ablation, not yet a research result.**

## 4.1 Why parameter-efficient fine-tuning, and not full fine-tuning

GenD’s controlled ablation is the direct evidence here, and its shape matters as much as its numbers: mean cross-dataset AUROC across 14 benchmarks went from 76.0% (frozen backbone, linear probe only) to 90.3% with LayerNorm-tuning, to 91.2% with LayerNorm-tuning plus a hypersphere-shaped embedding — while **full fine-tuning scored 56.8%, the worst setup tested**, worse even than doing nothing but a linear probe. Full fine-tuning is not merely suboptimal; it actively recreates the sink-class dynamic Section 3.1 describes, because it gives the network enough free capacity to specialise hard on the training generators’ fingerprints. LoRA at rank 1 scored 91.9% but showed early signs of overfitting. LayerNorm-tuning — adjusting roughly 0.03% of the backbone’s parameters — gave the most stable training dynamics of everything GenD tested.

## 4.2 The three candidates

- **LayerNorm-only tuning (default):** the recipe above, GenD’s best-evidenced stable option.
- **Effort (SVD-based PEFT):** the backbone used by TCD VISION in NTIRE 2026, and — the specific reason it is cheap to evaluate here — already implemented inside DeepfakeBench, the evaluation framework this project has already adopted. No new framework integration is required to test it.
- **DevFD’s shared-plus-orthogonal LoRA subspaces:** designed for a different but related problem — incorporating new generators over time without retraining from scratch or forgetting old ones — and adopted here as a candidate specifically because its subspace structure offers a concrete mechanism for the mixed paired/unpaired training-data problem (Section 6.2 below), not only for the adaptation-efficiency question.

This three-way comparison is a planned Phase 1 ablation. Nothing about which recipe wins is assumed by naming LayerNorm-tuning as the default — it is the default because it is currently best-evidenced, not because the question is closed. Because all three recipes modify parameters inside the backbone, each runs as live-backbone training on cached pixel tensors; none of them can be trained from cached embeddings.

# 5. Shared Representation — Two Outputs Preserved Together

**Status: locked.**

The backbone’s output is kept in two forms simultaneously: the **pooled CLS token** (a single vector summarising the whole frame, which is what GenD, UnivFD, and Forensics Adapter all use for classification) and the **full spatial feature map** (a vector per spatial location, discarding nothing about *where* in the frame something was found).

This dual preservation is a deliberate design decision made now, not deferred, for a specific reason: a pooled token has already thrown away spatial information that cannot be recovered later. Any future localisation capability — a spatial heatmap, a region-level anomaly signal in the style of DeMamba’s architecture — needs the feature map, and retrofitting that requirement onto a pipeline that only ever kept the pooled token would mean re-running the backbone over the entire dataset again. Keeping both outputs in the model’s forward pass costs nothing at training time, and because the pixel-tensor cache is the persistent artifact, the feature map can always be recomputed from it on demand — so it never has to be stored in advance (a full feature map is roughly 600 KB per frame in fp32, far larger than the pooled token), and future localisation work stays an addition rather than a redesign.

# 6. Temporal Component — the Open Question

**Status: TBD. This is the single most contested architectural decision in the project, by its own literature’s own account.**

Four sources in this project’s review disagree with each other, not just with a hypothetical baseline:

| Source      | Position                                                                                                                                                                                                                             |
|-------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| GenD        | Frame-level softmax averaging across sampled frames **outperformed** their own tested temporal-attention variant — simpler was better, in their setting.                                                                             |
| DeMamba     | Removing their temporal module caused the **largest ablation collapse in their entire paper** (F1 dropping from 0.9020 to 0.7662), concentrated most severely on the hardest generators.                                             |
| UNITE       | Accuracy improved steadily as sampled frames increased from 1 to 64, achieved through **attention**, not a dedicated temporal module — a third position, distinct from both of the above.                                            |
| VidGuard-R1 | Temporal signal matters enough to build dedicated reinforcement-learning reward structures around it — but at a different architecture level (MLLM plus RL) that does not directly transfer evidence to a CLIP-plus-PEFT classifier. |

**The V1 baseline ships without a dedicated temporal module, by deliberate design — not by oversight.** This is explicitly framed as testing GenD’s finding in this project’s own setting, using simple frame-level aggregation as the starting point. Section 2.3’s decision to store frames as ordered, timestamped sequences exists precisely so that this question can be resolved empirically in Phase 2 (via a lightweight attention-pooling layer or shallow transformer over per-frame embeddings re-extracted with the finished, frozen Phase 1 checkpoint — never a full video transformer, which the hardware budget rules out) without needing to re-extract any dataset regardless of the outcome.

# 7. Classification Head and Training Objective

**Status: binary classification plus GenD’s embedding-shaping losses locked as the default; the auxiliary-task question is open.**

## 7.1 The base objective

Binary real/synthetic classification, trained with GenD’s alignment and uniformity losses applied to the L2-normalised CLS token: **alignment** pulls same-class embeddings (pairs of real, pairs of fake) together; **uniformity** spreads embeddings evenly across the unit hypersphere, discouraging collapse. Together these push the CLIP feature space toward a shape a simple linear classifier separates well and that survives distribution shift — this is the mechanism behind GenD’s 90.3%→91.2% improvement over LayerNorm-tuning alone.

## 7.2 The open architectural gap — auxiliary forensic supervision

Forensics Adapter’s strongest individual finding is that classification loss alone does not force a network to attend to actual manipulation evidence — an auxiliary, spatially-grounded task (in their case, predicting the blending boundary of a face-swap) is what does that work. But **full-scene AI-generated video has no blending boundary to predict** — nothing was pasted into anything, so there is no boundary that exists to be a supervision target. This is a genuine, unresolved architectural gap, not a detail to be filled in casually: the training objective decision (Section 6.1 of the Context Document) has four live candidates — plain cross-entropy, cross-entropy plus the alignment/uniformity losses above, cross-entropy plus some auxiliary forensic task with a domain-appropriate target still to be designed, or DevFD’s subspace-decomposition objective — and is resolved by a Phase 1 ablation, not assumed here.

# 8. Auxiliary Outputs — Open-Set Detection

**Status: IMPORTANT tier — not core to the classification task, but computed from the same forward pass.**

The **energy score** — the negative log-sum-exp of raw, pre-softmax logits — is the always-on, near-zero-cost signal: it preserves magnitude information that softmax normalisation discards, so a sample the model has never seen anything like produces uniformly unremarkable logits (high energy) regardless of which class technically wins the vote. **FakeRadar** is adopted as the primary open-set mechanism proper, because it is purpose-built for fine-grained, video-specific out-of-distribution detection — the generic OOD literature this project started from (Mahalanobis distance, the energy score itself) was validated only on *coarse* distributional shift (natural images vs. digit datasets), not the much harder, fine-grained shift of one video generator’s output against another’s. Mahalanobis distance remains a secondary, cheaper comparison point. Held-out generator families from the training datasets serve as the training/evaluation proxy for “an unseen future generator,” since no generic real-world outlier pool exists for a generator that does not yet exist.

# 9. Standing Audit — Architecturally Continuous, Not a Postscript

**Status: CORE tier.**

Five controls run against the manifest and embeddings extracted with the model under test (frozen CLIP first, then re-extracted for every trained checkpoint), not once at the end: a duration/resolution/frame-rate distribution comparison between splits; a trivial classifier trained on metadata alone, to quantify what a shortcut-only model could achieve; a watermark-presence correlation check via RobustSora; the VidAudit six-control protocol including leave-one-generator-out folds; and a representation-origin probe — a linear classifier trained on the model’s own embeddings to predict which dataset a sample came from, which catches shortcuts that live in pixel statistics rather than any metadata field. This is drawn in the architecture diagram as a component with the same weight as the classification head deliberately: a result from this pipeline is not considered trustworthy until it has passed this audit, so the audit is part of what the architecture *is*, not a separate validation step bolted on afterward. Measured reference values from the first run of the audit on slice S1 are in Context Document Section 5.7.

# 10. Exported Output Contract

Every input produces the same fixed tuple, regardless of confidence or content: the embedding itself, the binary decision plus a calibrated decision-confidence, the open-set (OOD) score, and a model-version identifier. This is the complete interface the architecture exposes to everything downstream — the evaluation suite, the shortcut audit, and (separately, and explicitly out of this document’s scope) Layer 2’s platform.

**One scope boundary worth stating precisely, since it is easy to blur:** Layer 1 does **not** maintain a prototype bank, does not perform nearest-generator-family attribution, and does not compute prototype distances. Attribution (“likely forgery type,” “likely generator family”) is a **Layer 2-side computation**, built by matching Layer 1’s exported embedding against a prototype bank that Layer 2 constructs and maintains from labelled training-data embeddings. Keeping this boundary explicit is what keeps Layer 1’s scope bounded to what its research hypothesis actually requires — detection, calibration, and open-set scoring — and prevents attribution logic, which is a presentation/product concern, from becoming a research deliverable it was never meant to be.

# 11. What This Architecture Deliberately Excludes

Named here for completeness, not as an oversight list: no CLIP-vs-DINOv3 comparison, no CLIP+DINO fusion (gated behind the comparison above), no semantic-plus-forensic reasoning fusion branch, no explainable spatial/temporal localisation heads (though Section 5’s feature-map preservation keeps this a cheap future addition rather than a redesign), no LLM-based reasoning module, and no product or software layer — that is Layer 2, deliberately built as independent engineering on top of this architecture’s frozen, validated output.

# Change Log

| Version | Date       | Change                                                                                                                                                                                                                                                                                               |
|---------|------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0     | 2026-09-19 | Initial detailed architecture explanation, expanding Context Document Section 8’s diagram into a full stage-by-stage justification: evidence behind each locked decision, what was considered and rejected, and the precise scope of what remains open at each stage.                                |
| 1.1     | 2026-10-14 | **Correction C-1.** Architecture redrawn around a pixel-tensor cache and a live backbone: PEFT cannot train on cached embeddings. Section 2.6 (degradation) placed under review; Sections 4, 5, 6 and 9 corrected; embeddings are derived per checkpoint.                                            |
| 1.2     | 2026-10-14 | **Ruling on 6A.3: Option 2, live degradation on cached clean pixels, LOCKED. Section 2.6 rewritten; architecture figure redrawn with the degradation node marked LOCKED. References moved to Context Document v4.3.**                                                                                |
| 1.3     | 2026-10-20 | **Normalisation question closed (no pixel-level normalisation; audit-controlled) after measurement on slice S1; Section 2.4 and the status line updated; references moved to Context Document v4.4; backbone is the contiguous-attention CLIP wrapper (numerically equivalent to stock open_clip).** |
