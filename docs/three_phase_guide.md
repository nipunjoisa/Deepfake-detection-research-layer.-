# DEEPFAKE DETECTION V2

## Three-Phase Implementation Guide

**Companion document to:** Layer 1 Project Context Document (v4.4) and Data Preparation Specification. Sections 12 (Roadmap) of the Context Document state each phase in summary; this document is the detailed, step-by-step elaboration of each — objectives, entry/exit gates, exact steps, hardware allocation, decision points, contingencies, and deliverables — written to be implemented from directly rather than re-derived from the roadmap summary.

**Team:** Nipun Joisa · Prathyush Rao · Rahul R · Rajath Maiya — RNS Institute of Technology, Dept. of CSE (AI & ML) · Guide: Dr. Ramesh Babu H. S.

**Date: 20 October 2026 (v1.3; v1.2 14 October 2026; originally 19 September 2026)**

# Correction C-1 (v1.1)

**What changed.** v1.0 assumed embeddings are cached once and everything downstream trains or evaluates on them. PEFT training cannot: every recipe changes parameters inside the backbone, so training, ablations and evaluation of trained models all run the live backbone over cached **pixel tensors**. Embedding caches are derived, checkpoint-specific, and valid only for frozen-backbone work. This guide’s entry gates, Step 2 (audit), Step 3 (ablations), Phase 2’s head and Phase 3’s budget discipline are corrected accordingly, and the three flowcharts are redrawn. Degradation handling (6A.3) is ruled (Option 2: live degradation on cached clean pixels); see the Data Preparation Specification, Section 5.

# Overview

<img src="media/rId22.png" style="width:5.83333in;height:2.59085in" />

Three phases, strictly sequential, each gated on the last. Phases 1 and 2 stay within local hardware (the GTX 1660 Ti and the M4 MacBook); the ₹4,000–5,000 cloud budget is reserved entirely for Phase 3, and only spent once local debugging on tiny slices has already caught the obvious mistakes.

# Phase 1 — Unified Closed-Set Baseline

## Objective

Produce the project’s first real, audited generalization result — the specific thing V1 never measured. This phase directly targets **Claim B** (Context Document Section 3): does a representation trained jointly on face-forgery and full-scene data generalize across manipulation types, generator families, and the domain boundary itself. Everything in this phase exists to produce one artifact: a cross-generator and cross-domain table that can be trusted, because it has been audited rather than assumed.

## Entry Gate

The data-preparation pipeline (Data Preparation Specification) is complete: the unified manifest is populated across DF40, GenVidBench-143k, and CoCoVideo-26K, the pixel-tensor cache is built (clean pixels only; degradation is applied live at load time under the locked 6A.3 ruling), and frame sequences are stored ordered and timestamped.

## Detailed Steps

<img src="media/rId28.png" style="width:5.36667in;height:7.77049in" />

**Step 1 — Zero-cost published baseline.** Before any training, run the DF40-released CLIP ViT-L/14 checkpoint across the full evaluation suite, inference only. This produces a published-provenance reference number to compare against, and an empirical answer to the ViT-B/16-vs-ViT-L/14 trade-off on your own splits rather than DF40’s general claim. Cost: inference time only, on either machine.

**Step 2 — Shortcut audit, all five controls.** Run before trusting anything downstream: (1) duration/resolution/frame-rate distribution comparison between train and test splits, (2) a trivial classifier trained on metadata alone, (3) watermark-presence correlation via RobustSora, (4) the VidAudit six-control protocol including leave-one-generator-out folds, (5) the representation-origin probe — a linear classifier predicting dataset-of-origin from the model’s own embeddings. This audit is infrastructure, not a one-time gate; it is re-run whenever the manifest or embeddings change. In this position the origin probe runs on frozen-CLIP embeddings, which measures what the raw backbone already encodes; it is re-run on embeddings extracted with each *trained* checkpoint, which is the version that actually decides the Decision Point below. Control 4’s leave-one-generator-out folds retrain the detector per fold, so they are scheduled as CUDA training jobs (small subset first). First measured values (October 2026, slice S1, Context Document Section 5.7): metadata-only AUC 0.98 to 1.00 on every split; frozen-CLIP origin-style probe AUC 0.80 (one generator held out), 0.82 (a whole pair held out), 0.93 (random). A trained model must clear these floors, and results are reported separately for a generator held out within a pair and for a whole pair held out.

**Step 3 — Resolve the blocking TBDs via small-scale ablation.** Three decisions block training and must be settled on a subset before scaling up: the training objective (plain cross-entropy vs. CE plus GenD’s alignment/uniformity terms vs. an auxiliary forensic task vs. DevFD’s subspace objective — Context Document Section 6.1); which of the three PEFT recipes wins (LayerNorm-only, Effort/SVD, or DevFD orthogonal LoRA subspaces — Section 4); and the pairing outcome (does paired sampling, now mechanically supported per Section 6A.1, actually help in this mixed-domain setting — Section 6.2). Run all three as cheap, small-subset experiments, not full training runs. All three change or depend on backbone parameters, so they are live-backbone runs on a stratified subset of the pixel cache, never experiments over cached embeddings.

**Step 4 — Train the unified baseline.** Apply the winning training objective and PEFT recipe using the TCD VISION three-stage recipe: Stage A pretrains broadly, Stage B continues with degradation augmentation (live degradation on the cached clean pixels in the dataloader, per the locked 6A.3 ruling — Data Preparation Specification Section 5), Stage C fine-tunes with 5-fold cross-validation and horizontal-flip test-time augmentation, averaging fold outputs. Training runs in fp32 on either machine (the Mac is the primary trainer for main runs and large-batch objectives; the ASUS runs parallel ablations; one machine per comparison table; Context Document 6A.10); parallel runs on the other machine are small-subset fp32 triage runs, not full-scale sweeps. The dataloader’s CPU cost was measured in October 2026 (2,288 frames/s on the Mac with 6 workers, 370 frames/s on the ASUS with 4 workers, against training rates of about 30 and 20.6 images/s) and does not starve the GPU, so the precomputed-variant contingency is not triggered.

**Step 5 — Evaluate.** Cross-generator (leave-one-out within each domain, per DF40’s Protocol-4 and GenVidBench’s built-in cross-generator split); cross-domain, as the three experiments defined in Context Document Section 10, sequenced per-domain-first per Section 6A.8; DigiFakeAV evaluated as the distinguished boundary-case test across all three cross-domain experiments; RedFace and Deepfake-Eval-2024 as in-the-wild reality checks. Evaluation is a forward pass through the trained checkpoint; embeddings cached from frozen CLIP cannot be reused for it.

## Decision Point — Origin Probe

If Step 2’s representation-origin probe fires (the model’s embeddings predict dataset-of-origin well enough to be a live shortcut risk), apply **token-level shuffling and mixing** first — the cheaper, first-line mitigation adopted in Section 5.4’s ladder — before considering G2VD’s heavier causal disentanglement. If the probe does not fire, proceed; G2VD remains a named but un-triggered escalation, not something adopted preemptively.

## Deliverable

A generalization table reporting cross-generator and cross-domain AUC/accuracy, **reported net of the shortcut-audit’s trivial-baseline result** — the number that actually replaces V1’s in-distribution-only result and is the project’s first real evidence on Claim B.

## Exit Gate

The table exists; Sections 6.1, 6.2 (outcome half), and the PEFT-recipe choice are resolved and recorded in the Context Document, one way or another, with the ablation evidence attached.

# Phase 2 — Temporal Head Evaluation

## Objective

Resolve Context Document Section 6.3 empirically — the one question where the project’s own literature review produced four disagreeing answers (GenD: no; DeMamba: yes, strongly; UNITE: yes, via more frames; VidGuard-R1: yes, but at a different architecture level). This phase does not assume a temporal module is needed; it tests whether one is.

## Entry Gate

Phase 1 is complete and audited. Frames are stored as ordered, timestamped sequences in the pixel cache (locked in Section 6A.2 specifically so this phase never requires re-extraction from raw video). Per-frame embeddings are re-extracted once with the finished Phase 1 checkpoint, forward-only on the M4; caching is valid here because the backbone is frozen from this point on.

## Detailed Steps

<img src="media/rId38.png" style="width:5.36667in;height:6.44in" />

**Baseline point.** Phase 1’s frame-level softmax averaging across the 8 sampled frames is already measured — this is GenD’s approach and the number this phase tries to beat, not a new experiment.

**Build temporal head candidates.** A small attention-pooling layer, or a shallow transformer over the re-extracted ordered embeddings. Deliberately not a full video transformer (VideoMAE/InternVideo-scale) — ruled out by the hardware budget from the outset.

**Train, split across hardware. The main training configuration runs in fp32 on the Mac or on CUDA (Context Document 6A.10).** Hyperparameter sweeps (pooling type, head depth, learning rate) run in parallel on the M4, since the head is cheap enough that MPS’s lower throughput is not the bottleneck here.

**Evaluate on the identical Phase 1 suite.** The temporal-head variants are scored against exactly the same cross-generator/cross-domain evaluation as Phase 1 — this is what makes the comparison meaningful rather than incidental.

## Decision Point

Does temporal aggregation measurably beat frame-averaging on cross-generator/cross-domain metrics?

- **Yes** — adopt the temporal head into the architecture carried forward into Phase 3.
- **No** — retain frame-averaging. This is not a failure; it is GenD’s finding confirmed in this project’s own setting, and is recorded as a resolved, evidence-backed decision rather than an unexamined default.

## Deliverable

A comparison table (frame-averaging vs. temporal head, across the Phase 1 evaluation axes) and a resolved answer to Section 6.3.

## Exit Gate

Section 6.3 moves from TBD to LOCKED in the Context Document, either way, with the comparison table as the recorded evidence. This phase is explicitly scoped as “light cloud” — a modest, targeted set of runs, not the project’s main compute spend.

# Phase 3 — Open-Set, Robustness, and Cloud Scale-Up

## Objective

Complete the two IMPORTANT-tier evaluation axes (open-set/unknown-generator detection, robustness to degradation) and run the experiments that genuinely need more than local hardware — spending the ₹4,000–5,000 cloud budget on exactly the work that requires it, since local machines have already absorbed as much of the extraction and prototyping load as possible.

## Entry Gate

Phase 1 (and Phase 2’s resolved architecture) are complete. Local debugging has been done on tiny slices, so cloud hours are spent on real runs, not troubleshooting — this efficiency discipline was established when the hardware budget was first planned and is enforced here.

## Detailed Steps

<img src="media/rId48.png" style="width:5.36667in;height:6.98785in" />

**Open-set implementation.** FakeRadar as the primary mechanism — purpose-built for fine-grained, video-specific out-of-distribution detection, unlike the generic vision-OOD literature (Mahalanobis, Energy) this project started from. Energy score remains as the always-on, near-free baseline signal for comparison; Mahalanobis as a secondary comparison. Held-out generator families from DF40, GenVidBench, and CoCoVideo-26K serve as the training/evaluation proxy for “an unseen future generator,” since no generic real-world outlier pool exists for a generator that doesn’t exist yet.

**Robustness sweep.** The NTIRE 2026 degradation protocol (JPEG, blur, noise, resize) is applied and reported as an **axis entirely separate from open-set** — a reminder carried from Section 5’s own framing: known-category-but-degraded-pixels and clean-pixels-but-unfamiliar-generator are different failure modes, and collapsing them into one “robustness” number would hide which one is actually driving a result.

**Cross-dataset replication.** AIGVDBench, evaluated via the already-adopted VidAudit six-control protocol including leave-one-generator-out folds — the external check built by a different group, from different sources, that the Context Document designated for exactly this purpose.

## Decision Point

Did Phase 1’s representation-origin probe, or the cross-domain results, indicate the current heuristic mitigation stack (PEFT capacity control, diverse/paired data, LSDA augmentation, token-level shuffling) is insufficient?

- **Yes** — this is where G2VD-style causal disentanglement is evaluated as an architecture change, per the escalation path named in Context Document Section 5.4. It is evaluated *here*, with evidence in hand, not adopted speculatively earlier.
- **No** — the current mitigation stack stands; no architecture change is triggered.

## Budget Discipline

A stratified subset of the pixel cache is staged to the cloud once, after local debugging on tiny slices. The M4 cannot pre-extract embeddings for the leave-one-generator-out sweep, because each held-out configuration trains its own backbone parameters; instead, cloud spend is directed almost entirely toward work that genuinely needs CUDA-grade throughput — PEFT training across many held-out-generator configurations, and the robustness/degradation sweep — while the M4 scores the returned checkpoints (forward-only, at no cost). Data upload time and cloud storage are real costs and are budgeted inside the ₹4,000–5,000.

## Deliverable

Open-set results reported with the field’s standard metrics (FPR95, AUROC, AUPR); robustness results under the NTIRE 2026 protocol, reported separately; AIGVDBench replication numbers; and, if the decision point above triggers it, a disentanglement-architecture comparison.

## Exit Gate

The IMPORTANT-tier evaluation axes are complete, and the cloud budget has been spent within ₹4,000–5,000. At this point the project has a full evaluation profile across both the CORE and IMPORTANT tiers defined in Context Document Section 6.4, ready to feed into the literature review report, the thesis, and Layer 2’s product-layer outputs.

# Cross-Phase Notes

**Nothing here overrides the Context Document.** Every locked decision, TBD, and unresolved question referenced above is defined and justified in the Context Document (v4.4); this guide only sequences the work. If a phase’s results change a TBD’s status, the Context Document is updated first, per its own change-log discipline — this guide is not the place that record lives.

**The gates are real, not procedural.** Each exit gate names a concrete artifact (a table, a resolved section, a spent budget) — not “time elapsed” or “moved on to the next task.” A phase is not complete because work stopped on it; it is complete because its gate condition is true.

# Change Log

| Version | Date       | Change                                                                                                                                                                                                                                                                   |
|---------|------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0     | 2026-09-19 | Initial three-phase implementation guide, elaborating Context Document Section 12’s roadmap summary into detailed steps, decision points, hardware allocation, and gated deliverables for each phase.                                                                    |
| 1.1     | 2026-10-14 | **Correction C-1.** Entry gates, audit step, ablations, Phase 2 head and Phase 3 budget discipline corrected for a live backbone over cached pixel tensors; Phase 3 gains data staging and M4 checkpoint scoring; the three phase flowcharts redrawn.                    |
| 1.2     | 2026-10-14 | **Ruling on 6A.3: Option 2, live degradation, LOCKED. Entry gate and Step 4 updated; CPU-cost confirmation and contingency added to Step 4. References moved to Context Document v4.3.**                                                                                 |
| 1.3     | 2026-10-20 | **Integrated the October 2026 measurements (Context Document v4.4): fp32 on both machines, the Mac as primary trainer, measured dataloader CPU cost (contingency not triggered), measured audit reference values in Step 2, references moved to Context Document v4.4.** |
