# DEEPFAKE DETECTION V2

## Machine Splits, Job Allocation, and Cloud Role

**Companion document to:** Layer 1 Project Context Document (v4.3), Data Preparation Specification, and the Three-Phase Implementation Guide. This document consolidates the hardware-allocation decisions scattered across those three into a single reference — what runs where, and why, for every stage of the project.

**Team:** Nipun Joisa · Prathyush Rao · Rahul R · Rajath Maiya — RNS Institute of Technology, Dept. of CSE (AI & ML) · Guide: Dr. Ramesh Babu H. S.

**Date:** 14 October 2026 (v1.2; v1.1 earlier the same day; originally 19 September 2026)

# Correction C-1 (v1.1) — read this first

**What was wrong.** Version 1.0 allocated work as though PEFT training could run on cached embeddings and as though the M4 could pre-extract embeddings for the Phase 3 leave-one-generator-out sweep. Neither holds: LayerNorm tuning, Effort/SVD and DevFD all modify parameters inside the backbone, so every training step needs a live CLIP forward-and-backward pass over cached **pixel tensors**, and each held-out configuration trains its own backbone parameters.

**What changes in allocation.** CUDA remains the training machine, but its data (a working subset of the pixel cache) must fit ~150 GB of disk. The M4 becomes the **master store** (900 GB) and keeps its forward-only jobs: baselines, audit probes, evaluating finished checkpoints, and re-extracting embeddings for frozen-backbone work. M4-parallel “sweeps” of PEFT recipes become small-subset fp32 triage runs, not full sweeps. Cloud Phase 3 now includes staging data to the cloud, and the M4 scores returned checkpoints instead of pre-extracting embeddings.

**Hardware note.** The MacBook now in hand is an M5 Pro with 32 GB. The plan deliberately keeps **base M4 as its planning assumption**: nothing here is sized to the extra memory or speed, so the scope does not grow with the hardware.

# 1. Hardware Inventory

| Machine                                      | Specification                                                                                                                                                 | Role                                          |
|----------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------|
| ASUS ROG Zephyrus G GA502DU                  | Ryzen 7 3750H, **GTX 1660 Ti Max-Q (6 GB VRAM)**, 16 GB RAM, ~150 GB free disk, CUDA                                                                          | **Training machine**                          |
| Apple MacBook (planning assumption: base M4) | Apple Silicon, PyTorch **MPS**, unified memory, 900 GB disk. The machine in hand is an M5 Pro (32 GB); its extra headroom is deliberately not planned around. | **Extraction / master-store / sweep machine** |
| Cloud (RunPod / Vast.ai class)               | Rented RTX 3090/4090-class GPU, spot pricing                                                                                                                  | **Scale-up machine, Phase 3 only**            |

**Budget:** approximately ₹4,000–5,000 for cloud, reserved entirely for Phase 3. At spot pricing (~\$0.22–0.35/hr for a 3090/4090-class GPU), this converts to roughly 150–200 GPU-hours — generous if spent on the right work, easily exhausted if spent debugging code that could have been debugged locally first.

<img src="media/rId22.png" style="width:5.83333in;height:3.85in" />

# 2. The Governing Principle

Every allocation decision in this project reduces to one rule, applied consistently rather than decided ad hoc per task:

> **Backprop plus precision-sensitivity goes to CUDA. Forward-pass-only work and small/cheap models go to the M4. Work that needs CUDA-grade throughput at a scale beyond local capacity goes to cloud, and only in Phase 3.**

<img src="media/rId26.png" style="width:5.83333in;height:4.78914in" />

## 2.1 Why CUDA is the training machine

Mixed-precision training (`torch.cuda.amp`) is mature and numerically stable on CUDA. This is where gradient-based training happens — PEFT fine-tuning under any of the three candidate recipes (LayerNorm-only, Effort/SVD, DevFD orthogonal LoRA subspaces), the TCD VISION three-stage training pipeline, and the Phase 2 temporal-head training. The 6 GB VRAM ceiling is a real constraint here: since PEFT only trains a small parameter subset, the *frozen* backbone still requires a full forward-and-backward pass through it, so **batch size is the binding constraint, not parameter count**. Expect small batches (8–32 at 224px) with mixed precision, not large ones. This is also why training cannot run off cached embeddings: every PEFT recipe changes parameters inside the backbone, so the live backbone runs on pixels at every step, and the data it reads must live on this machine’s ~150 GB disk (a working subset of the pixel cache, not the full set).

## 2.2 Why the M4 is the extraction, master-store and sweep machine

Two properties make the M4 well-suited to a different kind of work than CUDA: its unified memory is shared with the OS rather than being a hard 6 GB wall, which favors larger-batch *inference*; and MPS mixed-precision training is documented as unreliable (fp16/bf16 gradient underflow issues have been reported), so **any training that does run on the M4 must default to plain fp32**, forgoing the throughput gains mixed precision would otherwise give. Given that, the M4’s natural role is work that is forward-pass-only (embedding extraction, the zero-cost baseline checkpoint, evaluating finished checkpoints, inference-time shortcut-audit computations) or that trains something small and cheap enough that MPS’s lower raw throughput isn’t the bottleneck (hyperparameter sweeps over a lightweight head — which exists only once a backbone is frozen, i.e. in Phase 2 — and small-subset fp32 triage runs of the live backbone, both run in parallel with the main CUDA training run rather than after it).

**Known MPS limitations, for reference:** no multi-GPU/distributed training (irrelevant here — both machines are single-GPU); some operations silently fall back to CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1` avoids hard crashes, at a performance cost — worth a smoke test with the actual CLIP + PEFT forward pass before relying on it); no `float64` support (not needed anywhere in this project).

**Storage role.** The Mac’s 900 GB disk makes it the master store for the pixel-tensor cache (roughly 80–150 GB clean, the ≈400–650 GB five-variant alternative was rejected under 6A.3 — see Data Preparation Specification Section 7) plus the derived embedding caches and checkpoints. The ASUS’s ~150 GB cannot hold the full cache and receives a stratified working subset.

## 2.3 Why cloud is scoped to Phase 3 only

Cloud is not “more compute when things feel slow” — it is reserved for the specific work that genuinely cannot fit locally: PEFT training across *many* held-out-generator configurations for the open-set mechanism (FakeRadar-style), and the NTIRE 2026 robustness/degradation sweep. The discipline that makes the budget stretch: **every pipeline stage is debugged locally on tiny slices, a stratified subset of the pixel cache is staged to the cloud once, and the M4 scores the returned checkpoints afterwards (forward-only, at no cost)** — so cloud GPU-hours are spent on CUDA-grade training throughput only. The M4 cannot pre-extract embeddings for the leave-one-generator-out sweep, because each held-out configuration trains its own backbone parameters. Local debugging on tiny slices happens before scaling to cloud, for the same reason: a cloud GPU-hour spent finding a bug is a GPU-hour that didn’t go toward a real result.

# 3. Full Pipeline, Chronologically

<img src="media/rId33.png" style="width:5.83333in;height:7.99167in" />

This lays out every stage of the project, from raw data through Phase 3, against the machine it runs on. Two conventions in the diagram: a **SPLIT** row means the same job runs on either or both machines with no strict assignment (typically CPU-bound work, or evaluation-only inference through a finished checkpoint, cheap enough to run on either machine); rows shown side-by-side at the same height (e.g. the CUDA main-config and M4 triage ablation rows) happen **at the same time**, not one after the other — that parallelism is the point of the split.

## 3.1 Data preparation stage

| Job                                            | Machine                                                   | Why                                                                                                                                                                                                                                                                                                                                                                                                       |
|------------------------------------------------|-----------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Frame extraction & face detection              | **Split** (both machines’ CPUs)                           | CPU-bound; parallelizing across both machines roughly halves wall-clock time                                                                                                                                                                                                                                                                                                                              |
| Degradation handling (6A.3 — LOCKED, Option 2) | **Training machine (CPU, in the dataloader)**             | Nothing is precomputed: JPEG, blur, noise and resize are applied live to the cached clean pixels in the training dataloader, on the CPU of whichever machine is training. On the ASUS this is the 4-core Ryzen working while the GPU trains, so its cost is measured on the slice before the full cache is built (Data Preparation Specification, Section 5). Evaluation sets keep fixed degraded copies. |
| Pixel-tensor cache write and master copy       | **M4** (master store); the ASUS receives a working subset | Decode, resize and write are CPU- and disk-bound, not GPU work. The Mac’s 900 GB holds the full cache; the ASUS’s ~150 GB cannot                                                                                                                                                                                                                                                                          |

## 3.2 Phase 1 — Unified Closed-Set Baseline

| Job                                                                                                                 | Machine                                      | Why                                                                                                                                                                                    |
|---------------------------------------------------------------------------------------------------------------------|----------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Zero-cost baseline (DF40 CLIP ViT-L/14 checkpoint)                                                                  | **M4** (either works)                        | Inference only, no training; its embeddings are the first frozen-model embedding cache                                                                                                 |
| Shortcut audit — Controls 1–3 and 5 (distribution checks, trivial metadata baseline, watermark check, origin probe) | **M4** (either works)                        | Manifest and metadata queries, plus a linear probe. Control 5 runs on frozen-CLIP embeddings now and is **re-run on embeddings extracted with each trained checkpoint** (forward-only) |
| Shortcut audit — Control 4 (VidAudit, leave-one-generator-out folds)                                                | **CUDA** (small subset first)                | Each fold retrains PEFT parameters, so this is training work, not inference                                                                                                            |
| Small-scale ablations — main configs (training objective, PEFT recipe comparison)                                   | **CUDA**                                     | Live-backbone gradient training on a stratified subset of the pixel cache, even at small scale                                                                                         |
| Small-scale ablations — triage runs                                                                                 | **M4, in parallel with the CUDA runs above** | fp32 small-subset runs of the same recipes: slower, but they screen candidates while CUDA runs the main configs. They are not full-scale sweeps                                        |
| TCD VISION three-stage training (main run)                                                                          | **CUDA**                                     | Full live-backbone training; its data is the ASUS’s working subset or shards streamed from the Mac                                                                                     |
| Evaluation (cross-generator, cross-domain, DigiFakeAV, RedFace, Deepfake-Eval-2024)                                 | **Split**                                    | A forward pass through the trained checkpoint. The evaluation sets are small; bulk runs go to the M4. Cached frozen-CLIP embeddings cannot be reused here                              |

## 3.3 Phase 2 — Temporal Head Evaluation

| Job                                                                          | Machine             | Why                                                                                                                                                                 |
|------------------------------------------------------------------------------|---------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Re-extract ordered per-frame embeddings with the finished Phase 1 checkpoint | **M4**              | Forward-only. Caching is valid here because the backbone is frozen from this point on                                                                               |
| Temporal head training (main configuration)                                  | **CUDA**            | Gradient-based training of a small head over the cached embeddings — the one place the embedding-cache idea applies                                                 |
| Hyperparameter sweeps (pooling type, head depth, learning rate)              | **M4, in parallel** | Small model over cached embeddings, cheap to sweep; parallel execution is why this phase is scoped as “light cloud” rather than needing cloud at all for most of it |
| Evaluation (identical suite to Phase 1)                                      | **Split**           | Same reasoning as 3.2                                                                                                                                               |

## 3.4 Phase 3 — Open-Set, Robustness, Cloud Scale-Up

| Job                                                                                    | Machine                    | Why                                                                                                                                                                                                                            |
|----------------------------------------------------------------------------------------|----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Stage data for the cloud                                                               | **M4 → cloud**             | Upload a stratified subset of the pixel cache once; upload time and cloud storage are real, budgetable costs. Debug on tiny slices locally first                                                                               |
| Open-set (FakeRadar-style) PEFT training across many held-out-generator configurations | **Cloud**                  | Each configuration trains its own backbone parameters, so it cannot be precomputed locally. This is the “many configs at scale” case the local hardware cannot absorb — the actual reason Phase 3 needs cloud at all           |
| Robustness / degradation sweep (NTIRE 2026 protocol)                                   | **Cloud**                  | A full sweep across degradation types and severities, at the scale needed for a credible result, exceeds local capacity. Fixed degraded copies of the evaluation sets keep it exactly reproducible                             |
| Score returned checkpoints (OOD scores, evaluation)                                    | **M4**                     | Forward-only on checkpoints brought back from the cloud, so cloud hours are spent on training only                                                                                                                             |
| AIGVDBench replication (via the adopted VidAudit protocol)                             | **Split, scale-dependent** | If the replication run is modest in scale, local hardware suffices; if it requires the same held-out-config breadth as the open-set training above, it rides along with that cloud allocation rather than opening a second one |

# 4. What Never Goes to Cloud

Stated explicitly, since it’s easy to lose track of once a cloud budget exists at all: **nothing in Phases 1 or 2 is cloud work.** The entire unified baseline, its ablations, its training, and its full evaluation suite — plus the entire temporal-head investigation — are designed to complete on the GTX 1660 Ti and the M4 alone. Cloud is not a fallback for “local is slow”; it is reserved for the two specific Phase 3 workloads (Section 3.4) that are structurally too large for local hardware, not merely inconvenient on it. If a Phase 1 or Phase 2 task starts to feel like it needs cloud, that is a signal to revisit scope (reduce the ablation grid, shrink the sweep) before reaching for the budget meant for Phase 3.

# 5. Quick-Reference Rule

When placing a new job that isn’t already listed above, apply the decision tree in Section 2 directly: does it involve backpropagation and need stable mixed precision → CUDA; is it forward-pass-only, or a small/cheap model over a *frozen* backbone (a head — not a PEFT-recipe sweep) → M4; does it need CUDA-grade throughput at a scale beyond what’s locally available → cloud, and only within the Phase 3 budget. If none of the three fits without stretching the definition, that’s a sign to reduce the job’s scope rather than force an allocation.

# Change Log

| Version | Date       | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|---------|------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0     | 2026-09-19 | Initial consolidated hardware-allocation document: inventory, governing decision rule, full chronological job-to-machine mapping across data preparation and all three phases, explicit statement of what never goes to cloud.                                                                                                                                                                                                                                                                                                                 |
| 1.1     | 2026-10-14 | **Correction C-1.** PEFT training uses a live backbone over cached pixel tensors, so embedding-cache assumptions were removed from allocation. M4 role extended to master store (900 GB); ASUS gets a working subset (~150 GB disk); M4 parallel runs become small-subset fp32 triage; Phase 3 gains data staging and M4 checkpoint scoring (the M4 can no longer pre-extract embeddings for the sweep); audit Control 4 allocated to CUDA. Hardware note: planning assumption stays base M4. Compute overview and job-matrix figures redrawn. |
| 1.2     | 2026-10-14 | **Ruling on 6A.3: Option 2, live degradation on cached clean pixels, LOCKED. The degradation row of the job matrix now runs in the training dataloader on the training machine’s CPU; the five-variant storage figure is the rejected alternative. Job-matrix figure redrawn. References moved to Context Document v4.3.**                                                                                                                                                                                                                     |
