# DEEPFAKE DETECTION V2

## Data Preparation Specification

**Companion document to:** Layer 1 Project Context Document (v4.3). This document is the engineering-level elaboration of Section 6A’s eight locked data-preparation decisions — it specifies schema, folder layout, and pipeline steps in enough detail to implement directly, rather than restating the decisions themselves.

**Team:** Nipun Joisa · Prathyush Rao · Rahul R · Rajath Maiya — RNS Institute of Technology, Dept. of CSE (AI & ML) · Guide: Dr. Ramesh Babu H. S.

**Date:** 14 October 2026 (v1.2; v1.1 earlier the same day; originally 18 September 2026) · **Status:** Locked ahead of Phase 1 implementation, amended by Correction C-1 below and by the 6A.3 ruling (Option 2, live degradation).

# Correction C-1 (v1.1) — read this first

**What was wrong.** Version 1.0 assumed the CLIP forward pass could be run once and PEFT training then run on the cached embeddings. That cannot work for this project’s own PEFT candidates: LayerNorm tuning, Effort/SVD and DevFD all change parameters *inside* the backbone, so every training step must run a live CLIP forward-and-backward pass. Final-layer embeddings cached from the frozen backbone cannot support that, and become stale the moment any backbone parameter changes.

**What changes.**

- What is cached for training is the **pixel-tensor cache** (preprocessed, ordered frames from Stages 2–4). Embeddings are a *derived* product that is re-generated from it.
- Embedding caches remain valid only where the backbone is frozen: the DF40 ViT-L/14 baseline, the origin probe on frozen CLIP, and Phase 2’s temporal head over the finished Phase 1 checkpoint (re-extracted from the pixel cache with that checkpoint).
- 6A.7 keeps its principle (raw video is scratch; the persistent cache is the artifact), but the artifact is the pixel cache, not an embedding cache.
- 6A.3’s stated reason (embedding caching cannot be combined with live degradation) no longer holds. The decision was placed under review and has since been ruled by the team (14 October 2026): Option 2, clean pixel master plus live degradation in the dataloader (Section 5).
- Storage is re-sized in Section 7 for two disks: the Mac (900 GB) and the ASUS (~150 GB free). The ASUS cannot hold the full cache; a working-subset policy replaces the v1.0 assumption that “embeddings are small”.

**What does not change:** the manifest schema, the extraction recipe (8 frames, uniform, 224×224, ordered), face boxes as metadata only, the pairing mechanism, the split rules, and Experiment 3 sequencing.

# 1. Purpose and Scope

Three training datasets (DF40, GenVidBench-143k, CoCoVideo-26K) with different formats, label structures, pairing properties, and technical profiles must become **one pipeline producing one consistent representation** for the CLIP ViT-B/16 + PEFT model. DeepfakeBench’s own core finding — that inconsistent preprocessing invalidates cross-dataset comparison — is the reason this is a unification problem, not three separate loaders feeding one model.

This document does not revisit *why* each decision was made — that reasoning lives in Context Document Section 6A. It specifies *how* each decision is implemented.

# 2. End-to-End Pipeline

<img src="media/rId23.png" style="width:5.54167in;height:6.04042in" />

Seven stages, strictly ordered. Raw video is discarded once Stage 5 has written and verified the pixel-tensor cache; training and audit read that cache and the manifest, and embeddings are derived from the cache when needed.

1.  Raw source datasets
2.  Frame extraction (unified recipe, ordered/timestamped)
3.  Face detection (metadata only)
4.  Degradation handling (6A.3 — LOCKED, Option 2: live degradation on cached clean pixels)
5.  Pixel-tensor cache write (persistent artifact)
6.  Unified sample manifest population
7.  Consumers: paired dataloader feeding the live backbone; shortcut audit; derived embedding caches (frozen-backbone work only)

# 3. Unified Sample Manifest

<img src="media/rId27.png" style="width:5.83333in;height:3.46706in" />

## 3.1 Field specification

| Field                       | Type           | Description                                                             | Nullable                                            |
|-----------------------------|----------------|-------------------------------------------------------------------------|-----------------------------------------------------|
| `sample_id`                 | string         | Unique identifier, stable across pipeline reruns                        | No                                                  |
| `source_dataset`            | enum           | `DF40` \| `GenVidBench` \| `CoCoVideo`                                  | No                                                  |
| `domain`                    | enum           | `face_forgery` \| `full_scene`                                          | No                                                  |
| `label`                     | enum           | `real` \| `fake`                                                        | No                                                  |
| `generator_or_method`       | string         | DF40 manipulation method name, or GenVidBench/CoCoVideo generator name  | No                                                  |
| `pair_id`                   | string         | Links a fake sample to its real source; shared value across a pair      | **Yes** — null for GenVidBench’s unpairable content |
| `duration_sec`              | float          | Original video duration before extraction                               | No                                                  |
| `resolution`                | string         | e.g. `1920x1080`                                                        | No                                                  |
| `frame_rate`                | float          | Original fps                                                            | No                                                  |
| `codec`                     | string         | Source codec, as reported by the container                              | No                                                  |
| `split`                     | enum           | `train` \| `val` \| `test`, per each dataset’s own protocol (Section 6) | No                                                  |
| `extraction_recipe_version` | string         | Version tag for the frame-extraction recipe (Section 4) used            | No                                                  |
| `degradation_variant`       | enum           | `clean` \| `jpeg` \| `blur` \| `noise` \| `resize` (Section 5)          | No                                                  |
| `face_bbox`                 | object or null | Per-frame bounding box list; metadata only, never used as model input   | Yes — null where no face detected                   |
| `frame_timestamps`          | list\[float\]  | Ordered timestamps of the extracted frames within the source video      | No                                                  |

## 3.2 Storage format

One row per **(sample, degradation_variant)** combination — under the locked 6A.3 ruling (live degradation) each sample has one row (variant = clean) and degradation is applied at load time; the column stays in the schema so that the fixed degraded evaluation copies, and any variant precomputed under the contingency in Section 5, are represented without a schema change.`` Stored as a single columnar file (Parquet) per dataset, concatenable into one unified manifest for training and audit queries. Parquet is chosen over JSON/CSV for this because the audit queries (Section 6) are exactly the kind of columnar filter-and-groupby operations Parquet is built for, and the manifest will be read far more often than written.

## 3.3 Why this schema exists before anything else

Every downstream consumer reads this manifest and nothing else:

- **Shortcut audit Controls 1 and 5** (Context Document Section 5.5) query `duration_sec`, `resolution`, `frame_rate` distributions by `split` and `label`, and separately train a probe against `source_dataset` using embeddings extracted from the pixel cache (frozen CLIP first, then re-run on every trained checkpoint).
- **The paired dataloader** groups by `pair_id` where non-null.
- **Cross-generator / cross-domain splits** (Context Document Section 10) filter by `generator_or_method` and `domain`.
- **Experiment 3’s holdout selection** (6A.8) filters by `domain` and `generator_or_method` independently for the first pass.

Building the manifest schema first, and populating it accurately, is what makes every one of those steps a query rather than a bespoke script.

# 4. Frame Extraction Recipe

**Locked recipe (6A.4):** 8 frames per video, uniformly sampled across duration, resized to 224×224 — GenVidBench’s own recipe, adopted for all three datasets so no dataset gets special treatment that could itself become a shortcut.

**Ordered and timestamped (6A.2):** frames are stored as a sequence, not a bag. `frame_timestamps` records each frame’s position in the source video. This is a no-cost decision now that keeps Phase 2’s temporal-modeling question (Context Document Section 6.3) open — if a temporal module turns out to be needed, no dataset requires re-extraction.

**Versioning:** `extraction_recipe_version` exists so that if the recipe changes later (e.g., moving to 16 frames), old and new extractions are never silently mixed in a training run.

# 5. Degradation Handling (6A.3 — LOCKED, Option 2)

**What changed (Correction C-1):** v1.0 locked precomputed variants because embedding caching (extract once, train PEFT on cached embeddings) cannot be combined with live degradation. That premise no longer holds: PEFT training runs the live backbone on pixels every step, so degradation can be applied to cached clean pixels at load time.

**Option 1 — precompute (the v1.0 lock; rejected, kept for the record):** a fixed set of five pixel-space variants per sample — clean, JPEG (heavy compression), blur (Gaussian), noise (Gaussian/speckle), resize (down-then-up) — matching the NTIRE 2026 protocol (Context Document Section 6.4). Each variant is its own manifest row and pixel-cache entry. Deterministic and exactly reproducible; roughly 4–5× the storage of a clean-only cache.

**Option 2 — clean master plus live degradation (LOCKED, ruled 14 October 2026):** store the clean pixel cache only, and apply JPEG/blur/noise/resize on the CPU inside the dataloader, which is what TCD VISION’s Stage B does. Storage stays at 1×, augmentation diversity is unlimited instead of fixed at four settings, and the ASUS can hold a useful share of the cache. Costs: CPU load on the ASUS’s 4-core Ryzen (expected to be small next to a ViT-B/16 forward-backward step, but to be measured on the slice, not assumed), and exact reproducibility of the augmentation stream depends on logging seeds.

**Either way:** fixed precomputed degraded copies of the *evaluation* sets are kept, so the Phase 3 robustness sweep is exactly reproducible. **Status: LOCKED — Option 2 was ruled by the team on 14 October 2026. Remaining verification: the dataloader’s CPU cost on the ASUS is measured on the 1–2% slice before the full cache is built. If it starves the GPU, the contingency is to precompute a small fixed variant set for the ASUS working subset only; that is a contingency, not a reopening of the lock.**

# 6. Face Detection as Metadata

A face detector runs during extraction for every frame. Its output (`face_bbox`) is stored in the manifest and **never used to crop the model’s input**. The model always receives the full frame — this is the Context Document’s locked full-frame-input decision (Section 4), adopted specifically to prevent the model from learning “is this a tight face crop” as a shortcut for domain membership.

Retaining the bounding box costs nothing at extraction time and preserves the option for future spatial-localization work (Context Document Section 6.5, which already requires the feature map to be preserved alongside the pooled CLS token for exactly this reason).

# 7. Storage Policy and Budget

**Policy (6A.7, corrected):** raw downloaded video is scratch space, deleted once the pixel-tensor cache for that source video has been written and verified. The pixel-tensor cache is the only persistent large artifact; embedding caches are derived, checkpoint-specific, and regenerable.

**Rough sizing, for planning purposes** (estimates for ≈180–185k clips ≈ 1.4–1.5M frames; replaced by measured numbers at Execution step 4):

| Artifact                                                | Per-sample size                                                                | Multiplier                | Notes                                                                                                                                            |
|---------------------------------------------------------|--------------------------------------------------------------------------------|---------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| Raw video (scratch, deleted)                            | MB-scale, highly variable                                                      | 1×, transient             | Streamed shard by shard; never retained past the cache write                                                                                     |
| Pixel-tensor cache, clean (persistent)                  | 150,528 B raw uint8 per frame; ≈55–100 KB lossless-compressed                  | 1× → ≈80–150 GB total     | The steady-state cost — the locked configuration (Option 2). A lossy (JPEG) cache would be ≈30–45 GB but adds a lossy generation to every frame. |
| Pixel-tensor cache with 5 variants (Option 1, rejected) | ≈265–445 KB per frame summed over variants (noise barely compresses)           | ≈4–5× → ≈400–650 GB total | Fits the Mac; does not fit the ASUS                                                                                                              |
| Derived embeddings (frozen backbone)                    | ≈512–768 floats per frame (pooled); full feature map ≈600 KB per frame in fp32 | 1× per checkpoint         | Regenerable. Feature maps are computed on demand, never stored at scale                                                                          |
| Manifest                                                | Rows scale with samples (× variants under Option 1)                            | N/A                       | Small; Parquet compresses well                                                                                                                   |

**Practical implication — two disks, two budgets.** The Mac (900 GB) is the master store and holds the full cache under either option. The ASUS (~150 GB free) can hold the clean cache only at the optimistic end of the estimate once the OS, Python environment, checkpoints and scratch are subtracted, and never the five-variant set. Planning rule: the Mac holds the full cache; the ASUS holds a **stratified working subset** (all three datasets, both domains, every generator represented) sized to its free space; the full-set training run (Phase 1, Step 4) needs either streaming shards from the Mac or an external SSD. Phase 3 stages only the subset it needs to the cloud.

# 8. Pairing Implementation

**Mechanism (6A.1, locked):** the dataloader groups by `pair_id` wherever it is non-null and constructs paired batches (real + matched fake sampled together), following GenD’s paired-training finding (+4.7 AUROC over unpaired). Where `pair_id` is null (most of GenVidBench), standard independent sampling is used.

**Populating** `pair_id` **per dataset:**

- **DF40:** trace each manipulated video to its source real video via DF40’s own metadata; assign a shared `pair_id`.
- **CoCoVideo-26K:** use the dataset’s own stated semantically-aligned real–fake correspondence directly.
- **GenVidBench:** leave `pair_id` null except where the dataset’s own cross-source design happens to provide an aligned real/fake pair from the same prompt or source image; do not fabricate pairing where none exists.

**What remains open (Context Document Section 6.2, outcome half):** how much pairing helps in this specific mixed-domain setting, and how paired/unpaired loss terms are weighted within a batch when both are present. This is Phase 1 ablation work, not a data-prep task.

# 9. Splits and Experiment 3 Sequencing

Each dataset’s own evaluation protocol is respected, not overridden: DF40’s Protocol-4 (leave-one-generator-out) and GenVidBench-143k’s built-in cross-generator/cross-source split both populate the manifest’s `split` field directly from their published assignments.

**Experiment 3 (the joint-training headline experiment, Context Document Section 10) holdout, first pass (6A.8):** per-domain, single-generator leave-one-out, computed independently within `domain=face_forgery` and `domain=full_scene`. This is a sequencing choice for cleaner failure attribution during debugging, not an empirical claim — true cross-domain holdout (holding out a domain/generator combination that spans both) is the second pass, run only once the simpler case is validated end-to-end.

# 10. Folder Layout

    data/
      raw/                  (scratch; deleted once cache verified)
        df40/
        genvidbench/
        cocovideo/
      frames/               (scratch; transient)
        <source_dataset>/<sample_id>/frame_<n>.jpg
      pixels/               (persistent pixel-tensor cache)
        <source_dataset>/<shard_id>
                            (Mac = master, ASUS = subset;
                             one entry per variant under Option 1)
      embeddings/           (derived; regenerable; per checkpoint)
        <checkpoint_id>/<source_dataset>/<sample_id>.npy
      manifest/             (persistent)
        df40.parquet
        genvidbench.parquet
        cocovideo.parquet
        unified.parquet     (used by training + audit)
      audit/                (persistent; Section 5.5 outputs)
        distribution_report.json
        trivial_baseline_results.json
        watermark_audit_results.json
        vidaudit_results.json
        origin_probe_results.json

# 11. Execution Order (first run)

1.  Build manifest schema and populate for a **small slice** (e.g. 1–2% of each dataset) first. Validate the schema against real data before scaling.
2.  Run frame extraction (Section 4) on the slice and write the pixel-tensor cache.
3.  Run the **DF40 CLIP ViT-L/14 published checkpoint** (Context Document Section A.1 baseline) on the extracted slice — the first real check that the pipeline produces sane input, before any training code exists. Its embeddings are the first (frozen-model) embedding cache.
4.  Measure on the slice: actual pixel-cache bytes per frame (Section 7), the CPU cost of live degradation on the ASUS, and real training throughput; replace Section 7’s estimates with those numbers and confirm that the 6A.3 ruling (Section 5) holds.
5.  Scale extraction and cache writing to the full training set, streamed shard by shard. The Mac holds the master copy; the ASUS receives its working subset.
6.  Run shortcut-audit Controls 1 and 2 (distribution comparison, trivial metadata-only baseline) against the full unified manifest, **before** PEFT training begins.
7.  Proceed to Phase 1 training per the Context Document roadmap.

# 12. Open Items Not Resolved by This Document

These remain genuinely open and are not data-preparation questions — listed here only so this document doesn’t imply they’re settled:

- Which training objective wins (Context Document Section 6.1).
- Whether pairing’s benefit holds at GenD’s scale in this mixed setting (Section 6.2, outcome half).
- Whether a temporal module is necessary (Section 6.3).
- Which of the three PEFT recipes (LN-tuning / Effort-SVD / DevFD subspaces) performs best.

<!-- -->

- Degradation handling for training (6A.3) is no longer open: ruled Option 2, live degradation (Section 5). Listed only so its CPU-cost measurement is not forgotten.
- How the ASUS obtains its working subset of the pixel cache — shard streaming from the Mac, or an external SSD (Section 7).

The first four require Phase 1 experimental results, not further data engineering; the last one is a team decision, settled on the slice at Execution step 4, and the 6A.3 line is a measurement, not a decision.

# Change Log

| Version | Date       | Change                                                                                                                                                                                                                                                                                                                                                                                 |
|---------|------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0     | 2026-09-18 | Initial specification, elaborating Context Document Section 6A’s eight locked data-preparation decisions into schema, folder layout, and execution order.                                                                                                                                                                                                                              |
| 1.1     | 2026-10-14 | **Correction C-1.** PEFT training needs a live backbone every step, so the persistent cache is the pixel-tensor cache, not embeddings. 6A.7 corrected; 6A.3 placed under review (precompute vs live degradation); storage re-sized for the Mac (900 GB) and the ASUS (~150 GB); folder layout, execution order and open items updated. Pipeline figure redrawn.                        |
| 1.2     | 2026-10-14 | **Ruling on 6A.3: Option 2 (clean pixel master plus live degradation in the dataloader) LOCKED. Section 5 and the open-items list updated; Option 1 retained as the rejected alternative; contingency stated (a small precomputed variant set for the ASUS subset only, if dataloader CPU cost starves the GPU). Pipeline figure redrawn. References moved to Context Document v4.3.** |
