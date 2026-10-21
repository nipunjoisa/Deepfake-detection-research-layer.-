# DEEPFAKE DETECTION V2

## Data Preparation Specification

**Companion document to:** Layer 1 Project Context Document (v4.4). This document is the engineering-level elaboration of Section 6A’s locked data-preparation decisions (6A.1–6A.11) — it specifies schema, folder layout, and pipeline steps in enough detail to implement directly, rather than restating the decisions themselves.

**Team:** Nipun Joisa · Prathyush Rao · Rahul R · Rajath Maiya — RNS Institute of Technology, Dept. of CSE (AI & ML) · Guide: Dr. Ramesh Babu H. S.

**Date: 20 October 2026 (v1.3; v1.2 14 October 2026; originally 18 September 2026)** · **Status:** Locked ahead of Phase 1 implementation, amended by Correction C-1 below by the 6A.3 ruling (Option 2, live degradation), and by the October 2026 measurements and rulings of Context Document v4.4 (Section “Changes in v1.3” below).

# Correction C-1 (v1.1) — read this first

**What was wrong.** Version 1.0 assumed the CLIP forward pass could be run once and PEFT training then run on the cached embeddings. That cannot work for this project’s own PEFT candidates: LayerNorm tuning, Effort/SVD and DevFD all change parameters *inside* the backbone, so every training step must run a live CLIP forward-and-backward pass. Final-layer embeddings cached from the frozen backbone cannot support that, and become stale the moment any backbone parameter changes.

**What changes.**

- What is cached for training is the **pixel-tensor cache** (preprocessed, ordered frames from Stages 2–4). Embeddings are a *derived* product that is re-generated from it.
- Embedding caches remain valid only where the backbone is frozen: the DF40 ViT-L/14 baseline, the origin probe on frozen CLIP, and Phase 2’s temporal head over the finished Phase 1 checkpoint (re-extracted from the pixel cache with that checkpoint).
- 6A.7 keeps its principle (raw video is scratch; the persistent cache is the artifact), but the artifact is the pixel cache, not an embedding cache.
- 6A.3’s stated reason (embedding caching cannot be combined with live degradation) no longer holds. The decision was placed under review and has since been ruled by the team (14 October 2026): Option 2, clean pixel master plus live degradation in the dataloader (Section 5).
- Storage is re-sized in Section 7 for two disks: the Mac (900 GB) and the ASUS (~150 GB free). The ASUS cannot hold the full cache; a working-subset policy replaces the v1.0 assumption that “embeddings are small”.

**What does not change:** the manifest schema, the extraction recipe (8 frames, uniform, 224×224, ordered), face boxes as metadata only, the pairing mechanism, the split rules, and Experiment 3 sequencing.

**Changes in v1.3 (Context Document v4.4, measured October 2026).** (1) Recipe r1 is ratified: floor-linspace frame indices, bicubic 224×224 stretch of the whole frame (non-square frames are stretched, never letterboxed), PyAV decoding, lossless PNG pixel master. (2) GenVidBench: 141,995 labelled videos; Pair2 is prompt-paired so pair_id is populated for it (about 48% of labelled videos); the dataset publishes no train/val/test split, so splits are project-defined and grouped; the 6.7m archives are unlabelled and all fake (eval_only). (3) DF40: the processed release is face-cropped and is not used as model input; the video-based methods are rebuilt at full frame from original fake videos (Context Document 6A.9). (4) New audit-only fields and flags in the manifest (Section 3.1). (5) Storage is now measured: about 80 GB for GenVidBench’s pixel master (Section 7). (6) No pixel-level normalisation in the recipe; shortcut handling is by audit (Context Document 5.7, 6A.11).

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

| Field                       | Type           | Description                                                                                                                                                                         | Nullable                                                                                                   |
|-----------------------------|----------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------|
| `sample_id`                 | string         | Unique identifier, stable across pipeline reruns                                                                                                                                    | No                                                                                                         |
| `source_dataset`            | enum           | `DF40` \| `GenVidBench` \| `CoCoVideo`                                                                                                                                              | No                                                                                                         |
| `domain`                    | enum           | `face_forgery` \| `full_scene`                                                                                                                                                      | No                                                                                                         |
| `label`                     | enum           | `real` \| `fake`                                                                                                                                                                    | No                                                                                                         |
| `generator_or_method`       | string         | DF40 manipulation method name, or GenVidBench/CoCoVideo generator name                                                                                                              | No                                                                                                         |
| `pair_id`                   | string         | Links a fake sample to its real source; shared value across a pair                                                                                                                  | Yes — null for GenVidBench Pair1 and the 6.7m archives; populated for Pair2 and where a source pair exists |
| `duration_sec`              | float          | Original video duration before extraction                                                                                                                                           | No                                                                                                         |
| `resolution`                | string         | e.g. `1920x1080`                                                                                                                                                                    | No                                                                                                         |
| `frame_rate`                | float          | Original fps                                                                                                                                                                        | No                                                                                                         |
| `codec`                     | string         | Source codec, as reported by the container                                                                                                                                          | No                                                                                                         |
| `split`                     | enum           | `train | val | test | eval_only. DF40 follows its published protocol; GenVidBench has no published split, so it is project-defined (80/10/10, grouped by pair_id or shared prompt)` | No                                                                                                         |
| `extraction_recipe_version` | string         | Version tag for the frame-extraction recipe (Section 4) used                                                                                                                        | No                                                                                                         |
| `degradation_variant`       | enum           | `clean` \| `jpeg` \| `blur` \| `noise` \| `resize` (Section 5)                                                                                                                      | No                                                                                                         |
| `face_bbox`                 | object or null | Per-frame bounding box list; metadata only, never used as model input                                                                                                               | Yes — null where no face detected                                                                          |
| `frame_timestamps`          | list\[float\]  | Ordered timestamps of the extracted frames within the source video                                                                                                                  | No                                                                                                         |
| `bitrate`                   | float          | Source bitrate in bits per second. Audit-only: never a model input                                                                                                                  | No                                                                                                         |
| `framing`                   | enum           | full_frame \| face_crop_native (clips that are face-sized by construction, for example 256×256 reenactment output)                                                                  | No                                                                                                         |
| `eval_only`                 | bool           | True for groups that never enter training (for example the 6.7m archives, framing-confounded DF40 groups)                                                                           | No                                                                                                         |
| `label_source`              | enum           | annotated \| inferred_all_fake (for unlabelled archives known to hold only fakes)                                                                                                   | No                                                                                                         |
| `needs_real_pair`           | bool           | True where the matching real source is not yet in the manifest (for example DF40 face-swap fakes awaiting FF++ originals)                                                           | No                                                                                                         |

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

**Locked recipe (6A.4):** 8 frames per video, uniformly sampled across duration, resized to 224×224 — GenVidBench’s own recipe, adopted for all three datasets so no dataset gets special treatment that could itself become a shortcut. Ratified in v1.3 as recipe r1: frame i of 8 is chosen by a floor-linspace rule over the video’s frame count (exact definition: R-1 in docs/corrections.md), the whole frame is stretched to 224×224 with bicubic resampling (no crop, no letterbox), decoding uses PyAV (identical pixels to ffmpeg on 120 compared videos), and the pixel master is lossless PNG. Any change is a new recipe version; r1 outputs are never overwritten.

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

Measured on slice S1 (v1.3, 2,800 videos): the lossless-PNG pixel master averages 563,632 bytes per video, which is 47% of the raw 1,204,224 bytes (8 × 150,528), and reads in about 5.3 ms per video; the full GenVidBench set of 141,995 videos is therefore about 80 GB. The table below keeps the original planning estimates for comparison; the measured figure for DF40 and CoCoVideo-26K follows when they are built.

| Artifact                                                | Per-sample size                                                                                   | Multiplier                                                                                             | Notes                                                                                                                                            |
|---------------------------------------------------------|---------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------|
| Raw video (scratch, deleted)                            | MB-scale, highly variable                                                                         | 1×, transient                                                                                          | Streamed shard by shard; never retained past the cache write                                                                                     |
| Pixel-tensor cache, clean (persistent)                  | 150,528 B raw uint8 per frame; measured PNG ≈ 563,632 B per video of 8 frames (≈ 70 KB per frame) | 1× → ≈ 80 GB measured for GenVidBench alone (planning estimate for all three datasets was ≈ 80–150 GB) | The steady-state cost — the locked configuration (Option 2). A lossy (JPEG) cache would be ≈30–45 GB but adds a lossy generation to every frame. |
| Pixel-tensor cache with 5 variants (Option 1, rejected) | ≈265–445 KB per frame summed over variants (noise barely compresses)                              | ≈4–5× → ≈400–650 GB total                                                                              | Fits the Mac; does not fit the ASUS                                                                                                              |
| Derived embeddings (frozen backbone)                    | ≈512–768 floats per frame (pooled); full feature map ≈600 KB per frame in fp32                    | 1× per checkpoint                                                                                      | Regenerable. Feature maps are computed on demand, never stored at scale                                                                          |
| Manifest                                                | Rows scale with samples (× variants under Option 1)                                               | N/A                                                                                                    | Small; Parquet compresses well                                                                                                                   |

**Practical implication — two disks, two budgets.** The Mac (900 GB) is the master store and holds the full cache under either option. The ASUS (~150 GB free) can hold the clean cache only at the optimistic end of the estimate once the OS, Python environment, checkpoints and scratch are subtracted, and never the five-variant set. Planning rule: the Mac holds the full cache; the ASUS holds a **stratified working subset** (all three datasets, both domains, every generator represented) sized to its free space; the full-set training run (Phase 1, Step 4) needs either streaming shards from the Mac or an external SSD. Phase 3 stages only the subset it needs to the cloud. Measured (v1.3): GenVidBench’s cache is about 80 GB, and the downloaded archives take about 269 GB on the Mac. The ASUS’s 165 GB free (150 GB planning figure) still cannot hold that cache beside the OS, environment, checkpoints and scratch, so the working-subset rule stands.

# 8. Pairing Implementation

**Mechanism (6A.1, locked):** the dataloader groups by `pair_id` wherever it is non-null and constructs paired batches (real + matched fake sampled together), following GenD’s paired-training finding (+4.7 AUROC over unpaired). Where `pair_id` is null (most of GenVidBench), standard independent sampling is used.

**Populating** `pair_id` **per dataset:**

- **DF40:** trace each manipulated video to its source real video via DF40’s own metadata; assign a shared `pair_id`.
- DF40 source video (v1.3): the processed release is face-cropped PNG and is not used as model input. The video-based methods are rebuilt at full frame from the original fake videos (unofficial Hugging Face mirror, sizes match the official zips; Context Document 6A.9); each fake pairs with its FF++ original (we hold 124 of 859; the rest need FaceForensics++ access), and needs_real_pair marks fakes still awaiting that original.
- **CoCoVideo-26K:** use the dataset’s own stated semantically-aligned real–fake correspondence directly.
- GenVidBench: Pair2 (about 48% of labelled videos) is paired by prompt, because every fake file name carries the HD-VG caption of the real clip with the same 5-digit index (13,853 of 13,853 for CogVideo and Mora, 13,369 of 13,369 for MuseV and SVD); pair_id is populated from that index. Pair1 is matched by neither prompt nor source (its four generators share the same 13,501 VidProM prompts) and the 6.7m archives are unlabelled, so pair_id stays null there; do not fabricate pairing where none exists. The shared prompt is stored so that grouped splits keep prompt-related clips together.

**What remains open (Context Document Section 6.2, outcome half):** how much pairing helps in this specific mixed-domain setting, and how paired/unpaired loss terms are weighted within a batch when both are present. This is Phase 1 ablation work, not a data-prep task.

# 9. Splits and Experiment 3 Sequencing

DF40’s Protocol-4 (leave-one-generator-out) populates the manifest’s split field from its published assignment; DF40’s test and validation JSONs are identical, so validation is never used for selection. GenVidBench publishes no train/val/test split (the v1.2 wording about a built-in split was wrong), so its splits are defined by this project: 80/10/10, grouped by pair_id for Pair2 and by shared prompt for Pair1 so related clips never cross splits, with generator and real-source columns kept so any hold-out can be defined later and the 6.7m archives marked eval_only. A generator hold-out is also a real-source hold-out across the two pairs, so results are reported both within a pair and across pairs (Context Document 6A.8).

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
                            (lossless PNG, one entry per video of 8 ordered frames; Mac = master, ASUS = subset;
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

| Version | Date       | Change                                                                                                                                                                                                                                                                                                                                                                                      |
|---------|------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 1.0     | 2026-09-18 | Initial specification, elaborating Context Document Section 6A’s eight locked data-preparation decisions into schema, folder layout, and execution order.                                                                                                                                                                                                                                   |
| 1.1     | 2026-10-14 | **Correction C-1.** PEFT training needs a live backbone every step, so the persistent cache is the pixel-tensor cache, not embeddings. 6A.7 corrected; 6A.3 placed under review (precompute vs live degradation); storage re-sized for the Mac (900 GB) and the ASUS (~150 GB); folder layout, execution order and open items updated. Pipeline figure redrawn.                             |
| 1.2     | 2026-10-14 | **Ruling on 6A.3: Option 2 (clean pixel master plus live degradation in the dataloader) LOCKED. Section 5 and the open-items list updated; Option 1 retained as the rejected alternative; contingency stated (a small precomputed variant set for the ASUS subset only, if dataloader CPU cost starves the GPU). Pipeline figure redrawn. References moved to Context Document v4.3.**      |
| 1.3     | 2026-10-20 | **Integration of the October 2026 measurements and rulings (Context Document v4.4): recipe r1 ratified (stretch, PyAV, PNG); GenVidBench facts (141,995 videos, Pair2 prompt-paired, no published split, 6.7m unlabelled); DF40 rebuilt at full frame from original videos; new audit-only and flag fields; measured storage (about 80 GB for GenVidBench); no pixel-level normalisation.** |
