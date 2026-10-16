# Deepfake Detection V2 — Layer 1

## Why
Undergraduate research (RNS Institute of Technology, CSE AI&ML). One CLIP ViT-B/16 detector with parameter-efficient fine-tuning (PEFT), trained jointly on face-forgery video (DF40) and full-scene AI-generated video (GenVidBench-143k, CoCoVideo-26K). It is evaluated on cross-generator, cross-domain, robustness and open-set axes, under a shortcut-audited protocol. The open question (Claim B) is whether the representation transfers across the face / full-scene boundary on real AI video. Layer 2 (orchestration platform) is out of scope until the Layer 1 checkpoint is frozen.

Honesty is a project requirement. Every decision is LOCKED, TBD or UNRESOLVED. Never state a result, size or dataset fact you did not measure or read from a source. If something I told you disagrees with what you measure, say MISMATCH and show the numbers.

## Locked (do not change without asking me; propose a doc amendment instead)
- Backbone CLIP ViT-B/16. Default PEFT is LayerNorm-only; Effort/SVD and DevFD are ablation candidates. Full fine-tuning is rejected.
- Input is the full frame, 224x224, 8 frames per video, uniform sampling, ordered and timestamped. Face boxes are stored as metadata only; crops are never model input.
- Training caches preprocessed pixel tensors and runs a live CLIP forward and backward pass every step. Never train PEFT on cached embeddings. Embedding caches are only for frozen-backbone work.
- Degradation (JPEG, blur, noise, resize) is applied live in the dataloader on clean cached pixels, with a logged seed per sample. Evaluation sets keep fixed degraded copies.
- Training data is DF40, GenVidBench-143k and CoCoVideo-26K only. Everything else is evaluation or audit only.
- One unified Parquet manifest for all datasets; schema is in docs/data_prep_spec.md.
- Layer 1 exports: embedding, decision plus calibrated confidence, OOD score, model version.

## TBD (needs experiments or a ruling; do not assume)
Training objective, pairing outcome, temporal module (decided in Phase 2), PEFT winner, duration/resolution/watermark normalisation mechanism, and how DF40 is handled (its processed release may be face crops; see docs/corrections.md).

## Machines (detect which one you are on at session start)
- ASUS (CUDA, GTX 1660 Ti 6 GB, ~150 GB disk): all backprop training, mixed precision, small batches. Holds a working subset of the cache only.
- MacBook (MPS, 900 GB disk): master store, extraction, forward-only jobs, audits. fp32 only on MPS. It is a base Apple M5 (not an M5 Pro), 32 GB; plan as a base M4 and do not size anything to the extra headroom.
- Cloud: Phase 3 only, small budget.
- MPS and CUDA results are not bit-identical. Code syncs through git; data, caches and checkpoints never go in git.

## Working protocol
- Work inside this repository for code, configs and reports. Large data (raw, scratch, cache, slice, checkpoints) lives only under the data root in configs/paths.yaml, outside the repo. Never modify or delete anything outside the repo and the data root.
- Checks are read-only. Never delete an existing file. Raw video is scratch: delete only files downloaded for this project, only after their cache entries are verified, and ask first.
- Downloads: state the expected size first; at most 3 GB per task unless the task says otherwise; stop and report on any login, quota, captcha or agreement blocker; no Baidu links.
- Measure, do not assume. If a fact disagrees with what I told you, say MISMATCH and show the numbers.
- Do only the task asked. Before calling something done, run it on the small slice and show the output.
- Every task ends the same way: write the full report to reports/<task-name>.md, commit it, `git pull` then `git push` (no force), and finish with a summary of at most 15 lines: facts measured, mismatches, blockers, and the one thing you could not determine.
- Start of every session: `git pull`, and detect which machine you are on.
## Where to look (read only what the task needs)
- docs/layer1_context.md: source of truth for decisions, datasets, evaluation, roadmap
- docs/data_prep_spec.md: manifest schema, folder layout, pipeline steps, storage sizing
- docs/machine_splits.md: which job runs on which machine
- docs/architecture.md: why each component is what it is
- docs/three_phase_guide.md: phase steps and gates
- docs/corrections.md: later corrections and dataset findings; read this before trusting older text
If two documents disagree, the Context Document wins, except where corrections.md says otherwise.
