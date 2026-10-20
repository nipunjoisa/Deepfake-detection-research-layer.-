# Corrections log (read before trusting older text)

- C-1 (14 Oct 2026): PEFT needs a live backbone, so training caches pixel tensors, never embeddings. Embedding caches are derived and checkpoint-specific, valid only for frozen-backbone work (DF40 L/14 baseline, origin probe on frozen CLIP, Phase 2 head over the finished Phase 1 checkpoint).
- 6A.3 ruled (14 Oct 2026): clean pixel master + live degradation in the dataloader (Option 2). Contingency if CPU cost starves the GPU: small precomputed variant set for the ASUS working subset only.
- Dataset reality check (14 Oct 2026, from READMEs, unverified on disk): the DF40 processed release is face-cropped frames (fake images only), which conflicts with 6A.2/6A.4/6A.6 (full frame, ordered, 8 per video). Open until the df40-probe report. GenVidBench-143k has 8 generators (no Sora/Kling/OpenSora); its real videos (Vript, HD-VG-130M) are not redistributed; HF repo is 216 GB. CoCoVideo-26K needs a signed license emailed to the authors (mail sent 14 Oct).

## PROPOSED amendments from 2026-10-16 paper triage (NOT APPLIED, needs my approval)

Source: `reports/papers-triage-2026-10-16.md` (full-text read of UNITE, the motion-bias audit, Real Data Lies, native-scale, VINA, DF26). Nothing below changes a LOCKED decision. Nothing in `docs/layer1_context.md` or the Word documents has been edited.

### P-1 (PROPOSED) Claim B wording, positioned against UNITE
What changed and why: the full text of UNITE shows its non-face training data is SAIL-VOS-3D GTA-V footage ("not AI-generated", §4.1 p5), it transfers in one direction only (face to full-scene; the FF++-only baseline scores 61.47% on the DeMamba validation split vs 87.12% with GTA-V added, Table 1 p6), and it has no shortcut control. The current Claim B sentence is still correct but does not say what separates it from UNITE.
- Current: "A representation trained on synthetic media generalizes across manipulation types and previously unseen domains, specifically across the face-forgery/full-scene boundary using real AI-generated video, via lightweight PEFT."
- Proposed: "UNITE (CVPR 2025) shows that adding non-AI synthetic video (GTA-V) to FF++ lets a frozen-SigLIP transformer transfer from face forgery to DeMamba-validation AI video, in one direction, without an audited protocol. Claim B asks whether a lightweight-PEFT per-frame CLIP representation trained jointly on real face forgery (DF40) and real AI-generated video (GenVidBench, CoCoVideo) transfers across the face/full-scene boundary in both directions, under a protocol audited for shortcuts in duration, resolution, fps, bitrate, codec, motion and watermark."
- Related, for Claim A wording (PROPOSED, flagged not decided): UNITE shows no loss on the face side when GTA-V is added (CelebDF 72.61% to 95.11%, Table 1), but there is no full-scene-only counterpart, so "no cost in either domain" is shown for the face side only. VINA (arXiv 2605.21977) unifies images with video frames of AI-generated content; it has no face-forgery video training and degrades on the ForenSynths Deepfakes subset it evaluates (appendix C p18). It is better described as corroborating "joint image/video training helps" than "face/full-scene unification".

### P-2 (PROPOSED) New shortcut-audit control: inter-frame motion magnitude, real vs fake, per dataset
Motivation: the motion-bias audit (arXiv 2607.00948) finds that in four of five video datasets AI videos have lower motion variation than real videos (Fig. 3 p8), and that a single non-learned motion statistic rivals the detectors it audits (Table 4 p9: AUC 0.72 on GenVideo). Our model is per-frame, so the effect should be smaller, but scene content correlates with motion and the Phase 2 temporal module is still TBD.
- How: compute during extraction (Stage 2, while the raw video still exists) on a short dense window at native fps resampled to 8 fps over 2 s (the audit's protocol, §4 p7), not from the 8 cached frames (their spacing is duration/7 and would conflate motion with duration). Statistic: standard deviation across the window of the mean absolute pixel difference between consecutive frames, as in the audit.
- Report: distribution by `source_dataset` x `domain` x `label`; AUC of the scalar as a one-feature classifier within and across datasets (a "trivial baseline" that must not rival the model); and a re-run of the headline evaluation on a motion-rebalanced subset (100 bins, undersample the majority class per bin, as in the audit).
- Manifest fields needed (NOT in the current schema): `motion_std` (float), `motion_mean` (float), `motion_window_sec` (float), `motion_window_fps` (float).

### P-3 (PROPOSED) New shortcut-audit control: metadata-only probe for resolution, bitrate, codec and fps
Relation to existing controls: Context Document Section 5.5 already lists Control 1 (duration/resolution/frame-rate distributions) and Control 2 (trivial metadata-only baseline). This proposal extends Control 2 with bitrate and container fields and fixes how it is cross-validated. Evidence for why: NSG-VD's accuracy falls from AUC 0.9642 to 0.6848 when JPEG is applied after downscaling instead of before (motion-bias audit Table 3 p6) because real videos were all 298x224; D3 drops from 0.9730 to 0.7994 once real videos are not stored at 3 fps (Table 1 p4).
- How: gradient-boosted trees and logistic regression on {width, height, aspect ratio, pixels, fps, duration, codec, container, bitrate, bits per pixel per frame} predicting `label`; cross-validate by held-out `generator_or_method` and by held-out `source_dataset`; report AUC/accuracy beside the model's, within each `domain` and pooled; any value far above chance fails the control.
- Manifest field status:

| Field | In current schema (docs/data_prep_spec.md 3.1)? | Note |
|---|---|---|
| `duration_sec`, `frame_rate`, `codec`, `resolution` (string) | Yes | parse `resolution` to numbers |
| `width`, `height` (int) | **No** | derivable from `resolution`; store explicitly |
| `video_bitrate_bps` (float) | **No** | from ffprobe stream bit rate, else container bit rate |
| `container` (string) | **No** | e.g. mp4, webm |
| `frame_timestamps`, `domain`, `label`, `split`, `generator_or_method` | Yes | |
- Flag: DF40's processed release is face-cropped PNG frames, 32 per video, with no source-video metadata (`reports/df40-probe.md`). Duration, resolution, fps, codec, bitrate and motion are therefore unavailable for DF40 unless it is rebuilt from original videos, but the schema marks those fields non-nullable. Either the fields become nullable for DF40 (and the controls then cannot compare DF40 with GenVidBench on them) or DF40 is rebuilt; the control results for the DF40-vs-GenVidBench boundary would otherwise be computed on metadata from two different pipelines.
- Optional addition (PROPOSED, lower priority) from Real Data Lies: a per-sample perceptual quality score (DOVER overall score, §3.1 p4) stored as `quality_score`, compared real vs fake per dataset. That paper shows a detector can use real-vs-fake quality as a shortcut (Fig. 4 p6), and its GenVidBench real sources (Vript 47.09, HD-VG-130M 44.44) sit just below the AI-video mean (52.76) (Fig. 3 p5). Not in the schema.

### P-4 (PROPOSED) Add DF26 as an EVAL-ONLY dataset (training stays DF40, GenVidBench, CoCoVideo only)
- DF26 (arXiv 2609.07369): 271 real and 2,420 generated 1280x720 H.264 clips of single-person public speaking from 7 generators; every FF++-trained detector it tests is near chance (best GenD-PE 69.7 AUROC; GenD-CLIP 54.2, Table 5 p6). Role: full-scene talking-head test close to the face/full-scene boundary, and a recent-generator check for the cross-generator axis.
- Access: Hugging Face `DF26/DF26`, gated "auto" (approved on form submission), 3.57 GB; form asks for name, affiliation, country, institutional email, intended use and four agreements. Prompt text and the paper's release policy: see the report. Open points: the form requires an institutional email and asks for the requester to be an "individually accountable researcher"; the DF26 license (LICENSE.md) was behind the gate and not read; training is allowed only on the open-source subset under a leave-one-open-generator-out rule, which our locks do not use, so DF26 is eval-only here. The 3.57 GB download exceeds the 3 GB per-task default and needs an explicit instruction. The form has not been submitted.
- Also found in these papers (PROPOSED as optional eval-only candidates, not decided): GenBuster++ (`l8cv/GenBuster-plusplus`, MIT, 1.35 GB, not gated) which the motion-bias audit uses as its motion-balanced set; Magic Videos (`mgiant/magic_videos`, 6.33 GB, not gated, no license tag or README found), whose real and generated clips differ in duration and fps (native-scale paper Table 9 p18) and so should be audited before use.
- MintVid and AIGVDBench: neither appears in any of the six papers, so nothing is proposed for them from this triage. (AIGVDBench is already the designated cross-dataset check in the Context Document.)

### P-5 (PROPOSED) "Native resolution" entry under limitations, and manifest fields to keep
- Limitation entry: "The locked input is the full frame resized to 224x224. Native-scale detection (arXiv 2604.04634, Table 7 p9) reports that on high-resolution test videos resizing to 224 scores 73.69 against 83.20 for dynamic resolution up to 720p, and cropping to 224 scores 62.62 (Qwen2.5-ViT backbone, not CLIP ViT-B/16, so not a measurement of our model). VINA (Table 8 p9) gains 2.0 mean accuracy going from 256 to 512 pixels. We accept the loss for cost and for consistency across datasets, and do not claim performance at native resolution."
- Manifest fields to keep for any later native-resolution or aspect-ratio ablation: original `width`, `height` (not in schema as numbers, see P-3), `video_bitrate_bps` (not in schema), `frame_rate` (in schema), `codec` (in schema), `duration_sec` (in schema), plus the 8 `frame_timestamps` (in schema).
- Related open point (TBD, not a lock change): the lock says "full frame, 224x224" but not whether non-square frames are stretched or letterboxed; the native-scale paper argues stretching distorts aspect ratio, VINA uses shorter-side resize plus center crop (which would conflict with "full frame").

## Corrections and measured facts, 2026-10-16 (DF40 probe 2, GenVidBench pairs)

Details: `reports/df40-probe-2.md`, `reports/genvidbench-pairs.md`, `reports/genvidbench-labels.md`. Tags: MEASURED = observed on a file or API response; INFERRED = deduced.

**(a) MacBook chip (MEASURED).** The Mac is a base Apple M5 (10 cores), 32 GB, not an M5 Pro (`reports/m0-env-baseline.md`). The project still plans as a base M4. CLAUDE.md updated.

**(b) GenVidBench size (MEASURED).** The labelled set has **141,995** videos, not 143,400: real 33,547 (Vript 20,131 + HD-VG-130M 13,416), fake 108,448. Eight fake generators (ModelScope, Pika, T2V-Zero, VideoCrafter2 in Pair1; CogVideo, Mora, MuseV, SVD in Pair2). No Sora, Kling or OpenSora in the labelled set. Missing against the expected 143,400: HD-VG real 437, MuseV 484, SVD 484. The `cogvideo_mora_svd_ms_fix.tar` bundles four archives of the same byte sizes as the repo's own cogvideo, mora, svd and ms archives (MEASURED sizes; identical content INFERRED), so it does not appear to restore the missing videos.

**(c) DF40 facts.**
- Earlier, unmeasured on disk (README only): the processed release is face-cropped frames; fake images only; 93 GB test, 50 GB train. Still unverified on an image.
- Measured earlier from the JSON path files (`reports/df40-probe.md`): PNG frame paths, 32 frames per video (median), uniform spacing, test and val identical, no fps or timestamps.
- Measured 2026-10-16: **(i)** 107 of 113 DF40 Drive zips return "Quota exceeded", including every face-swap processed and original-video zip, so no zip was downloaded and no image, crop size or original-fake-video metadata is measured (MEASURED). **(ii)** For the 122 local FF++ c23 originals that list 32 frames in `faceswap_ff.json`, the listed frame indices equal `np.linspace(0, N-1, 32, dtype=int)` exactly, N being the file's OpenCV frame count (MEASURED); 124 of 124 matches are subsets, two videos list 31 frames. So frame selection is re-derivable from the original video. **(iii)** The preprocessing code writes aligned face crops (dlib, scale 1.3, 256 px) to `frames/` and full frames to a separate `frames_wocropface/` folder that the released JSON never references (MEASURED from source). Whether the released crops reproduce from the originals is UNKNOWN.

**(d) GenVidBench archive map (sizes MEASURED; counts from label files MEASURED).**

| Group | Archive(s) | GB | Holds | Videos |
|---|---|---|---|---|
| Pair1 | vript.rar | 49.191 | real, Vript | 20,131 |
| Pair1 | ms / pika / t2vz / vc2 .rar | 2.750 / 8.377 / 5.269 / 8.442 | fake, one generator each | 13,501 each |
| Pair2 | hd_vg_130m.7z.001-004 | 80.019 | real, HD-VG-130M | 13,416 |
| Pair2 | cogvideo / mora / musev / svd .rar | 3.943 / 5.592 / 25.987 / 4.464 | fake, one generator each | 13,853 / 13,853 / 13,369 / 13,369 |
| 6.7m | OpenAI_Sora.zip, keling.zip, OpenSora_13800.tar.gz | 0.490 / 1.379 / 3.134 | fake, Sora / Kling / OpenSora | no labels found |
| fix tar | cogvideo_mora_svd_ms_fix.tar | 16.750 | bundle of cogvideo, mora, svd, ms_v3 | duplicates (INFERRED) |

- Minimum for all 8 generators with a real set: 8 fake archives (64.824 GB) + vript.rar (49.191 GB) = **114.015 GB**; the full labelled set (Pair1 + Pair2) is 194.034 GB (MEASURED sizes; the choice of vript as the real source and fake subsampling to balance are INFERRED).
- Pairing (MEASURED): **Pair2** real and fake are matched by prompt: every fake file name carries the HD-VG caption of the real clip with the same 5-digit index (13,853 of 13,853 CogVideo, 13,853 Mora, 13,369 MuseV, 13,369 SVD) and the real name carries the YouTube ID from the HD-VG list (13,416 of 13,416); 12,953 indices have all five clips. **Pair1** real (Vript) and fake (VidProM prompts) are matched by neither prompt nor source (0 of 13,501 prompts equal a Vript caption; no shared ID), but its four generators share the same 13,501 prompts.
- The two pairs use disjoint generators and disjoint real sources, so a generator hold-out is also a real-source hold-out (MEASURED).
- `docs/data_prep_spec.md` says `pair_id` is null for "most of GenVidBench"; Pair2 (48% of the labelled videos) can populate `pair_id` from the index (MEASURED data).
## DF40 community video mirror (`ohjoonhee/DF40-Fake-Videos`), 2026-10-16

Details: `reports/df40-hf-mirror.md`. Tags: MEASURED / INFERRED.
- **Coverage (MEASURED).** Public, ungated, no dataset card or licence shown, unofficial. 42 zips (test 22, train 20), 74.06 GB; names and sizes equal the 42 official Drive original-video zips (`df40_videos`). All 23 face-swap and face-reenactment methods are present in at least one split; all 17 entire-face-synthesis and face-edit methods are absent (expected). Missing per split: test e4s; train deepfacelab, uniface, heygen.
- **Face swap is the official FF++ FaceSwap video, full frame (MEASURED).** `train/faceswap.zip` (720 videos, 600x480 to 1920x1080, H.264 25/30 fps): all 720 IDs equal the 720 train fakes in `faceswap_ff.json`; for 644 of 644 videos with 32 listed frames the JSON indices equal `np.linspace(0, N-1, 32)` with N the video's measured frame count; 76 shorter lists are subsets. For the 95 IDs we also hold locally, the file is SHA-256 identical to the V1 FF++ FaceSwap c23 video. So DF40's FF-domain `faceswap` fakes are FF++'s own FaceSwap videos (identity shown for 95 of 720, the rest INFERRED).
- **Reenactment is not full-frame (MEASURED).** `train/oneshot.zip` (719 videos): all 256x256, 60 or 72 fps, 2.4x the frame count of the matching original at the same duration. Its JSON was not checked (not held), so the correspondence to DF40's JSON is UNTESTED.
- **Real side (MEASURED).** The matching real videos are FF++ youtube c23 originals; we hold 96 of the 720 train target IDs (124 of 859 across all splits).
- **Verdict: PARTIAL.** Face swap: usable full-frame and traceable to DF40's entries. Reenactment: output is face-sized, so not usable as full-frame. Rights: the mirror shows no licence; DF40's own terms and FF++'s terms apply (not checked).
## RATIFIED recipe note R-1 = recipe r1, baseline "N0" (proposed 2026-10-18; ratified 2026-10-20, Prompt 15)
**Status: RATIFIED and FROZEN.** The rules below define recipe `r1` (baseline "N0"). Any normalisation that changes them (duration, fps or resolution normalisation, letterboxing, a different kernel or index rule) is a new recipe `r2` with its own `extraction_recipe_version`. r1 outputs (pixel master under `pixels/<dataset>/r1/`, manifests with `extraction_recipe_version = r1`) are never overwritten.

Original proposal text:
`configs/extraction.yaml` (recipe r1) fixes 8 frames, 224, uniform sampling, but names no resize kernel and no index rule. The sampler (`src/dfd/data/sampler.py`) uses, for train and eval alike:
- **Resize:** the whole frame is stretched to 224x224 (ruling 2026-10-18: no letterbox, no crop) with PIL `Image.BICUBIC` on uint8 RGB. PIL antialiases when downscaling. This matches CLIP's own preprocessing kernel (`Resize(224, interpolation=BICUBIC)`), although CLIP resizes the short side and then centre-crops, while we stretch.
- **Frame indices:** N = number of decoded frames (checked against ffprobe's packet count on every video); indices = `np.linspace(0, N-1, 8, dtype=int)` (floor). This is the rule DF40's released frame lists follow exactly (reports/df40-probe-2.md, df40-hf-mirror.md). Frames come from a sequential decode, not seeks. Timestamps = frame pts minus stream start_time, in seconds.
- **RGB conversion:** libswscale defaults (via PyAV `to_ndarray(format="rgb24")`).
Done (2026-10-20): `configs/extraction.yaml` records `resize_kernel: pil_bicubic_stretch` and `index_rule: linspace_floor_decoded` under `recipe_version: r1`.

## DF40 mirror train/: which methods are full frame (2026-10-20, MacBook; details in reports/downloads-mac.md "Stage 5")
- **MEASURED** (all 20 train zips of `ohjoonhee/DF40-Fake-Videos`, 14,622 videos, ffprobe on every video, CRC OK on all 20):
  - **Full frame, 10 methods:** the 8 face-swap zips (blendface, e4s, facedancer, faceswap, fsgan, inswap, mobileswap, simswap; 6,143 videos at FF++ native resolutions 600x480 to 1920x1080, 24/25/30 fps) plus 2 reenactment zips: **sadtalker** (708 videos, mpeg4, 25 fps, 5.0 to 6.24 s) and **wav2lip** (716 videos, h264, 25/30 fps, 5.1 to 6.4 s).
  - **Face-sized, not full frame, 10 methods:** the other reenactment zips (dagan, facevid2vid, fomm, hyperreenact, lia, mcnet, mraa, oneshot, pirender, tpsm; 7,055 videos) are all 256x256.
- **INFERRED:** under the locked full-frame input rule, only the 10 full-frame methods are candidate DF40 training sources; the 256x256 methods would be face crops, which the lock forbids as model input. This is a reading for your ruling, not a lock change.
- **Open item:** confirm the real-video side for sadtalker and wav2lip, i.e. which source videos (and which FF++ IDs, or other sources) each clip was driven from. Their 5 to 6.4 s durations do not match the FF++ originals that the face-swap fakes follow (median 13.8 to 16.6 s), so the pairing used for face swap (target/source FF++ IDs in the file name) cannot be assumed for them. **MEASURED naming:** both zips name clips `<3-digit FF++ ID>_<11-character YouTube-style ID>_<5-digit number>.mp4` (e.g. `001_bLGTrz1Zolk_50015.mp4`, the same names in both zips; sadtalker under `sadtalker/`, wav2lip with no folder). INFERRED and unconfirmed: the FF++ ID is the driven identity and the YouTube-style ID plus number name the driving (audio) source; that is exactly what needs confirming.
