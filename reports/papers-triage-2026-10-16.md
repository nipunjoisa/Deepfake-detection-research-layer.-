# Full-text triage of six papers (2026-10-16)

Machine: ASUS (Windows). Task `papers-triage-2026-10-16`. Replaces the earlier abstract-level triage.

## How this was read
- All six PDFs were downloaded to `research/papers/` (gitignored) and read from their text layer (extracted with pypdf from the Anaconda base Python, nothing installed). Figure images were not inspected; numbers quoted from figures come from the PDF text layer and are marked "Fig.".
- "p." is the page of the downloaded PDF. "Table/§" are the paper's own labels.
- Downloads (expected sizes checked first with HEAD): UNITE 8.0 MB, motion-bias 33.4 MB, Real Data Lies 15.9 MB (PDF taken from the PMLR page's `fang26s.pdf` link on `mlresearch/v306`), native-scale 11.1 MB, VINA 2.2 MB, DF26 7.5 MB. All succeeded. DF26's PDF at `https://arxiv.org/pdf/2609.07369` (latest version, v1 dated 7 Sep 2026) returned a full 16-page file this time, so no HTML or v1 fallback was needed. `a_UNITE` is byte-identical (same SHA-256) to the existing `10_Synthetic_Video_Detector_Research_Paper.pdf`.
- Metadata-only lookups (no data downloaded) were used for release status: Hugging Face dataset info, GitHub repo pages, and arXiv abstract pages.
- Extra checks beyond the PDFs: none downloaded; no environment set up.

| Paper | Read | Not read |
|---|---|---|
| a. UNITE | Fully: all 11 PDF pages (main text and references) | The separate Supplementary.pdf (it exists in the authors' GitHub site repo, 1.4 MB; padding and AD-loss sensitivity ablations are said to be there) |
| b. Motion bias | Fully: all 19 pages incl. appendix | nothing |
| c. Real Data Lies | Fully: all 18 pages incl. appendix | nothing |
| d. Native scale | Fully: all 27 pages incl. appendix | nothing |
| e. VINA | Fully: all 24 pages incl. appendix | nothing |
| f. DF26 | Fully: all 16 pages incl. supplementary | HF `README.md` and `LICENSE.md` (behind the access gate) |

---

## a. UNITE (CVPR 2025), arXiv 2412.12278v2

**What it claims.** A single detector (UNITE) can detect face-manipulated videos, background-manipulated videos and fully AI-generated video, by using full frames, frozen SigLIP-So400m features, a small transformer, and an attention-diversity (AD) loss that stops attention collapsing onto the face (Abstract p1; §3.4 p4).

**Training data and backbone, input, frames, sampling.**
- Training data: FaceForensics++ (c23) and SAIL-VOS-3D, "synthetic (although not AI-generated) GTA-V game videos featuring human subjects" (§4.1 p5). No video from a text-to-video or image-to-video model is in training. How the "real" class is formed for the GTA-V part is not stated (see shortcuts).
- Backbone: frozen SigLIP-So400m (ViT, 400M params), frames resized to 384x384, 729 tokens x 1152 dims per frame (§3.2 p3). Trainable part: 4-block transformer, 12 heads, sine-cosine positional encoding (§3.3 p3-4; depth ablation Fig. 6 p8).
- Frames: every other frame is taken and a sample is 64 consecutive such frames (n_f = 64) (§3.1 p3). Clips shorter than 64 are padded (ablation in the supplementary, not read).
- Loss: L = 0.5 CE + 0.5 AD (§4.2 p5). AdamW lr 1e-4, batch 32, 25 epochs, 8 TPUv3 chips, TensorFlow (§4.2 p5).

**Evaluation sets and headline numbers.** Eval: FF++ (in-domain), CelebDF, DeeperForensics, DeepfakeTIMIT, HifiFace, UADFV, AVID (background inpainting, samples supplied by the AVID authors), GTA-V (in-domain), DeMamba validation split, and the 10 New York Times quiz videos (§4.1 p5). All from Table 1 (p6):
- Trained on FF++ only vs FF++ + GTA-V, accuracy: CelebDF 72.61% to 95.11%; DeeperForensics 91.35% to 99.62%; HifiFace 63.63% to 75.62%; AVID 41.67% to 100%; GTA-V 60.16% to 100%; DeMamba 61.47% to 87.12% (AUC 57.38% to 93.75%); NYTimes 50% to 80%.
- Table 3 (p7): on the DeMamba validation split UNITE (not trained on DeMamba) averages precision 92.76% and recall 89.60%, versus detectors trained on the DeMamba training split (e.g. FTCN-CLIP-B 92.21% / 86.18%, MINTIME-CLIP-B 91.55% / 87.62%).
- Table 4 (p7): 3-class (real / partially manipulated / fully synthetic) accuracy with FF++ + GTA-V: DeMamba 65.84%, AVID 62.50%, CelebDF 70.17%.
- Fig. 4 (p7) ablation: CE-only vs AD-only vs CE+AD, always best with both; Fig. 5 (p8): accuracy rises as inference frames go 1, 8, 16, 32, 64.
- Note: the paper's "AUC" is defined as the area under the *precision-recall* curve (§4.2 p5).

**Shortcuts and biases.** There is no shortcut or leakage control in the paper: no duration, resolution, fps, codec, watermark or real-source analysis. Observations that bear on it: (i) GTA-V scores 100% on every metric when it is in training (Table 1 p6), which suggests it is trivially separable; the paper does not say what real data accompanies the GTA-V fakes (inference: every GTA-V clip is a "fake"). (ii) The DeMamba validation split is the GenVideo-style dataset; paper b found that GenVideo's real videos are stored at 3 fps and 298x224 while its fakes range from 512x320 to 1920x1080, with average duration 15.52 s real vs 2.98 s fake (b §3 p4-5), and paper c finds its real videos are the lowest-quality tier (c Fig. 3 p5). So the headline full-scene numbers were measured on a dataset with known real-vs-fake shortcuts. This is an inference from b and c, not something UNITE tested.

**Code / data release and terms.** The paper text contains no code or checkpoint link. The authors' repo `github.com/Rohit-Kundu/UNITE` (created 2025-06-07, license none) is only a project website: `README.md` ("Official website for our CVPR 2025 paper") plus `index.html` and `static/` including `Supplementary.pdf`. I saw no model code or weights in its file tree. UNITE's own datasets are third-party (FF++, SAIL-VOS-3D, etc.).

**Relevance to us.**
- *Exactly what is its "fully synthetic" training data?* SAIL-VOS-3D (GTA-V game footage), "not AI-generated" (§4.1 p5, Conclusion p8). Not a real AI-video generator.
- *Joint training on both domains, and transfer in both directions?* Joint training on FF++ plus GTA-V, yes. Transfer: face to full-scene is measured only as the FF++-only baseline (DeMamba 61.47% accuracy, GTA-V 60.16%, Table 1 p6). Full-scene to face (training with no face data and testing on faces) is never run. So one direction only.
- *Shortcut/leakage control?* None (see above).
- *Code or checkpoint released?* Not found (website-only repo; no link in paper).
- *Does it pre-empt "joint training on DF40-type face forgery plus real AI-generated video, with a shortcut audit, transfers across the boundary"?* **Partly.** It pre-empts the generic idea that one frame-sequence detector can span face forgery and AI video, and that adding non-face synthetic data helps face datasets (CelebDF 72.61% to 95.11%). It does not pre-empt: real AI-generated training video; the reverse direction; an audited protocol; a PEFT CLIP model; or an evaluation free of known shortcuts. UNITE's gain on DeMamba (87.12% accuracy) is cross-dataset but on a dataset with known real-vs-fake mismatches.
- Useful design facts for us: 64-frame context and the frames-vs-performance curve (Fig. 5 p8; exact values are not in the text layer, only the trend), and the AD-loss finding that a CE-only model attends to faces (Fig. 3 p6).

**Limitations.** Stated: none in a dedicated section. Ours: tiny evaluation sets (AVID and NYTimes are 12-ish and 10 videos; AVID accuracy 41.67% / 100% imply a handful of clips: inference from the percentages, the clip count is not stated), no seeds or confidence intervals, a metric named AUC that is not ROC-AUC, the supplementary unread, and no released code.

---

## b. Dataset Biases and Shortcut Learning in Motion-Based AI-Generated Video Detection, arXiv 2607.00948v2

**What it claims.** Four recent motion-based detectors owe much of their reported performance to sampling/preprocessing biases and to a motion imbalance in their datasets (AI-generated videos move less than real ones); performance collapses to near random on a dataset without that imbalance; a frequency-based per-frame detector is unaffected (Abstract p1; §1 p2). It is an audit, not a new method (§1 p2).

**Detectors, data, sampling.**
- Four detectors: D3 (Zheng et al., second-order feature differences, training-free), ReStraV (Internò et al., MLP on 21 trajectory features of DINOv2 embeddings), Over-Coherence (Brokman et al., cosine similarity of consecutive frame embeddings, training-free), NSG-VD (Zhang et al., diffusion score function plus inter-frame differences, MMD against a real reference set) (§1-§2 p2-3).
- Datasets (Table 6 p14): GenVideo (7,660 AI / 10,000 real), VidProM (24,997 / 24,999), Over-Coherence (1,680 / 4,000), WaveRep (2,400 / 295), GenBuster++ (1,000 / 1,000). GenVideo is the DeMamba dataset (Chen et al.).
- Unified protocol for the motion-bias study (§4 p7): 8 fps over a 2-second interval (16 frames); videos with fps < 8 or duration < 2 s are discarded (Table 6: VidProM AI 24,997 to 17,943); PNG frames; shorter side resized to 224, center crop 224x224; per-detector normalisation.

**Findings with numbers.**
- Sampling bias in D3 (§3 p3-4, Table 1 p4): GenVideo real videos are stored at 3 fps (original MSR-VTT is 25-30 fps) and D3 samples at 8 fps, duplicating frames. Replacing them with the high-fps originals drops average AUC from 0.9730 to 0.7994 (drop 0.1736).
- ReStraV (Table 2 p5): 18,715 of 24,997 AI test videos trigger frame duplication or repetition vs 2 of 24,999 real. A single feature (minimum consecutive distance, which is 0 with duplicates) gives average AUC 0.9324 against 0.9859 for the full model. On the unbiased OpenSora subset ReStraV still reaches 0.9355. Their plot (Fig. 1 p5) shows AI videos with lower distances than real, the opposite of ReStraV's premise.
- NSG-VD (§3 p5-6, Table 3 p6): eight frames uniformly spaced over the whole video, so average gap is 1.94 s for real (15.52 s clips) vs 0.3725 s for AI (2.98 s clips); the code does not divide by delta-t. Real videos are all 298x224; AI videos range from 512x320 to 1920x1080. AUC 0.9642 (JPEG before downscale, original) vs 0.9677 (no JPEG) vs 0.6848 (JPEG after downscale): drop 0.2794.
- Motion bias metric (§4 p7): standard deviation, across a video, of the mean absolute pixel difference between consecutive frames. AI videos have lower values than real in GenVideo, VidProM, Over-Coherence and WaveRep datasets; GenBuster++ is balanced (Fig. 3 p8).
- Table 4 (p9), AUC, original / rebalanced / blur attack: GenVideo: D3 0.7941 / 0.6728 / 0.4563; ReStraV 0.7130 / 0.6448 / 0.4736; Over-Coherence 0.7221 / 0.5561 / 0.2532; the motion metric alone 0.7224 / 0.5024 / 0.6628. **GenBuster++ (original): D3 0.4843, ReStraV 0.5154, Over-Coherence 0.5434, motion metric 0.5023.**
- Rebalancing (§4 p7): 100 bins on the motion metric, majority class undersampled to the minority per bin. Average AUC drops: D3 -0.0970, ReStraV -0.0650, Over-Coherence -0.1127 (§4 p8).
- Blur attack: 7x7 Gaussian blur on one random frame of each AI video; average drops D3 -0.3795, ReStraV -0.2202, Over-Coherence -0.5693 (§4 p8).
- Table 5 (p9): WaveRep (DINOv2, per-frame, predictions averaged; frames read at 224x224 and upscaled to 504x504) AUC original / rebalanced / blur: GenVideo 0.9893 / 0.9895 / 0.9889; VidProM 0.9795 / 0.9777 / 0.9786; GenBuster++ 0.9191 / 0.9107 / 0.9144.

**Shortcuts and biases** (the paper's whole subject): motion magnitude, fps duplication, duration-dependent frame gaps, resolution and JPEG-order artifacts, real-source mismatch. Their recommendation (§5 p9): match real and AI videos on duration, fps and resolution; compare any detector against a trivial non-learned baseline.

**Code / data release and terms.** No code release for this paper is stated in the text. Dataset licenses (A.6 p19): GenVideo CC BY-NC 4.0, VidProM CC BY-NC 4.0, Over-Coherence "Unknown", WaveRep "Unknown", GenBuster++ MIT (`huggingface.co/datasets/l8cv/GenBuster-plusplus`; I checked: not gated, license tag mit, one 1.35 GB zip).

**Relevance to us.**
- *Which four detectors, datasets, how motion bias measured, unbiased dataset, rebalancing and spatial-augmentation tests, how frames were sampled:* see above. The "unbiased" set is GenBuster++, constructed by extracting prompts from real videos and keeping only AI videos that human experts judged real (§4 p7).
- *Does it apply to a per-frame CLIP model with 8 uniformly spaced frames?*
  - Directly evidenced: a per-frame DINOv2 detector (WaveRep) is unaffected by rebalancing and the blur attack (Table 5 p9). The paper's attacks target inter-frame differences. Fixed-resolution/JPEG-order preprocessing artifacts change results for NSG-VD (Table 3).
  - Inference (not tested in the paper): our model is per-frame, so the motion-difference shortcut itself cannot act through a temporal feature. Risks that remain: (1) any scene-content cue correlated with motion (e.g. static AI scenes vs real footage with cuts) is visible in single frames; (2) if the Phase 2 temporal module (TBD) sees frames uniformly spaced over the whole video, gap = duration/7, which is the NSG-VD bias; (3) fps, duration, resolution and codec mismatches between real and fake in our datasets apply to any model, per-frame or not. We should measure these in our own manifest rather than assume.
- Practical: the "trivial non-learned baseline" advice is the basis of the audit controls proposed in `docs/corrections.md`.

**Limitations.** Stated: rebalancing fixes only the measured imbalance; no dataset can be guaranteed bias-free (§5 p9). Ours: only four mostly training-free detectors; GenBuster++ is small (1,000 + 1,000) and human-filtered to look real; the filter (>= 8 fps, >= 2 s) removes 28% of VidProM AI videos (Table 6), changing the sample; the blur attack hits only AI videos (asymmetric); WaveRep was not stress-tested beyond the same three conditions.

---

## c. Real Data Lies: Unveiling and Closing the Quality Shortcut in Generalizable AI-Generated Video Detection (ICML 2026, PMLR v306 fang26s)

**What it claims.** Detectors trained on GenVideo-style data learn to use video *quality* as a proxy for "fake" because the real training videos are lower quality than the generated ones; they then fail on real videos of equal or higher quality. Training on quality-matched real/fake pairs and then expanding to cover the full quality range fixes much of it (Abstract p1; §3-4 p3-8).

**Training data, backbones, frames.**
- Protocol (§3.1 p4): train on 10,000 Pika videos + 10,000 real; validate on 1,000 SEINE + 1,000 real; test on 9 GenVideo generators (HotShot dropped) each against 1,000 real videos; AUC averaged. The real-data source is the controlled variable.
- Real sources: Kinetics-400, Youku-mPLUG, MSR-VTT (GenVideo), Vript, HD-VG-130M (GenVidBench), OpenVidHD (GenBuster++), InternVid-AES, RealVSR, UltraVideo (§3.1 p4).
- Detectors: 5 image-level (NPR, SAFE, AIDE, DINOv2-L, DINOv3-L) and 4 video-level (TimeSformer, VideoMAEv2-B, DeMamba-XCLIP, NSG-VD); for image detectors the 8 frame scores are averaged (§3.1 p4). AdamW, weight decay 0.1, lr 1e-5 (image) / 1e-6 (video), seed 42, max 30 epochs with early stopping (§3.1 p4).

**How quality was measured and where the gap is** (DOVER Overall Score, technical plus aesthetic fused; §3.1 p4). Fig. 3 (p5) scores: Kinetics-400 30.85, MSR-VTT 24.58, Youku-mPLUG 35.71 ("low quality"); InternVid-AES 51.30, Vript 47.09, HD-VG-130M 44.44 ("high"); OpenVidHD 70.48, RealVSR 60.77, UltraVideo 64.10 ("ultra-high"); AI-generator mean 52.76 (Pika 52.84, Sora 61.59, ModelScope 42.00).
Direction: models trained on low-quality real (Kinetics-400 + Pika) do well on low-quality real test sets and degrade on higher-quality ones. VideoMAEv2 trained on Kinetics-400 scores AUC 95.54 on Kinetics-400, 91.54 Youku, 95.36 MSR-VTT, but 74.90 InternVid-AES, 76.28 OpenVidHD, 74.24 RealVSR, 61.03 UltraVideo (Fig. 4 p6); the pattern is "model-agnostic" across the 9 detectors (Fig. 2 p5). Training on UHQ OpenVidHD gives the opposite pattern. Training on quality-matched InternVid-AES generalizes across all tiers (Fig. 4 p6; density match in Fig. 5 p6).

**Fix and results.** "Aligned": swap Kinetics-400 for InternVid-AES (quality matched to Pika). "Expanded": add an LQ pair (Kinetics-400 real / OpenSora fake) and a UHQ pair (OpenVidHD real / DynamiCrafter fake), 10,000 videos each (§4.1-4.2 p7). Table 1 (p7) overall mean AUC, Biased / Aligned / Expanded: DINOv2 84.07 / 89.81 / 94.83; DINOv3 87.09 / 86.59 / 93.70; VideoMAEv2 81.70 / 87.78 / 93.39; DeMamba 85.18 / 92.27 / 94.40; SAFE 77.24 / 77.33 / 85.15; AIDE 85.30 / 87.02 / 92.92; TimeSformer 79.11 / 81.13 / 89.99. Average gain 3.18 (aligned) and a further 6.06 (expanded) (§4.3 p8). On GenVidBench cross-dataset (Table 4 p9): DINOv2 84.32 / 89.09 / 91.17.

**Shortcut statements.** The paper's own subject. It also states that real data in GenVideo is LQ, in GenVidBench both Vript (train) and HD-VG-130M (test) are "High Quality" and similar, and in GenBuster-200K / GenBuster++ UHQ (§5.1 p9): each benchmark's real data sits in a narrow quality band. It makes no statement on duration, fps, codec or watermark.

**Code / data release and terms.** Code: `github.com/Umbreller-F/Real-Data-Lies`, the link in the abstract (checked: exists, Apache-2.0, last push 2026-09-16, README documents training/eval for 9 detectors, split ID files under `assets/split/`, DOVER analysis code). Data: the repo points to the third-party hosts (Kinetics, OpenVid-1M, GenVidBench for Vript and HD-VG, GenVideo on ModelScope for the 19 fake generators); the authors' own InternVid-AES subset is on `huggingface.co/datasets/umbreller/RDL-InternVid-AES` (12,000 videos in 20 GB tar volumes, "academic research only" per the README); I did not open that dataset page.

**Relevance to us.**
- GenVidBench's real sources (Vript, HD-VG-130M) are the ones this paper puts in the HQ tier (47.09 and 44.44, just under the AI mean 52.76, Fig. 3 p5), so inside GenVidBench the quality gap is small by this measure.
- Our mixed training and cross-domain test (DF40 to GenVidBench and back) combine real sources of different quality: DF40's real videos are FF++ (c23) and Celeb-DF, which this paper did not score. A quality gap that differs by domain could masquerade as domain transfer, so a per-dataset DOVER (or similar) score, real vs fake, belongs in the audit. (Inference; the paper has no face-forgery data.)
- The paper's remedy (add extra real/fake pairs from other datasets) conflicts with the locked rule "training data is DF40, GenVidBench and CoCoVideo only"; I am not proposing to change that, only to measure first.

**Limitations.** Stated (§5.2 p9): the quality tiers are coarse and empirical; DOVER is a proxy for human perception; the method is "relatively passive" (selection, not active augmentation). Ours: single generator (Pika) in training; seed 42 only, no confidence intervals; quality is correlated with other properties (resolution, bitrate) that are not separated; 10,000 videos per source cap.

---

## d. Preserving Forgery Artifacts: AI-Generated Video Detection at Native Scale (ICLR 2026), arXiv 2604.04634v1

**What it claims.** Fixed-size resizing/cropping (e.g. 224x224) discards high-frequency forgery traces; a Qwen2.5-VL ViT that takes native-aspect, variable-resolution, variable-length video does better. Plus a 140K-video training set from 15 generators and a "Magic Videos" benchmark of recent generators (Abstract p1; §1 p2).

**Training data, backbone, input, frames.**
- Training: 70K AI videos + 70K real (§4.1 p6). AI: VBench-sampled videos from 15 models (Table 8 p18: 70,692 fake, 240p to 720p, 6-60 fps, 1-12 s). Real: stated as MSVD and Kinetics in §4.1 p6, but as Kinetics-400 only, "matched to the resolution, duration and encoder distribution of the generated videos", in Appendix A.1 p19 (inconsistency).
- Validation: 1,003 Movie Gen fakes and 1,000 Panda-70M real (Table 9 p18).
- Backbone: Qwen2.5-VL ViT (32 layers, 3D patches 2x14x14, 668.7M parameters, Table 12 p23), full fine-tune lr 1e-5 (LoRA r=16 and linear probe also tested), 5 epochs (§4.1 p7).
- Frames/resolution: video decoded at 2 fps; training uses 8 random *consecutive* frames, evaluation the *central* 8 frames (§4.1 p7); each frame resized to the largest size inside a pixel range keeping aspect ratio, ranges (224x224, 720x720) or (224x224, 448x448) (§4.1 p7).

**Evaluation sets and headline numbers.**
- Magic Videos (test): 6 recent generators (Wan 2.1, Wan-1.3B, Hailuo, Seaweed/Jimeng-S2.0, Seedance/Jimeng-S3.0, StepVideo) against real Mixkit (215) and Pexels (292) videos (Table 9 p18). Table 2 (p6) accuracy: Qwen2.5-ViT mACC 83.20, CLIP ViT-L/14 77.30, X-CLIP-L/14 80.63, NPR 71.74, TimeSformer 68.68. Table 3 (p7) mAP: Qwen2.5-ViT 93.28, X-CLIP-L/14 94.39, CLIP ViT-L/14 92.64.
- DVF test: AUC 97.6 average (Table 4 p8); GenVideo-Val: ACC 96.64, F1 90.64, AP 96.13 (Table 5 p8, Table 11 p23); DeepTraceReward: ACC 97.2 (Table 6 p8).
- **Native vs resized, Table 7 (p9) average accuracy on Magic / GenVideo:** random crop to 224: 62.62 / 93.50; random resize to 224: 73.69 / 95.52; dynamic [224, 448]: 81.19 / 96.01; dynamic [224, 720]: 83.20 / 96.64 (average of the two 78.06, 84.61, 88.60, 89.92). Frames T = 2 / 4 / 8: 82.93 / 84.99 / 88.60 average (Table 7). Tuning: linear probe 81.26, LoRA r=16 86.84, full 88.60 (Table 7).
- Robustness (Fig. 3 p10): relative accuracy under JPEG, H.264 CRF, downscale, crop on Movie Gen; all methods degrade under heavy spatial loss (§4.3 p10).

**Shortcuts and biases.** Resolution mismatch between training and test hurts (Fig. 1 p2: detectors trained on 720p or on <720p both drop when tested at the other resolution); detection accuracy correlates with generator quality (VBench score, Pearson 0.86 over 14 models; 0.92 for the 6 DiT models, B.2 p22). Observations from the tables: real test clips are 6-39 s at 15-60 fps while generated test clips are 5-8.2 s at 16-30 fps (Table 9 p18), so Magic Videos has a real/fake duration and fps mismatch of exactly the kind paper b warns about; the training real videos (Kinetics, up to 720p) are low-quality real in paper c's terms. No audit for these is reported.

**Release status and access.**
- Code: `github.com/mgiant/Qwen2.5ViT-AIGVDetection` (the project page in the paper). I checked: exists, 36 KB, last push 2026-06-09, no license file listed. README: training/eval configs, `scripts/video2frame_*.sh`, and links to two checkpoints (Qwen2.5ViT-448p and -720p) as Google Drive files (not opened).
- Magic Videos: README links `huggingface.co/datasets/mgiant/magic_videos`. Checked: not gated, no license tag, files `magic.zip` (6.33 GB), `pexels_500.jsonl`, `mixkit_500.jsonl`, no README (404). Terms are therefore unclear.
- The 140K training set is not distributed as one package that I could find. README "Training Set": VBench sampled videos (`github.com/Vchitect/VBench/tree/master/sampled_videos`) and Kinetics (`github.com/cvdfoundation/kinetics-dataset`); the repo tree has no data or ID lists. So it must be rebuilt from public sources, and whether the exact 140K list is published is not determined.

**Relevance to us.**
- *Any experiment comparing native vs resized input?* **Yes**, Table 7 (p9) above. On Magic Videos, resizing to 224 (73.69) is 7.5 points below dynamic [224, 448] (81.19) and 9.5 below dynamic [224, 720] (83.20); cropping to 224 (62.62) is a further 11.1 points below resizing, 20.6 below [224, 720]. Averaged with GenVideo the gaps are 4.0 and 5.3 points (84.61 vs 88.60 / 89.92). On older, lower-resolution GenVideo the gap is small (95.52 vs 96.01 / 96.64) because its videos are low-resolution (§4.3 p9). Caveat: all of this is Qwen2.5-ViT, not CLIP ViT-B/16, and Magic Videos has the real/fake mismatches above.
- It also uses 224-pixel baselines trained on the same 140K set (Table 2 p6: CLIP ViT-L/14 77.30, X-CLIP-L/14 80.63 mACC) which are 2.6 to 5.9 points below Qwen2.5-ViT at native scale (83.20); that confounds backbone with resolution.
- Appendix C p22: baselines use 8 consecutive frames at 2 fps, shorter side 224, random/center crop to 224. This is not uniform sampling over the video.
- Magic Videos is a candidate eval-only set (large recent commercial generators), with its real/fake mismatch to be audited first.

**Limitations.** Stated (p10): the dataset ages quickly; native resolution costs more compute. Ours: abstract says 15 generators and Conclusion p10 says 18; Table 1 (p5) lists 450 / 584 videos for Wan2.1 / Wan-1.3B while Table 9 (p18) lists 215 / 292; real training source described two ways; a single run; no shortcut audit.

---

## e. VINA: Video as Natural Augmentation, arXiv 2605.21977v1

**What it claims.** Image-trained AI-image detectors collapse on frames from video (compression, blur, color range, resizing, video-model fingerprints). Training one detector on images and video frames together, with a cross-modal supervised-contrastive loss, fixes this in both directions (Abstract p1; §3 p4-5).

**Training data and backbone.**
- Three video+image mixtures (§4.1 p6): Pika-100k (GenVideo) + ProGAN-4class; GenVideo-100k + SD1.4 (GenImage); the 140K video set from paper d + DDA images (236k). The real videos include Kinetics (Fig. 3 p5) and MSR-VTT (Fig. 6 p15, GenVideo-val); the video sets are GenVideo's and paper d's.
- Backbone: DINOv3-L, one MLP head, fully tuned; also CLIP ViT-L and DINOv2 ViT-L (Table 3 p8). AdamW, 10 epochs, lr 1e-6, batch 64, CM-SupCon weight 0.05, temperature 0.07 (§4.1 p6-7).
- Input: shorter side resized to 256 then 256x256 crop; **one frame per clip** in training (random frame, random crop, flip); inference uses the middle frame with center crop (§4.1 p6-7).

**Evaluation and headline numbers.** 14 benchmarks: 4 video (Magic Videos, GenVideo-val, GenBuster++, DeepTraceReward), image (ForenSynths, UniFD, DiTFake, ARForensics, GenImage) and in-the-wild (Chameleon, SynthWildX, WildRF, AIGIBench, RR-Dataset) (Table 9 p17).
- Table 1 (p6), accuracy (video average / image average / overall): VINA (140k+DDA) 90.4 / 94.1 / 92.3; Qwen2.5-ViT (video-only) 85.0 / 65.4 / 75.2; WaveRep 72.4 / 81.1 / 76.8; B-Free 70.6 / 91.2 / 80.9; DDA 68.9 / 87.1 / 78.0.
- Table 3 (p8), mean accuracy by training data, **image only / video only / video+image**: CLIP ViT-L 60.0 / 64.8 / 85.7; DINOv2 ViT-L 61.5 / 68.6 / 86.5; DINOv3 ViT-L 64.7 / 72.7 / 88.8. Video-only training lowers image and in-the-wild accuracy (Chameleon 49.5 with DINOv3). Table 4 (p8): scaling image-only or video-only data does not help; joint does (140k+DDA 92.0 mean ACC).
- Table 5 (p8): CM-SupCon adds 1.1 mean ACC (90.9 to 92.0) over plain joint training; synthetic degradations (JPEG/WebP/HEIF, jitter, chain) reach 80.3 to 83.7 only.
- Table 8 (p9): ViT-L at 256 / 384 / 448 / 512 pixels gives mean ACC 92.0 / 92.5 / 92.6 / 94.0.

**Face-forgery data?** None in training. Evaluation: ForenSynths contains a "Deepfakes" subset (Table 9 p17); the paper reports "a clear degradation on Deepfakes" (appendix C text p18). No FF++, Celeb-DF or DF40 evaluation appears in the text.

**Does the image-to-video gain depend on frame sampling or backbone?** Backbone: no, the gain holds for CLIP, DINOv2 and DINOv3 (Table 3 p8). Frame sampling: no, test-time T = 1 / 2 / 4 / 8 uniformly sampled frames gives mean 90.29 / 90.59 / 90.54 / 90.38 (Table 21 p23), so one frame is enough; training only ever used one frame per clip.

**Shortcut statements.** Argues video frames bring natural degradation that image shortcuts (JPEG format bias etc.) cannot survive; after applying JPEG Q=96 to fake test images VINA drops 87.3 to 86.3 accuracy while SAFE falls 94.8 to 50.2 and Co-Spy 88.4 to 53.1 (Table 6 p8).

**Code / data release.** No code link in the text or link annotations. Datasets used are third-party (GenVideo, GenImage, DDA, paper d's 140K).

**Relevance to us.**
- Supports a per-frame image-style model trained jointly across modalities, using many frames per clip at inference with little gain (Table 21).
- Our `layer1_context.md` Claim A cites VINA as corroboration of unification. VINA unifies *images with video frames* of AI-generated content; it does not train on or evaluate face forgery video, and shows degradation on the Deepfakes subset (p18). Read as support for Claim A in the face/full-scene sense, it is weak. (See the proposed amendment.)
- Resolution (Table 8): 256 to 512 pixels gives +2.0 mean ACC, a hint that 224 limits accuracy on high-resolution content; not a CLIP B/16 result.

**Limitations.** Stated (p10): single frames only, no temporal modeling; limited interpretability. Ours: all baselines run by the authors from released checkpoints with differing preprocessing; no seeds or intervals; training mixtures are partly GenVideo, where paper c found a real-quality shortcut.

---

## f. DF26: We Cannot Tell Fake From Real Anymore, arXiv 2609.07369v1

**What it claims.** A controlled evaluation benchmark of single-person public-speaking video (271 real and 2,420 generated clips from seven recent generators) on which current deepfake detectors trained on FF++ are near chance, and so are humans (Abstract p1).

**Sources and construction** (§3-5 p3-5).
- Real: 271 clips (Table 4 p5): OpenVid-1M 197, TalkingCelebs 62, MAVOS-DD 12; 100 direct-to-camera, 71 official statements, 100 studio interviews. OpenVid-1M is CC-BY-4.0, MAVOS-DD CC BY-NC-SA 4.0, TalkingCelebs has "non-commercial licensing constraints" (§3.2 p4).
- Real filtering (§4 p4): sources at 1280x720 or 1920x1080, at least 5 s; OCR rejects any frame with text; exactly one face in at least 80% of sampled frames; manual curation.
- Fake: 7 generators (Table 1 p1): closed Wan 2.6, Veo 3.1, Grok Imagine 1.0, Kling 3.0 (text-to-video only, accessed through Higgsfield, March 2026; Official Statement scenario excluded for commercial models, six rejected requests; §5 p5); open Wan 2.2 A14B, HunyuanVideo 1.5, LTX 2.3 distilled (text-to-video and image-to-video; 1,626 videos, about 440 GPU-hours; §5 p5). 1,626 + 794 = 2,420.
- Matching: one scene prompt per real clip (Gemini 2.5, from frames), the same prompt for every generator; image-to-video starts from the real clip's first frame (§3.1, §4 p3-5).
- Format: "All clips are normalized to a fixed duration of 5 seconds and a fixed resolution of 1280x720 using H.264" (§3 p3). The HF card adds that duration is 4.01 to 6.04 s in practice. **Frame rate is not stated in the paper**; whether real and fake are quality-matched beyond resolution/duration/codec is not measured or reported.

**Detectors and numbers.** All trained on FF++; video-level AUROC (Table 5 p6), CDFv3 (Celeb-DF++) vs DF26:
GenD-CLIP 85.2 vs 54.2; GenD-PE 89.9 vs 69.7; GenD-DINO 82.6 vs 54.7; Effort 78.7 vs 44.0; FSFM 79.6 vs 52.6; ForAda 75.6 vs 56.6; DFD-HR 81.6 vs 63.5; DFD-FCG (temporal) 94.3 vs 48.2; PwTF-DVD (temporal) 92.3 vs 61.6. Frame detectors average 32 evenly sampled frames (§6.1 p6). Per generator (Table 6 p7): e.g. GenD-PE ranges 58.6 to 88.3; PwTF-DVD reaches 92.9 on Wan 2.2 T2V and 41.9 / 56.7 on HunyuanVideo 1.5. Closed vs open (Table 3 p4): DFD-FCG 34.5 vs 57.4, PwTF-DVD 48.3 vs 70.5. Retraining GenD-PE on one open generator's image-to-video clips lifts AUROC on unseen commercial generators to at least 93.1 on three of them (Table 8 p8). Humans: 76.0% on real, 52.6% on DF26 fakes (vs 74.5% CDFv3, 69.8% DeepSpeak v2), 232 sessions (Table 7 p7).

**Release status, access route and terms** (§8 p8 and the Hugging Face page; the dataset README and LICENSE.md are inside the gate and were not read):
- Route: `huggingface.co/datasets/DF26/DF26`, status "gated: auto", 3,830 files, 3.57 GB, license tag "other". The page also holds the generation and processing code.
- Paper wording, §8 p8: "DF26 is released as a controlled-access research benchmark for evaluating deepfake and AI-generated video detectors. Access is provided through a request form. Applicants must state their affiliation, research purpose, intended use, and agreement to the dataset terms of use before receiving access. The default use of DF26 is for held-out evaluation of pretrained or externally trained detectors. Training and fine-tuning are permitted only on the open-source subset and only under the predefined cross-generator protocol described in Section 6.2. The closed-source subset is strictly for evaluation-only and may not be used for training commercial models according to Higgsfield's terms of use, fine-tuning, distillation, or any other model-improvement procedures."
- HF gate prompt, verbatim: "DF26 is a controlled-access benchmark of real and AI-generated talking-head videos. By clicking Agree you accept the [DF26 Dataset License](LICENSE.md). Access is limited to researchers who identify themselves on this form. You may not use this dataset (or any content derived from it) to train, fine-tune, or otherwise develop a generative model. The closed-source generator subset is evaluation-only. Redistribution outside this repository is not permitted. Requests are approved automatically once submitted — fill out every field accurately, since incomplete or clearly false entries may be revoked on review."
- Form fields: full name; institutional / lab affiliation; country; **institutional email**; intended use; four checkboxes (no generative-model training; no redistribution; agree to the DF26 Dataset License "including the closed-source evaluation-only restriction, the leave-one-open-generator-out training rule, and all source-dataset terms"; accuracy and "individually accountable researcher").
- Contact: no named contact for access requests. Author emails on the first page: `shykula.pn@ucu.edu.ua`, `yermaand@`, `mishkdmy@`, `cechj@fel.cvut.cz`, `MishchukA@nas.gov.ua`. Because approval is automatic on form submission, a request email appears not to be needed; I did not submit the form.
- Unclear: the paper says the training rule is in "Section 6.2", but the retraining experiment is §6.3 (cross-reference error); the full text of the DF26 Dataset License was not readable. The TalkingCelebs and MAVOS-DD portions carry their own non-commercial terms.

**Relevance to us.**
- Eval-only fits our locks (training data is DF40, GenVidBench, CoCoVideo only). Its closed-source subset is eval-only by license anyway.
- Video and talking-head content sits on our face/full-scene boundary, like the digital-human sets named in the Context Document.
- GenD-CLIP (a CLIP detector like ours) reaches only 54.2 AUROC on DF26 after FF++ training (Table 5), a baseline to beat.
- Real-vs-fake quality matching is by construction (same prompt, same length, resolution, codec) but unmeasured; fps and bitrate are unstated.

**Limitations.** Stated (§7 p8): small (2,691 videos); visual modality only. Ours: internal inconsistencies in reported means (Table 5 lists GenD-PE at 69.7 but the Table 6 mean is 72.7, which equals the macro-average of its cells; Table 5 calls its numbers "pooled" yet PwTF-DVD 61.6 and DFD-FCG 48.2 equal the Table 6 macro means while Table S2 gives pooled 63.1 and 49.8); the closed-source clips exist only for two of three scenarios; human study volunteers are mostly technical students; fps unstated.

---

# Corrections to my earlier triage

| # | Earlier claim | Result | Evidence |
|---|---|---|---|
| i | UNITE trains on FF++ plus SAIL-VOS-3D (GTA-V) with a frozen SigLIP-So400m | **CONFIRMED** | §4.1 p5 (FF++ c23 + SAIL-VOS-3D GTA-V, "not AI-generated"); §3.2 p3 (frozen SigLIP-So400m, 384x384, 729 tokens, 1152-d). Added: transformer depth 4 / 12 heads, 64 consecutive frames (every other frame). |
| ii | VINA is DINOv3-L at 256x256 with one frame per clip, plus its joint-training gain | **CONFIRMED** (and quantified) | §4.1 p6: DINOv3-Large, 256x256, "we sample one frame per video clip". Gain, Table 3 p8, DINOv3 mean ACC: image-only 64.7, video-only 72.7, joint 88.8; headline video average 90.4, image average 94.1 (Table 1 p6, VINA 140k+DDA). The gain holds for CLIP ViT-L (85.7), DINOv2 (86.5) and DINOv3 (88.8) and is flat in test-time frame count (Table 21 p23). |
| iii | DF26 has 271 real and 2,420 fake videos from 7 generators | **CONFIRMED** | Abstract p1; Table 1 p1; §5 p5 (1,626 open-source + 794 commercial = 2,420). |
| iv | The motion-bias paper's main finding | **CANNOT MARK**: the wording of the earlier claim was not given in this task | What the full text says: for four motion-based detectors (D3, ReStraV, Over-Coherence, NSG-VD), part of the reported performance is due to fps/resolution/sampling biases (§3), and all collapse to AUC 0.48 to 0.54 on the motion-balanced GenBuster++ (Table 4 p9), while the per-frame frequency-based WaveRep stays at 0.92 to 0.995 (Table 5 p9). Note the limits: four detectors, mostly training-free, and the finding concerns motion-based detectors, not AI-video detection in general. |
| v | The native-scale paper has no 224-specific experiment | **MISMATCH** | Table 7 p9 has two 224-specific rows: "random crop to 224p" Magic 62.62 / GenVideo 93.50 (average 78.06) and "random resize to 224p" 73.69 / 95.52 (average 84.61), against dynamic [224p, 448p] 81.19 / 96.01 (88.60) and dynamic [224p, 720p] 83.20 / 96.64 (89.92). Appendix C p22 also trains baselines at 224 (resize shorter side to 224, crop). |

Further mismatches found while reading (not in your list):
- **UNITE "direct controlled existence proof" (Context Document Claim A):** UNITE's reported full-scene transfer is one direction (face to full-scene), on the DeMamba validation split, with no full-scene-only baseline (Table 1 p6). "Unification does not cost accuracy in either domain" is therefore shown for the face side, but not tested for the full-scene side against a full-scene-only counterpart.
- **VINA as corroboration of Claim A:** the paper unifies images and video frames of AI-generated content; it has no face-forgery video training and degrades on the Deepfakes subset it evaluates (§C p18).
- **Paper-internal inconsistencies noted:** native-scale paper (15 vs 18 generators; MSVD+Kinetics vs Kinetics-400; Table 1 vs Table 9 counts); DF26 (Table 5 vs Table 6 vs Table S2 means; §6.2 vs §6.3 cross-reference).
- **MintVid and AIGVDBench:** neither is mentioned in any of the six papers, so I cannot propose them from these papers. (AIGVDBench is already the designated cross-dataset check in `docs/layer1_context.md`.)

# Does any LOCKED decision look like it should change?
Nothing is changed or proposed to change. Three points to rule on:
1. **Input is the full frame, 224x224.** Native-scale (Table 7 p9) and VINA (Table 8 p9) both show resolution matters on high-resolution content (resize-to-224 is up to 9.5 points below dynamic ≤720p on Magic Videos, crop-to-224 20.6 points below; +2.0 mean ACC from 256 to 512 in VINA). They use other backbones and CLIP ViT-B/16 at 224 is a different regime, so this does not justify changing the lock. It does justify keeping each video's original width, height, bitrate and fps in the manifest, and noting "native resolution" as a limitation (proposed in `docs/corrections.md`). Whether to stretch or letterbox non-square frames into 224x224 is not stated in the lock; that is open (TBD), not a change.
2. **Uniform sampling of 8 frames over the whole video.** For a per-frame model this is fine, but paper b shows that uniform sampling over the whole video makes the time between frames depend on duration (1.94 s vs 0.37 s). That matters only for the Phase 2 temporal module (TBD); it argues for keeping `frame_timestamps` and `duration_sec` and not feeding raw index spacing to a temporal head.
3. **Training data is DF40, GenVidBench and CoCoVideo only.** Paper c's fix needs extra real data; I am not proposing it. But its finding means real-vs-fake quality should be measured in our three datasets before the cross-domain experiments, since a quality difference that varies by domain would be confounded with domain transfer.

# Items I could not determine
- The contents of the DF26 `LICENSE.md` and dataset README (behind the gate), and DF26's frame rate.
- Whether the exact 140K training list of the native-scale paper is public, and the terms of its HF Magic Videos dataset (no license tag, no README).
- UNITE's supplementary results (not read) and whether any UNITE code exists beyond the project website.
