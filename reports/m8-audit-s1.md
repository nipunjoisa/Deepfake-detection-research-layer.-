# M8: early shortcut-audit numbers on S1 (PRELIMINARY; 2,800 videos)

Date: 2026-10-18. Machine: MacBook. Code: `scripts/audit_s1.py` (motion, report). Inputs: `$DFD_DATA_ROOT/manifests/s1.parquet` (ffprobe metadata from Step 4) and the extracted raw S1 videos. Output: `$DFD_DATA_ROOT/manifests/s1_motion.parquet`, `s1_audit.json` (not in git). **First signal only; 2,800 videos, one slice, no confidence intervals.** Nothing here changes a LOCKED decision.

## Exact definitions
- **Metadata** (ffprobe, first video stream): width, height; aspect = width / height; fps = `avg_frame_rate`; duration = stream duration (else container); bitrate = stream `bit_rate` (else container); codec = `codec_name`.
- **Motion proxy:** decode the video from its start with PyAV and keep every frame with timestamp (pts - stream start) < 2.0 s, at native fps. Convert each kept frame to 112x112 grayscale with libswscale (`reformat(width=112, height=112, format="gray")`, a stretch, no crop). For each pair of consecutive kept frames, take the mean absolute pixel difference (0-255 scale). `motion_mean` = mean of those differences over the window; `motion_std` = their standard deviation. Clips shorter than 2 s use all their frames (MuseV 1.08 s, SVD 1.4 s, VideoCrafter2 1.6 s).
- **Motion comparison:** ROC AUC of `motion_mean` as a score for "fake" (AUC > 0.5 means fakes move more), per pair, per generator against its pair's reals, and pooled.
- **Metadata-only probe:** features [width, height, aspect, fps, duration, bitrate, one-hot codec]. Models: `HistGradientBoostingClassifier(max_iter=200)` ("gbt") and logistic regression on log1p-transformed, standardised features ("logreg"). Target: fake = 1. Metric: ROC AUC on the test part.
  - (i) **Hold out one fake generator within its pair:** train on 75% of that pair's reals plus the pair's other three generators; test on the remaining 25% of the pair's reals (fixed per pair, seed 0) plus all clips of the held-out generator. The real source is shared between train and test.
  - (ii) **Hold out a whole pair:** train on all of Pair1, test on all of Pair2, and the reverse. Generators and real source both change.
  - (iii) **Random:** stratified 5-fold CV over all 2,800 (seed 0), mean AUC.

## (a) Metadata distributions per stratum (MEASURED)
| pair / stratum | label | resolution (top) | aspect | fps (median) | duration s (median) | bitrate kb/s p25 / p50 / p75 | codec |
|---|---|---|---|---|---|---|---|
| Pair1 Vript | real | 1280x720 (653), 960x720 (13), 1280x640 (8) | 1.778 | 29.97 | 6.77 (1.67-169.9) | 792 / 1,368 / 2,154 | h264 |
| Pair1 ModelScope | fake | 256x256 | 1.0 | 8 | 2.0 | 593 / 799 / 971 | mpeg4 |
| Pair1 Pika | fake | 1088x640 (155), 1024x576 (12), 576x1024 (4) | 1.7 | 24 (131), 8 (43) | 3.0 | 1,134 / 1,640 / 2,132 | h264 |
| Pair1 Text2Video-Zero | fake | 512x512 | 1.0 | 4 | 2.0 | 1,069 / 1,519 / 2,027 | h264 |
| Pair1 VideoCrafter2 | fake | 512x320 | 1.6 | 10 | 1.6 | 2,327 / 2,850 / 3,660 | h264 |
| Pair2 HD-VG-130M | real | 1280x720 (534), 1920x1080 (152), 960x720 (6) | 1.778 | 30 | 10.86 (0.97-1,595.5) | 914 / 1,462 / 2,354 | h264 |
| Pair2 CogVideo | fake | 480x480 | 1.0 | 8 | 4.125 | 394 / 491 / 607 | h264 |
| Pair2 Mora | fake | 1024x576 | 1.778 | 10 | 2.4 | 810 / 1,159 / 1,636 | h264 |
| Pair2 MuseV | fake | 1216x640 | 1.9 | 12 | 1.083 | 10,970 / 14,475 / 17,248 | h264 |
| Pair2 SVD | fake | 1280x704 (173), 960x704 (2) | 1.818 | 10 | 1.4 | 1,303 / 1,640 / 2,145 | h264 |
Each fake generator has one fixed duration and (almost) one resolution and fps. Both real sources are 24-30 fps, mostly 1280x720 or 1920x1080, with variable, longer durations. Full quantiles are in `s1_audit.json`.

## (b) Motion proxy (MEASURED; 2,800 of 2,800 computed, 0 errors)
| stratum | frames in window (median) | motion_mean p25 / p50 / p75 | AUC vs its pair's reals (fake higher) |
|---|---|---|---|
| Vript (real) | 60 | 1.20 / 3.16 / 6.35 | |
| ModelScope | 16 | 4.80 / 9.90 / 16.94 | 0.795 |
| Pika | 48 | 0.43 / 0.80 / 1.79 | 0.240 |
| Text2Video-Zero | 8 | 26.72 / 33.24 / 40.58 | 0.996 |
| VideoCrafter2 | 16 | 2.42 / 4.22 / 8.74 | 0.620 |
| HD-VG-130M (real) | 60 | 0.75 / 2.06 / 4.55 | |
| CogVideo | 16 | 4.21 / 5.31 / 7.63 | 0.802 |
| Mora | 20 | 3.02 / 5.91 / 10.34 | 0.749 |
| MuseV | 13 | 0.44 / 0.83 / 1.72 | 0.336 |
| SVD | 14 | 3.16 / 5.52 / 7.53 | 0.735 |
Pair-level AUC (fake higher): Pair1 0.662, Pair2 0.656, pooled 0.653.

Reading (not over-interpreted): at native fps the proxy is **confounded with frame rate**. Consecutive frames of a 4 to 12 fps fake are 83 to 250 ms apart, against 33 ms in the 30 fps reals, so low-fps generators get larger differences (Text2Video-Zero, 4 fps, AUC 0.996). The two generators whose consecutive frames are close in time or nearly static (Pika at 24 fps; MuseV) move less than the reals (AUC 0.24 and 0.34). This matches the motion-bias audit's direction (AI video moves less) only where fps is comparable. The P-2 proposal in corrections.md (resample to 8 fps over 2 s before differencing) is the right definition for the real audit. It was not implemented here because the step asked for native fps.

## (c) Metadata-only probe (MEASURED, ROC AUC)
| split | gbt | logreg |
|---|---|---|
| (i) hold out ModelScope (Pair1) | 1.000 | 1.000 |
| (i) hold out Pika (Pair1) | **0.492** | 0.992 |
| (i) hold out Text2Video-Zero (Pair1) | 1.000 | 1.000 |
| (i) hold out VideoCrafter2 (Pair1) | 1.000 | 1.000 |
| (i) hold out CogVideo (Pair2) | 1.000 | 1.000 |
| (i) hold out Mora (Pair2) | 1.000 | 1.000 |
| (i) hold out MuseV (Pair2) | 1.000 | 1.000 |
| (i) hold out SVD (Pair2) | 0.954 | 1.000 |
| (i) mean of 8 | 0.931 | 0.999 |
| (ii) train Pair1 -> test Pair2 | 1.000 | 1.000 |
| (ii) train Pair2 -> test Pair1 | 0.981 | 0.999 |
| (iii) random 5-fold, mean | 1.000 | 1.000 (0.99989) |

Single features, pooled over all 2,800 (AUC, and max(AUC, 1 - AUC)): fps 0.007 (0.993), height 0.010 (0.990), duration 0.018 (0.982), width 0.064 (0.936), aspect 0.318 (0.682), bitrate 0.534 (0.534). Fakes have lower fps, smaller frames and shorter durations.

## Reading
- **On S1, real vs fake is almost perfectly predictable from container metadata alone, and the effect holds up under every split, including an unseen generator and an unseen pair.** fps, frame height or duration alone gives AUC ≥ 0.98. Under the locked recipe (8 uniform frames, 224 stretch) some of this leaks into pixels: frame spacing = duration/7 differs (about 0.15 to 0.6 s in fakes vs about 1 to 1.5 s or more in reals), resizing a 256x256 or 480x480 frame differs from resizing a 1280x720 one, and aspect distortion differs (square fakes are not distorted, 16:9 reals are). Those are hypotheses (INFERRED) for the Controls 1-2 audit, not measurements.
- The single failure (gbt on held-out Pika, 0.49) is a tree extrapolation artefact: Pika's 24 fps and 1088x640 lie outside the training fakes' range, and a linear model on the same features still gets 0.99.
- Implication for training (a ruling for you, nothing changed): GenVidBench alone cannot show that a detector learned anything beyond format. Duration, fps and resolution normalisation (listed as TBD in the project rules file) and the P-3 metadata control are needed before any GenVidBench result is read as content detection.
