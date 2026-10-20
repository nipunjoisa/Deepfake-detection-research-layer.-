# M9: how much of the metadata shortcut survives into pixels, and what normalisation does (PRELIMINARY)

Date: 2026-10-20. Machine: MacBook (Apple M5, MPS, fp32), on AC power, every heavy step through `scripts/heavy_guard.sh` with at most 6 workers. Data: dev slice S1 (2,800 GenVidBench videos; reports/m6-slice-s1.md). **Frozen CLIP ViT-B/16 + linear probes on 2,800 videos; no PEFT training. All numbers are PRELIMINARY.** Code: `scripts/embed_pixels.py`, `scripts/probe_s1.py`, `scripts/build_variant.py`, `src/dfd/data/sampler.py` (`pre_short_side` option, variants only). Outputs (not in git): `$DFD_DATA_ROOT/embeddings/s1_{N0,N1,N2}.npy`, `manifests/m9_{N0,N1,N2}.json`, `manifests/s1_{N1,N2}.parquet`, `pixels/GenVidBench/{N1,N2}/`.

Note on R-1: Prompt 13 says not to ratify recipe note R-1, but Prompt 15 (given later, run first) ratified it as recipe r1 = baseline N0. N0 below is the r1 pixel master either way (decision D11).

## 1. Variants and exact settings
| variant | what changes before sampling / resizing | frames, timestamps |
|---|---|---|
| **N0** | recipe r1: decoded frame -> PIL bicubic stretch to 224x224 | floor-linspace over decoded frames; pts - stream start |
| **N1** | every frame scaled so its short side is 256 (`cv2.INTER_AREA`, aspect kept), then the r1 stretch | same rule; **2,800/2,800 identical indices and timestamps to N0** |
| **N2** | whole video re-encoded first: `ffmpeg -i in -map 0:v:0 -an -c:v libx264 -preset medium -crf 23 -pix_fmt yuv420p -fps_mode passthrough` (ffmpeg 9.0.2, `-threads 2` per job), then N1 | same rule; **2,800/2,800 identical indices and timestamps to N0** |

N2 ran on all 2,800 videos (no subset): a 60-video trial extrapolated to about 24 min of wall time (decision D12); the actual run took 41 min, because the single 26.6-min 1080p clip dominated the end.

## 2. Step A: frozen embeddings
`dfd.models.build_backbone()` (contiguous attention, OpenAI weights `ViT-B-16-quickgelu`), fp32, MPS, forward only, `no_grad`, eval. Input: stored uint8 224x224 RGB / 255, CLIP mean/std. 8 videos (64 frames) per forward. Per-frame embeddings (2,800 x 8 x 512, float32, all finite); video embedding = mean over the 8 frames.
| variant | wall s | ms per video | of which PNG load | forward |
|---|---|---|---|---|
| N0 | 283.1 | 101.1 | 5.3 s | 277.8 s |
| N1 | 283.4 | 101.2 | 5.2 s | 278.2 s |
| N2 | 283.0 | 101.1 | 5.0 s | 278.0 s |

## 3. Probe definitions (Steps B-D)
- **Embedding probe:** standardise, then `LogisticRegression(max_iter=3000)`; C chosen per training split by inner 3-fold stratified CV (seed 0) on ROC AUC from {0.001, 0.01, 0.1, 1}. Chosen C is reported per split.
- **Metadata-only probe** (the m8 reference, recomputed on the same splits): [width, height, aspect, fps, duration, bitrate, one-hot codec] of the original video, log1p, standardise, logistic regression. Metadata is the same for every variant (it describes the source file).
- **Embedding + metadata:** the 512-d embedding concatenated with the standardised log1p metadata, same CV-tuned logistic regression.
- **Splits** (target fake = 1, metric ROC AUC):
  - (i) leave one fake generator out within its pair. Train on 75% of that pair's reals + the pair's other 3 generators; test on the held-out 25% of the pair's reals (fixed per pair, seed 0) + all of the held-out generator. 8 splits.
  - (ii) hold out a whole pair: train Pair1, test Pair2, and the reverse.
  - (iii) random stratified 5-fold (seed 0).
- **Step C targets** (from the original video's metadata): height bucket (<=256, 257-480, 481-720, >720); aspect class (<1.1, 1.1-1.5, 1.5-1.7, 1.7-1.85, >=1.85); source-bitrate tertile (S1 edges 1,024,506 and 2,039,475 b/s); fps bucket (<=8, 9-15, 16-24, >24); duration bucket (<=2 s, 2-5, 5-15, >15). Classifier: standardised logistic regression, C = 0.1. Evaluated on the 8 leave-one-generator-out folds of split (i) (strict: the held-out generator's class may never occur in training) and on random stratified 5-fold. Reported: mean accuracy and balanced accuracy over folds, and the majority-class baseline of the training fold applied to the test fold.
- **Step D bins:** height bucket x aspect class x fps bucket x duration bucket; keep bins that contain both labels; within each kept bin draw equal numbers of real and fake (seed 0).
- **Supplementary D'** (decision D13, not asked for): the same procedure with height bucket x aspect class only, the two fields a per-frame model can see. fps and duration cannot be seen in a single frame.

## 4. Step B: real-vs-fake probes (ROC AUC)
Means over the splits of each scheme (metadata-only is identical across variants):
| scheme | metadata only | N0 emb | N1 emb | N2 emb | N0 emb+meta | N1 emb+meta | N2 emb+meta |
|---|---|---|---|---|---|---|---|
| (i) leave-one-generator-out, mean of 8 | 0.999 | **0.801** | **0.786** | **0.792** | 0.990 | 0.987 | 0.981 |
| (ii) hold out a pair, mean of 2 | 1.000 | **0.822** | **0.818** | **0.810** | 0.984 | 0.982 | 0.983 |
| (iii) random 5-fold | 1.000 | **0.927** | **0.919** | **0.898** | 1.000 | 1.000 | 1.000 |

Per split (embedding AUC N0 / N1 / N2; metadata; chosen C N0 / N1 / N2):
| held out | N0 | N1 | N2 | metadata | emb+meta N0 / N1 / N2 | C |
|---|---|---|---|---|---|---|
| Pair1 ModelScope | 0.985 | 0.988 | 0.977 | 1.000 | 1.000 / 1.000 / 1.000 | 0.1 / 1 / 0.1 |
| Pair1 Pika | 0.954 | 0.944 | 0.875 | 0.995 | 0.993 / 0.990 / 0.963 | 1 / 1 / 0.1 |
| Pair1 Text2Video-Zero | 0.987 | 0.987 | 0.988 | 1.000 | 1.000 / 1.000 / 1.000 | 0.01 / 0.01 / 0.1 |
| Pair1 VideoCrafter2 | 0.995 | 0.996 | 0.994 | 1.000 | 1.000 / 1.000 / 1.000 | 1 / 0.1 / 0.1 |
| Pair2 CogVideo | 0.595 | 0.540 | 0.732 | 1.000 | 0.931 / 0.904 / 0.881 | 0.01 (all) |
| Pair2 Mora | 0.796 | 0.790 | 0.745 | 1.000 | 1.000 / 1.000 / 1.000 | 0.01 (all) |
| Pair2 MuseV | 0.574 | 0.517 | 0.514 | 1.000 | 1.000 / 1.000 / 1.000 | 0.01 (all) |
| Pair2 SVD | 0.522 | 0.522 | 0.508 | 1.000 | 0.999 / 1.000 / 1.000 | 0.01 (all) |
| train Pair1 -> test Pair2 | 0.751 | 0.745 | 0.733 | 1.000 | 0.969 / 0.964 / 0.967 | 0.1 / 1 / 0.1 |
| train Pair2 -> test Pair1 | 0.893 | 0.891 | 0.886 | 0.999 | 1.000 / 1.000 / 0.999 | 0.01 (all) |
Random 5-fold: C = 0.01 in all 15 folds.

**ModelScope vs the others** (asked because ModelScope carries a "shutterstock" watermark): held-out ModelScope scores 0.985 / 0.988 / 0.977, which is no higher than the other Pair1 generators (Pika 0.954, Text2Video-Zero 0.987, VideoCrafter2 0.995 under N0). The others' mean is 0.773 (N0), but that is pulled down by the Pair2 generators. **The split is by pair, not by watermark:** every Pair1 generator is about 0.95 to 0.99 against Vript, while every Pair2 generator is 0.51 to 0.80 against HD-VG. A watermark-specific effect cannot be separated with these probes.

## 5. Step C: metadata recoverability from frames
Accuracy / balanced accuracy (N0 / N1 / N2); majority-class baseline accuracy / balanced accuracy:
| field (S1 class counts) | leave-one-generator-out: acc | bal. acc | baseline acc / bal | random 5-fold: acc | bal. acc | baseline acc / bal |
|---|---|---|---|---|---|---|
| height bucket (481-720: 2,114; 257-480: 350; <=256: 175; >720: 161) | 0.626 / 0.619 / 0.646 | 0.498 / 0.492 / 0.507 | 0.751 / 0.542 | 0.849 / 0.851 / 0.866 | 0.675 / 0.682 / 0.684 | 0.755 / 0.250 |
| aspect class (1.7-1.85: 1,867; <1.1: 538; >=1.85: 193; 1.5-1.7: 177; 1.1-1.5: 25) | 0.655 / 0.666 / 0.668 | 0.323 / 0.328 / 0.327 | 0.661 / 0.271 | 0.868 / 0.866 / 0.857 | 0.611 / 0.605 / 0.585 | 0.667 / 0.200 |
| source-bitrate tertile (933-934 each) | 0.441 / 0.435 / 0.420 | 0.458 / 0.456 / 0.442 | 0.230 / 0.333 | 0.536 / 0.530 / 0.526 | 0.536 / 0.530 / 0.526 | 0.332 / 0.333 |
| fps bucket (>24: 1,285; 9-15: 700; <=8: 568; 16-24: 247) | 0.515 / 0.516 / 0.510 | 0.417 / 0.417 / 0.414 | 0.398 / 0.292 | 0.752 / 0.747 / 0.715 | 0.684 / 0.684 / 0.655 | 0.459 / 0.250 |
| duration bucket (<=2 s: 894; 5-15: 885; 2-5: 681; >15: 340) | 0.379 / 0.383 / 0.366 | 0.381 / 0.386 / 0.373 | 0.357 / 0.271 | 0.552 / 0.551 / 0.547 | 0.502 / 0.501 / 0.501 | 0.319 / 0.250 |

Reading: with random folds every field is read well above baseline (balanced accuracy 0.50 to 0.68 against 0.20 to 0.33). Under leave-one-generator-out, height and aspect fall to or below their baselines, so what the frozen embedding "knows" about resolution and aspect is mostly which generator or real source a clip comes from, not a general reading of resolution. Source bitrate (0.44 to 0.46 vs 0.33) and fps bucket (0.41 to 0.42 vs 0.29) stay above baseline even for an unseen generator: compression level and frame rate leave a trace that transfers, either through the pixels or because they correlate with content style (INFERRED). Duration is barely readable (0.37 to 0.39 vs 0.27 under leave-generator). Normalisation changes none of this by more than 0.03.

## 6. Step D: metadata-matched subset
**As specified (height x aspect x fps x duration): only 20 videos survive** (10 Pika, 10 Vript, in bin `481-720 | 1.7-1.85 | 16-24 fps | 2-5 s`). **7 of 8 generators have no real overlap and are unmatchable on these four coarse fields:** ModelScope, Text2Video-Zero, VideoCrafter2, CogVideo, Mora, MuseV, SVD. That is the main Step D finding: in S1 no fake from those seven generators shares even coarse fps and duration bins with any real clip. Fewer than 100 videos per generator survive for every generator, so no probe was run on this subset (it would be meaningless).

**Supplementary D' (height x aspect only): 1,080 videos** (540 real: Vript 304, HD-VG 236; 540 fake: Mora 175, SVD 175, Pika 167, MuseV 18, Text2Video-Zero 5). CogVideo, ModelScope and VideoCrafter2 have no visible-geometry overlap with any real clip (all their sizes are square or 512x320). Bins (real / fake, N0): 481-720 & 1.7-1.85: 1,200 / 515; 481-720 & >=1.85: 18 / 175; 481-720 & 1.1-1.5: 22 / 2; 481-720 & <1.1: 5 / 175; the rest one-sided. Only Pika, Mora and SVD reach 100 or more matched fakes; MuseV (18) and Text2Video-Zero (5) do not, so their per-split numbers below are not reliable.
| D' scheme | metadata only | N0 emb | N1 emb | N2 emb |
|---|---|---|---|---|
| (i) leave-generator-out, mean of 5 | 0.998 | 0.747 | 0.735 | 0.700 |
| Pika / Text2Video-Zero(5) / Mora / MuseV(18) / SVD | | 0.953 / 0.963 / 0.705 / 0.502 / 0.615 | 0.934 / 0.958 / 0.697 / 0.476 / 0.611 | 0.899 / 0.955 / 0.671 / 0.373 / 0.601 |
| (ii) Pair1 -> Pair2 / Pair2 -> Pair1 | 1.000 / 0.991 | 0.731 / 0.939 | 0.720 / 0.916 | 0.703 / 0.869 |
| (iii) random 5-fold | 0.998 | **0.923** | **0.914** | **0.899** |

## 7. Variant table
| | N0 (r1) | N1 | N2 |
|---|---|---|---|
| metadata-only AUC (i / ii / iii), reference | 0.999 / 1.000 / 1.000 | same | same |
| embedding AUC (i / ii / iii) | 0.801 / 0.822 / 0.927 | 0.786 / 0.818 / 0.919 | 0.792 / 0.810 / 0.898 |
| balanced subset AUC, as specified (Step D) | not computable (20 videos) | same | same |
| D' visible-matched AUC (i / ii / iii) | 0.747 / 0.835 / 0.923 | 0.735 / 0.818 / 0.914 | 0.700 / 0.786 / 0.899 |
| gap all-data vs D' (iii) | 0.004 | 0.005 | -0.001 |
| fields readable from frames above baseline, leave-generator-out (balanced acc.) | bitrate, fps (duration marginal) | same | same |
| pixel-master time per video (S1, 6 workers) | median 187 ms; 177 s wall | median 201 ms; 178 s wall | median 1,211 ms (re-encode median 995 ms); 2,450 s wall; 13,229 re-encode worker-s |
| storage per video (PNG) | 563,632 B | 559,626 B | 554,221 B (+5.19 GB temporary re-encodes for S1, deleted) |
| embedding time per video | 101.1 ms | 101.2 ms | 101.1 ms |

Projection (INFERRED, scaling S1 by stratum weight; reals carry 98% of S1's pixel-frames): N2's re-encode for all 141,995 GenVidBench videos would take about 13,229 x 25 ≈ 330,000 worker-seconds, about 15 h of wall time with 6 workers, against about 1.5 h for N0 or N1 (m7).

## 8. Reading (what the numbers support, and what they do not)
1. **Does the gap between all-data and balanced AUC shrink?** The as-specified balanced subset cannot be formed (20 videos), so that gap is unmeasurable on S1: fps and duration separate 7 of 8 generators from all reals completely. On the visible-only match (D'), the random-split AUC is essentially unchanged from all data in every variant (0.927 -> 0.923, 0.919 -> 0.914, 0.898 -> 0.899). **The frozen-CLIP signal is not explained by frame size or aspect ratio**, and N1/N2 do not change that.
2. **Is the signal still well above 0.5?** Yes on random splits (0.90 to 0.93 in every variant, both subsets). For unseen generators it is pair-dependent: Pair1 generators against Vript stay at 0.88 to 0.99 in all variants; Pair2 generators against HD-VG are near chance for SVD (0.51 to 0.62) and MuseV (0.37 to 0.57) and moderate for Mora (0.67 to 0.80) and CogVideo (0.54 to 0.73). A generator hold-out is also a real-source hold-out (m4), so "Pair1 easy, Pair2 hard" may be a Vript-vs-HD-VG content difference as much as a generator artefact (not separable here).
3. **Normalisation effect:** N1 changes AUCs by at most 0.015 on the means (largest single change: CogVideo -0.055). N2 lowers the random-split AUC by 0.029 and the D' leave-generator mean by 0.047, so a common compression history removes a little of the pixel signal. It raises CogVideo (0.595 -> 0.732) and lowers Pika (0.954 -> 0.875) and MuseV on D'. Metadata readability (Step C) is unchanged by either variant.
4. **Cost:** N1 is free in time (+7%) and storage (-1%). N2 costs about 6.5x the N0 pixel-master time on S1 (41 min vs 3 min wall; about 15 h projected for full GenVidBench) and needs temporary disk for re-encodes.

Not supported by these numbers: anything about a trained (PEFT) model, which can learn other cues; anything beyond GenVidBench S1 (2,800 videos, one seed, no confidence intervals); and whether the metadata shortcut transfers to pixels in training. fps and duration are invisible per frame but change frame spacing and motion between the 8 samples, which only a temporal or trained model could exploit.

Options, with their numbers (none recommended as final):
- **N0 (r1, ratified):** embedding AUC 0.801 / 0.822 / 0.927; cheapest.
- **N1:** about -0.01 on every scheme; same cost; removes the dependence on source resolution before the stretch.
- **N2:** -0.01 to -0.05; about 6.5x pixel-master time; one shared compression history.
- **Neither variant addresses the dominant shortcut, which is metadata (fps, duration) that a per-frame model cannot see but a dataset-level split can.** It must be handled by data selection (matched subsets, which S1 shows do not exist for 7 of 8 generators) or by the P-3 audit controls, not by pixel normalisation.
