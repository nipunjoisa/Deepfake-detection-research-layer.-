# m44: encoder-build effect on scores, FF++ original (c23) videos present on both machines

Frozen checkpoint `layer1_v1` (SHA-256 `5b561418...d50c8`), fp32, GPU (MPS on the Mac, CUDA on the ASUS), recipe r2 **built fresh from the raw file on each machine** (never the stored masters), pooled threshold logit 1.963. Data: `reports/data/m44_logits_mac.json` (300 videos, ids 000 to 299, all scored), `reports/data/m44_logits_asus.json` (47 videos scored), comparison `reports/data/m44_compare.json`, code `scripts/m44_logits.py`. The two machines share 47 ids; the source SHA-256 matches for all 47 (none excluded).

All FF++ originals are real videos, so "flagged fake" below is a false positive.

## Result (Mac minus ASUS, 47 videos)
| quantity | value |
|---|---|
| videos compared | 47 |
| identical N2 re-encode file (SHA-256) | **0 / 47** |
| identical 8x224x224x3 pixel array | **0 / 47** |
| identical frame indices | 47 / 47 |
| logit difference, mean (std) | -0.389 (0.525) |
| 5th / 50th / 95th percentile | -1.440 / -0.344 / +0.348 |
| max abs difference | 1.750 (video 210: Mac -0.778, ASUS 0.971) |
| mean abs difference | 0.504 |
| Mac logit lower than ASUS | 36 / 47 (two-sided sign test p = 3.5e-04) |
| decisions flipping at 1.963 | **4** (Mac flags 0 of 47 reals as fake, ASUS 4) |
| Spearman correlation of the two logit sets | 0.952 (Pearson 0.953) |

Flipping videos (all real; Mac below the threshold, ASUS above):

| id | Mac logit | ASUS logit | Mac − ASUS |
|---|---|---|---|
| 175 | 1.7278 | 2.3902 | -0.6624 |
| 200 | 1.4649 | 2.8365 | -1.3716 |
| 221 | 1.7801 | 2.1219 | -0.3419 |
| 288 | 0.9948 | 2.5165 | -1.5216 |

## Versions
| | Mac | ASUS |
|---|---|---|
| ffmpeg | ffmpeg version 9.0.2 | ffmpeg version 7.1.1-essentials_build-www.gyan.dev |
| libavcodec | 63.  1.102 | 61. 19.101 |
| libx264 | core 165 r3222 b35605a | core 164 r3204 373697b |
| PyAV | 18.1.0 | 18.1.0 |
| torch | 2.14.1 (MPS) | 2.6.0+cu124 (CUDA 12.4) |
| open_clip | 3.3.0 | 3.3.0 |

## Reading
- The two machines produce **different N2 re-encodes for every one of the 47 videos** from byte-identical sources, hence different pixel arrays, and the logits differ by 0.5 on average (up to 1.75). m42 and m43 already show that, on a single machine, the same build is deterministic (fresh = stored master bitwise; MPS vs CPU 1e-5; CPU vs CUDA 1e-6 on the ASUS), so the difference located here is in the encode (ffmpeg 7.1.1 / libx264 core 164 against 9.0.2 / core 165), not in the model arithmetic. This test does not separate the ffmpeg version from the libx264 version, the scaler, or the decoder, because all of them differ.
- Ranking is largely preserved (Spearman 0.95) but the score scale is not: the difference is mostly an offset of about 0.39 logit with a spread of 0.52. The 95%-real-TPR operating point is therefore build-dependent: on these 47 real videos, the ASUS build flags 4 (8.5%) where the Mac build flags 0. With 47 videos, one source (FF++ originals, all real) and 4 flips, the false-positive rates have wide uncertainty; the direction (Mac lower on 36 of 47) is the firmer finding.
- This is far above the project's cross-build acceptance gate (logit shift <= 0.05; the earlier measurement quoted in the model card, <= 0.027, was made on other videos). The stored masters and all training and evaluation numbers of this project come from the Mac build; scores computed through the ASUS build should not be compared against the Mac-calibrated threshold without recalibration on that build.
- Not tested: which of the differing components causes the shift; a Mac encode with the ASUS ffmpeg (or the reverse) would separate them.
