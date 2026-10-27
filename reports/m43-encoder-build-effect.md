# m43: same-machine fresh r2 build vs stored r2 masters (CoCoVideo, 400 test videos)

Code `scripts/m43_build_effect.py`; raw `reports/data/m43_ids.json` (ids, seed 0), `m43_scores.csv` (ids and logits only), `m43_results.json`. Frozen checkpoint `layer1_v1` (SHA-256 `5b561418...d50c8`), fp32 on MPS, pooled threshold logit 1.963.

**This test measures reproducibility of the r2 build on one machine, not an encoder-build effect.** Both versions were built on this Mac with the same ffmpeg; the answer to "how much does a different ffmpeg/libx264 build change scores" needs a second build (the ASUS one, ffmpeg 7.1.1 / libx264 core 164) and is not answered here.

## Sample
400 videos of the CoCoVideo test split with raw files present: 200 real, 200 fake, spread round-robin over the 13 generators (a real takes the generator of its folder), seed 0. Per generator, real: {'hailuo': 16, 'jimeng': 16, 'kling': 16, 'luma': 16, 'midjourney': 16, 'pika': 15, 'pixverse': 15, 'runway': 15, 'seedance': 15, 'sora': 15, 'veo': 15, 'vidu': 15, 'vivago': 15}; fake: {'hailuo': 16, 'jimeng': 16, 'kling': 16, 'luma': 16, 'midjourney': 16, 'pika': 15, 'pixverse': 15, 'runway': 15, 'seedance': 15, 'sora': 15, 'veo': 15, 'vidu': 15, 'vivago': 15}.

## Provenance of the stored masters
**Not recorded.** The manifest (`manifests/cocovideo_r2.parquet`) has no field for the machine or the ffmpeg/libx264 build, and the build logs hold no ffmpeg version line. Circumstantial only: the masters were written by `scripts/cocovideo.py` (N2 recipe) on this Mac on 24 Oct 2026 (file times 18:43 to 18:49 IST, manifest 20:00), and the only ffmpeg installed here is Homebrew `ffmpeg 9.0.2_1` (installed 16 Oct 2026; libx264 core 165 r3222). So they were most likely built by the same build as the fresh encode, which I cannot prove from the data root. The fresh build used `dfd.infer.video.load_pixels(recipe="r2")` (ffmpeg 9.0.2, libx264 core 165 r3222, PyAV 18.1.0, torch 2.14.1).

## Result
| | all (400) | real (200) | fake (200) |
|---|---|---|---|
| mean of (fresh − master) logit | 0.0 | 0.0 | 0.0 |
| std | 0.0 | 0.0 | 0.0 |
| 5th / 50th / 95th percentile | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| max abs difference | 0.0 | 0.0 | 0.0 |
| decisions flipping at 1.963 | 0 | 0 | 0 |
| flagged fake, fresh / master | 29.8% / 29.8% | 5.0% / 5.0% | 54.5% / 54.5% |

- Pixels: **400/400** fresh 8x224x224x3 arrays are bit-identical to the stored masters (max pixel difference 0), so identical logits are expected.
- AUC (all 400): fresh **0.8877**, master **0.8877**, difference 0.0000, paired cluster bootstrap 95% CI [0.0000, 0.0000] (1,000 resamples, clusters = source clip, 379 clusters).
- AUC split by real and fake is not defined (AUC needs both classes); the per-class view is the rows above.

## What it does and does not show
The N2 build is deterministic on this machine and the frozen model reproduces its stored-master scores exactly, so none of the stored-master results in m28 to m40 depends on re-encoding noise within the Mac. The cross-machine gap seen on FF++ 008.mp4 (m40 section, m42) is not reproduced inside the Mac and therefore must come from a different build or arithmetic on the other machine; this test cannot say which.
