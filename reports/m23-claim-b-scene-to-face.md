# M23: Claim B, direction 1 (scene -> face), zero-shot. PRELIMINARY (single seed, one run)

Model: **Run C** (`p24_C_r2_mora`, LayerNorm-only PEFT, trained on S-N2 GenVidBench train role without Mora, r2 pixels, best step 2000).
Baseline: **frozen-CLIP probe trained on the same scene pool** (36,145 videos, r2 embeddings). Neither model has seen a face clip.
Face sets as pre-registered in `22b1602` (reports/m22-face-floor.md). CIs: cluster bootstrap by FF++ original id, 1,000 resamples, seed 0.
Sources: `$DFD_DATA_ROOT/runs/p24_C_r2_mora/eval_face.json`, `reports/data/eval_face_probe_scene.json`, `reports/data/eval_face_probe_face.json`.
Scripts: `scripts/eval_face.py --run p24_C_r2_mora`, `scripts/eval_face.py --probe scene|face`.

## Pre-registered sets (AUC [95% CI])
| set | n | Run C r2 | scene probe r2 | Run C r1 | scene probe r1 | face-trained probe r2 (reference) | metadata r2 / r1 |
|---|---:|---|---|---|---|---|---|
| (a) face test_seen | 258 | 0.514 [0.489, 0.543] | 0.557 [0.531, 0.590] | 0.527 | 0.577 | 0.617 [0.581, 0.655] | 0.233 / 0.796 |
| (b) face hold-out (simswap) | 555 | 0.481 [0.469, 0.492] | 0.436 [0.418, 0.452] | 0.483 | 0.483 | 0.774 [0.752, 0.798] | 0.380 / 1.000 |
| (c) all-data secondary | 774 | 0.501 [0.488, 0.513] | 0.492 [0.478, 0.505] | 0.506 | 0.525 | 0.697 [0.678, 0.720] | 0.240 / 0.909 |
| overall (all 8,537) | 8,537 | 0.502 [0.493, 0.513] | 0.530 [0.521, 0.540] | 0.495 | 0.572 | 0.819 (in-pool, not held out) | 0.459 / 0.803 |

Balanced accuracy of Run C at its own threshold (logit 0): 0.49-0.51 on every set.

## Per method (each method's fakes, all roles, vs the 280 val+test originals; r2)
| method | n | Run C | scene probe | metadata |
|---|---:|---:|---:|---:|
| blendface | 992 | 0.405 | 0.417 | 0.524 |
| e4s | 970 | 0.566 | 0.603 | 0.622 |
| facedancer | 994 | 0.425 | 0.437 | 0.496 |
| faceswap | 1,000 | 0.480 | 0.542 | 0.595 |
| fsgan | 966 | 0.496 | 0.608 | 0.481 |
| inswap | 1,163 | 0.480 | 0.542 | 0.376 |
| mobileswap | 999 | 0.455 | 0.562 | 0.482 |
| simswap | 1,269 | 0.443 | 0.427 | 0.452 |
| sadtalker | 988 | 0.518 | 0.661 | 1.000 |
| wav2lip | 996 | 0.421 | 0.410 | 0.995 |

r1 per-method values are in the JSON (Run C 0.408-0.581; scene probe 0.449-0.687).

## Reading
1. **No scene -> face transfer for Run C.** All Run C face AUCs are in 0.41-0.57; the overall CI [0.493, 0.513] contains 0.5.
   Run C calls 97.7% of face clips real (r2; 98.2% r1), and its logits for real and fake faces have the same distribution
   (mean -1.15, sd 0.56 vs 0.57). Fine-tuning on scene data gave a "this is not GenVidBench-fake" detector, not a face-forgery detector.
2. The frozen probe trained on the scene pool is also near chance (overall 0.530 r2) and **below** chance on the face hold-out (0.436).
   On 7 of 10 methods the scene probe is above Run C, but the margins are small (<= 0.14) and both are below 0.67.
3. Several AUCs are clearly below 0.5 (blendface, facedancer, wav2lip about 0.41 for both models): the scene "fake" direction points
   slightly toward FF++ originals on these. This is a systematic sign flip, not a usable signal.
4. Duration-stratified AUC is not computable on the face sets (no 2 s bin with >= 200 of each class, except overall: 0.503, 2 bins).
5. Metadata: under r2 the face-side metadata-only AUC is at or below 0.5 on sets (a)-(c), so N2 removed the file-level
   shortcut on the face side. The values well below 0.5 (0.23-0.38) come from 5-fold CV on small sets with no
   signal; they are not read as anti-signal. sadtalker and wav2lip keep a metadata shortcut (0.995-1.000), so their per-method rows are
   not interpretable as content detection. Under r1, metadata reaches 1.000 on the hold-out, as expected.

**Claim B direction 1 baseline: not supported at this stage** (scene-only PEFT and scene-only frozen probe are both at or
below chance on faces). Direction 2 (face -> scene) and the joint run are in m24.
