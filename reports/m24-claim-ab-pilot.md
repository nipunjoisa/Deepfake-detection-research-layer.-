# M24: Claim A / Claim B pilot, scene-only vs face-only vs joint. PRELIMINARY

**All numbers PRELIMINARY: single seed (0), one run per cell, only 720 face training originals (7,049 face training clips), face validation only 241 clips.** Date 2026-10-24.

## Setup
- Backbone CLIP ViT-B/16, LayerNorm-only PEFT, recipe r2 training, 8 clips per step. LayerNorm lr 1e-3, head lr 1e-3 for D, E, C2 (chosen mechanically in `reports/data/p26_lr_choice.json`: step-500 seen-val AUC 1e-4 0.856, 3e-4 0.869, 1e-3 0.876). Run C (lr 1e-4, m19) is kept as the earlier comparator.
- **Scene-only: Run C2** (`p26_C2_scene_lr1e-3`, 2,000 steps, Mora held out, otherwise identical to Run C) and Run C. **Face-only: Run D** (1,200 steps, face clips only). **Joint: Run E** (3,200 steps, 5 scene + 3 face clips per step). Matched exposure: E sees 16,000 scene clips (= C2) and 9,600 face clips (= D).
- Best checkpoints: D step 1200 (val 0.711), E step 3200 (val 0.793; scene 0.907, face 0.678), C2 step 2000. Evaluated without training.
- Face hold-out: **simswap**, pre-registered in `22b16022c2d150e93d0f16d44d68638aa9a7f3cd` (m22). Scene hold-out: Mora. The unverified DF40 fakes are excluded. Face CIs: cluster bootstrap by original id; scene CIs: bootstrap; 1,000 resamples, seed 0.
- Probe columns: frozen-CLIP + logistic-regression probe trained on the matching pool (scene, face or joint) and scored on the same sets. Raw outputs: `reports/data/eval_{face,p24}_<run>.json`, `reports/data/m24_table.{json,md}`.
- Deviation: the scene sets are those of the existing evaluator (test_seen 6,953, Mora hold-out 5,341, balanced subsample 2,999, as in m19/m21), not the 4,000/4,000/3,000 clip counts quoted in the prompt; the open-world test is as in m19 (Sora, Kling, 2,000 OpenSora; threshold at 95% real TPR on the run's scene validation).

## Table (AUC [95% CI]; model, then its matching-pool probe)
| set | scene-only (Run C) | probe (scene pool) | face-only (Run D) | probe (face pool) | joint (Run E) | probe (joint pool) | scene-only lr1e-3 (Run C2) | probe (scene pool) | metadata-only | dur-strat C / D / E / C2 |
|---|---|---|---|---|---|---|---|---|---|---|
| scene test_seen r2 | 0.887 [0.879, 0.894] | 0.906 [0.899, 0.913] | 0.618 [0.604, 0.631] | 0.577 [0.564, 0.589] | 0.909 [0.901, 0.916] | 0.903 [0.896, 0.910] | 0.917 [0.910, 0.923] | 0.906 [0.899, 0.913] | 1.000 | 0.994 (1) / 0.629 (1) / 0.998 (1) / 0.997 (1) |
| scene hold-out Mora r2 | 0.942 [0.936, 0.948] | 0.898 [0.889, 0.907] | 0.543 [0.528, 0.562] | 0.444 [0.426, 0.462] | 0.944 [0.937, 0.950] | 0.889 [0.879, 0.898] | 0.969 [0.964, 0.973] | 0.898 [0.889, 0.907] | 0.998 | – / – / – / – |
| scene hold-out Mora r1 | 0.934 [0.927, 0.941] | 0.830 [0.818, 0.841] | 0.425 [0.408, 0.442] | 0.430 [0.413, 0.448] | 0.920 [0.912, 0.927] | 0.839 [0.828, 0.851] | 0.932 [0.925, 0.938] | 0.830 [0.818, 0.841] | 1.000 | – / – / – / – |
| scene sub3k r2 | 0.885 [0.873, 0.898] | 0.900 [0.889, 0.911] | 0.592 [0.570, 0.614] | 0.565 [0.545, 0.586] | 0.907 [0.896, 0.918] | 0.896 [0.884, 0.907] | 0.917 [0.907, 0.927] | 0.900 [0.889, 0.911] | 0.999 | – / – / – / – |
| scene sub3k r1 | 0.869 [0.856, 0.883] | 0.841 [0.826, 0.855] | 0.512 [0.492, 0.534] | 0.558 [0.537, 0.579] | 0.872 [0.859, 0.885] | 0.846 [0.833, 0.860] | 0.878 [0.865, 0.890] | 0.841 [0.826, 0.855] | 1.000 | – / – / – / – |
| face test_seen r2 | 0.514 [0.489, 0.543] | 0.557 [0.531, 0.590] | 0.742 [0.700, 0.786] | 0.617 [0.581, 0.655] | 0.715 [0.671, 0.762] | 0.585 [0.551, 0.619] | 0.548 [0.527, 0.574] | 0.557 [0.531, 0.590] | 0.233 | – / – / – / – |
| face hold-out simswap r2 | 0.481 [0.469, 0.492] | 0.436 [0.418, 0.452] | 0.862 [0.841, 0.885] | 0.774 [0.752, 0.798] | 0.793 [0.770, 0.817] | 0.525 [0.509, 0.543] | 0.439 [0.423, 0.453] | 0.436 [0.418, 0.452] | 0.380 | – / – / – / – |
| face hold-out simswap r1 | 0.483 [0.470, 0.494] | 0.483 [0.468, 0.498] | 0.874 [0.854, 0.896] | 0.800 [0.777, 0.827] | 0.813 [0.791, 0.837] | 0.561 [0.547, 0.577] | 0.475 [0.461, 0.486] | 0.483 [0.468, 0.498] | 1.000 | – / – / – / – |
| face all-data secondary r2 | 0.501 [0.488, 0.513] | 0.492 [0.478, 0.505] | 0.801 [0.780, 0.824] | 0.697 [0.678, 0.720] | 0.750 [0.728, 0.774] | 0.550 [0.533, 0.567] | 0.496 [0.484, 0.508] | 0.492 [0.478, 0.505] | 0.240 | – / – / – / – |
| face all-data secondary r1 | 0.506 [0.494, 0.518] | 0.525 [0.512, 0.539] | 0.815 [0.795, 0.837] | 0.726 [0.705, 0.750] | 0.779 [0.757, 0.803] | 0.575 [0.560, 0.591] | 0.522 [0.511, 0.533] | 0.525 [0.512, 0.539] | 0.909 | – / – / – / – |
| face overall r2 | 0.502 [0.493, 0.513] | 0.530 [0.521, 0.540] | 0.878 [0.868, 0.887] | 0.819 [0.806, 0.831] | 0.820 [0.809, 0.831] | 0.607 [0.597, 0.618] | 0.509 [0.500, 0.518] | 0.530 [0.521, 0.540] | 0.459 | 0.503 (2) / 0.893 (2) / 0.834 (2) / 0.510 (2) |

Open world, robustness (fixed degraded copies of one scene set and one face set):


Open world (threshold = 95% real TPR on the run's scene val; detection rate / AUC vs test Vript reals; r2):

| model | Vript FPR | Sora | Kling | OpenSora (2,000) |
|---|---|---|---|---|
| scene-only (Run C) | 0.063 | 0.804 / 0.944 | 0.628 / 0.899 | 0.902 / 0.975 |
| face-only (Run D) | 0.030 | 0.000 / 0.639 | 0.067 / 0.605 | 0.078 / 0.570 |
| joint (Run E) | 0.054 | 0.667 / 0.914 | 0.599 / 0.887 | 0.990 / 0.997 |
| scene-only lr1e-3 (Run C2) | 0.093 | 0.647 / 0.893 | 0.572 / 0.856 | 0.977 / 0.991 |

Robustness (AUC on fixed degraded copies; scene = balanced 500 test_seen r2, face = face hold-out r2):

| model | set | clean | jpeg | blur | noise | resize |
|---|---|---|---|---|---|---|
| scene-only (Run C) | scene | 0.863 | 0.830 | 0.835 | 0.831 | 0.843 |
| scene-only (Run C) | face | 0.481 | – | – | – | – |
| face-only (Run D) | scene | 0.604 | 0.601 | 0.547 | 0.513 | 0.574 |
| face-only (Run D) | face | 0.862 | 0.810 | 0.779 | 0.780 | 0.791 |
| joint (Run E) | scene | 0.896 | 0.856 | 0.850 | 0.854 | 0.876 |
| joint (Run E) | face | 0.793 | 0.761 | 0.709 | 0.738 | 0.749 |
| scene-only lr1e-3 (Run C2) | scene | 0.902 | 0.862 | 0.872 | 0.854 | 0.895 |
| scene-only lr1e-3 (Run C2) | face | 0.439 | 0.523 | 0.517 | 0.536 | 0.489 |

Duration-stratified AUC exists only for scene test_seen (one 3-5 s bin): C 0.994, D 0.629, E 0.998, C2 0.997. On face sets only the pooled "overall" set has 2 usable bins (C 0.503, D 0.893, E 0.834, C2 0.510). Metadata-only AUC: about 1.000 on scene sets (r2: 0.998-1.000, r1 1.000), 0.23-0.46 on face sets r2 (no shortcut) and 0.91-1.000 on face r1. So all scene numbers sit next to a metadata shortcut that the models do not need (inside the 3-5 s bin they still reach 0.997-0.998), but it limits how much a scene AUC says about content.

## Reading
**(i) Claim B, transfer.** Neither direction transfers. Scene to face: Run C 0.481-0.514 and Run C2 0.439-0.548 on the face sets (hold-out simswap r2 0.439 [0.423, 0.453], below chance), same as the scene probe (0.436-0.557). Face to scene: Run D scores 0.618 on scene test_seen, 0.543 on the Mora hold-out r2, 0.425 on r1 (below chance), 0.512-0.592 on the balanced subsample; open world 0.57-0.64 AUC with detection at 95%-real threshold of 0.0-0.08. Specialists detect only their own domain.

**(ii) Claim A, joint vs matched specialist.** Joint training costs something on the harder generalisation sets and little elsewhere.
- Face: E vs D, hold-out simswap r2 0.793 [0.770, 0.817] vs 0.862 [0.841, 0.885] (CIs do not overlap, -0.07); r1 0.813 vs 0.874; overall 0.820 vs 0.878; test_seen 0.715 vs 0.742 (overlapping, 258 clips).
- Scene: E vs C2, test_seen 0.909 vs 0.917 (-0.008, CIs nearly touch), balanced subsample 0.907 vs 0.917 (overlapping), Mora hold-out r2 0.944 vs 0.969 (-0.025, CIs do not overlap), r1 0.920 vs 0.932 (-0.012, barely overlapping). Against the older Run C (lr 1e-4) E is equal or better, so the lr difference is as large as the joint cost.
- Open world: E is better on OpenSora (0.990 detection, AUC 0.997 vs C2 0.977 / 0.991) with a lower Vript FPR (0.054 vs 0.093); similar on Sora and Kling.
- Single seed and a shared-capacity budget: the ordering is consistent across sets but the size of the loss (roughly 0.01-0.07 AUC) is not established.

**(iii) Against the frozen-probe baselines.**
- Face-only D beats the face-pool probe on every face set (hold-out 0.862 vs 0.774, test_seen 0.742 vs 0.617, overall 0.878 vs 0.819). Joint E beats the joint probe by a large margin on face (hold-out 0.793 vs 0.525, overall 0.820 vs 0.607).
- Scene: C2 beats the scene probe on the Mora hold-out (r2 0.969 vs 0.898; r1 0.932 vs 0.830), is about equal on test_seen (0.917 vs 0.906, CIs touch) and the balanced subsample (0.917 vs 0.900). E vs the joint probe: hold-out r2 0.944 vs 0.889, r1 0.920 vs 0.839; test_seen 0.909 vs 0.903 and subsample 0.907 vs 0.896 are within noise. Run C (lr 1e-4) was below its probe on test_seen (0.887 vs 0.906).
- So fine-tuned LayerNorms beat the probe where the data distribution shifts (hold-outs, original files, face), and only match it on the seen scene distribution.

**(iv) Inside the noise.** Scene test_seen and subsample differences between E, C2 and the probes (<= 0.011); E vs D on face test_seen (0.027 with n=258 and 720 identities); all face and D-on-scene values within 0.4-0.6 (chance-level, including the "below chance" ones, which are systematic sign flips rather than signal, as in m23); selection between models using the 241-clip face validation set. The gain of C2 over C on r2 (+0.03) is outside the CIs but it is one seed and does not carry to r1 (0.934 vs 0.932).

## Surprising / cautions
- Raising the LayerNorm lr to 1e-3 improved the scene model on r2 (+0.03 test_seen, +0.027 Mora hold-out) but not on original-file r1 pixels (0.932 vs 0.934), and raised the Vript false-positive rate at the 95% threshold (0.093 vs 0.063): the r2-trained model got better at r2-style content, not more robust to compression changes.
- Face detection is far from solved: best face AUC 0.862 on a 555-video hold-out from 280 originals; face robustness drops 0.06-0.08 under blur/noise (D 0.862 to 0.78).
- Run C face robustness entries are missing for C (its face evaluation predates the degraded copies); C2, D, E have them.
