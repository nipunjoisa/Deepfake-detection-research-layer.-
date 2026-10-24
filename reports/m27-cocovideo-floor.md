# m27: CoCoVideo floor table and pre-registered hold-out (Prompt 31 step 2) — PRELIMINARY (single seed)

Code: `scripts/cocovideo_floor.py`, `scripts/prereg_cocovideo.py`. Data: `reports/data/m27_floor.{csv,json}`, `reports/data/m27_prereg.json`, `data/splits/holdout_cocovideo_primary.csv`.
Pre-registration commit: **a7af749** (before any trained model touched CoCoVideo or DF26).

## Step 1: embeddings (frozen CLIP ViT-B/16, wrapper default, fp32, MPS)
| recipe | videos / images | time | throughput | shard |
|---|---|---|---|---|
| r1 | 25,611 / 204,888 | 2,725 s | 75.2 img/s | (25611, 8, 512) float16, 209.8 MB |
| r2 | 25,611 / 204,888 | 2,780 s | 73.7 img/s | same |

Shard checks (both): SHA-256 matches the sidecar json, all values finite, 0 all-zero videos, sample ids unique and in manifest order. About 410k images in 1.5 h total, as planned. Embeddings are not in git (EULA); only the shard index json is.

## Step 2: floor table (r2; probe = StandardScaler + LogReg C=0.01, balanced; 1,000-resample bootstrap CI, seed 0)
Metadata = width, height, duration, bitrate of the N2 re-encoded files, boosted trees, seed 0. "Fit on others" = fit on the other generators (row c), on the train split (b), on the S-N2 scene pool (a). LOGO sets = the generator's 1,000 fakes plus the reals of its folder N (the paired reals where they exist), all splits (source clips are unique to a generator, so nothing leaks).

| row | held-out | n fake / real | frozen-CLIP AUC [95% CI] | N2 metadata AUC (fit on others / grouped) | N2 metadata AUC within-set CV |
|---|---|---|---|---|---|
| (a) cross-dataset S-N2 scene pool -> CoCoVideo test | - | 1303 / 1268 | 0.583 [0.561, 0.607] | 0.501 |  |
| (b) random grouped split inside CoCoVideo | - | 1303 / 1268 | 0.804 [0.786, 0.821] | 0.967 |  |
| (c) LOGO | hailuo | 1000 / 967 | 0.854 [0.838, 0.871] | 0.972 | 0.993 |
| (c) LOGO | jimeng | 1000 / 975 | 0.719 [0.696, 0.742] | 0.488 | 0.530 |
| (c) LOGO | kling | 1000 / 1000 | 0.514 [0.490, 0.539] | 0.997 | 1.000 |
| (c) LOGO | luma | 1000 / 959 | 0.854 [0.838, 0.871] | 0.985 | 0.993 |
| (c) LOGO | midjourney | 1000 / 1000 | 0.833 [0.815, 0.852] | 0.986 | 0.996 |
| (c) LOGO | pika | 1000 / 1000 | 0.791 [0.773, 0.810] | 1.000 | 1.000 |
| (c) LOGO | pixverse | 1000 / 957 | 0.863 [0.847, 0.878] | 0.979 | 1.000 |
| (c) LOGO | runway | 1000 / 827 | 0.812 [0.793, 0.832] | 0.984 | 0.993 |
| (c) LOGO | seedance | 1000 / 970 | 0.907 [0.895, 0.920] | 0.982 | 0.995 |
| (c) LOGO | sora | 971 / 1000 | 0.806 [0.787, 0.824] | 0.979 | 0.997 |
| (c) LOGO | veo | 1000 / 995 | 0.931 [0.921, 0.942] | 0.985 | 1.000 |
| (c) LOGO | vidu | 1000 / 990 | 0.533 [0.507, 0.558] | 0.000 | 1.000 |
| (c) LOGO | vivago | 1000 / 1000 | 0.656 [0.633, 0.680] | 0.876 | 0.995 |

| generator | CLIP AUC, cross-dataset probe, CoCoVideo test (n fake/real) |
|---|---|
| hailuo | 0.620 [0.535, 0.705] (88/82) |
| jimeng | 0.553 [0.476, 0.628] (101/99) |
| kling | 0.519 [0.432, 0.604] (90/90) |
| luma | 0.633 [0.547, 0.705] (98/93) |
| midjourney | 0.620 [0.545, 0.687] (118/118) |
| pika | 0.671 [0.596, 0.747] (95/95) |
| pixverse | 0.592 [0.515, 0.668] (97/95) |
| runway | 0.591 [0.506, 0.671] (97/77) |
| seedance | 0.671 [0.604, 0.739] (115/110) |
| sora | 0.601 [0.526, 0.676] (101/107) |
| veo | 0.602 [0.510, 0.684] (85/85) |
| vidu | 0.480 [0.408, 0.554] (115/114) |
| vivago | 0.523 [0.439, 0.599] (103/103) |

## Reading
- **Cross-dataset (a): 0.583 [0.561, 0.607].** A frozen probe trained on GenVidBench barely transfers to CoCoVideo; the metadata of the N2 files gives 0.501 (the GenVidBench metadata shortcut does not carry over). Per generator the probe is 0.48 to 0.67 with CIs of about ±0.08, so only Pika and Seedance (0.67) are clearly above chance; Vidu (0.48), Kling (0.52) and Vivago (0.52) are at chance.
- **Inside CoCoVideo (b): 0.804** with the same probe, versus metadata-only **0.967**: even inside the dataset the metadata is a stronger separator than frozen CLIP.
- **LOGO (c)** CLIP AUC runs 0.51 (Kling) to 0.93 (Veo); Vidu (0.53) and Kling (0.51) are not found from the other twelve generators. Metadata separates 11 of 13 generators at ≥0.97 whether it is fit on the others or inside the set. Only Jimeng has no metadata shortcut after N2 (0.488 LOGO, 0.530 within-set).

## Why Jimeng's metadata AUC is 0.275 (m15), and what it means
The 0.275 is the leave-one-generator-out AUC on the **original** files (r1 manifest, test split, 101 fakes / 99 reals). It is below 0.5 because the shortcut exists but points the other way:
- The other 12 generators' fakes have exactly 24.0 fps and a duration slightly **shorter** than their reals (duration-alone AUC about 0.005); trees fit on them learn "short, 24.0 fps = fake".
- Jimeng's fakes run at 24.12 fps and 5.02 s, i.e. **longer** than its reals (24.0 or 23.98 fps, 5.00 s; duration-alone AUC 0.998). The same rule therefore labels Jimeng's reals as fake and its fakes as real: AUC below 0.5.
- Inside Jimeng alone the original-file metadata separates the classes almost perfectly (5-fold CV AUC 0.9998). So 0.275 is not "no signal": a model that learns the other generators' length cue is confidently wrong on Jimeng. It would also fail a model trained on Jimeng's own cue elsewhere.
- After the N2 re-encode (24 fps, short side 256) the cue is gone: Jimeng's duration-alone AUC is 0.501, LOGO 0.488, within-set CV 0.530. Jimeng is the only CoCoVideo generator whose N2 metadata does not separate it.
- The same sign flip appears for Vidu after N2: LOGO metadata AUC 0.000 but within-set CV 1.000 (Vidu's fakes are longer than its reals). An AUC far below 0.5 is a complete, inverted shortcut, not an absence of one.

## Pre-registration (commit a7af749)
Rule: `scripts/prereg_cocovideo.py` docstring. Gate 1: N2 metadata AUC < 0.99; Gate 2: frozen-CLIP LOGO AUC in [0.65, 0.95]; prefer closed-source (all 13 are commercial, so no discrimination), then the lowest Gate-2 AUC; if none passes, the primary is the cross-dataset test (a).
- **Disclosure of a decision made after seeing numbers:** Gate 1 was operationalised as the within-set CV metadata AUC, not the LOGO metadata AUC, after seeing the metadata numbers (no CLIP numbers for the gate had been looked at beyond the floor run itself, and no trained model had been scored on CoCoVideo). Reason: the LOGO value is inverted for Vidu (0.0) and Jimeng, so "< 0.99" would pass sets with a complete shortcut; the within-set value is the metadata number reported next to every evaluation set.
- **Outcome: the only candidate is Jimeng** (Gate 1 0.530, Gate 2 0.719 [0.696, 0.742]); hold-out = Jimeng's 1,000 fakes + its 975 reals.
- Under the literal LOGO reading, ten generators pass both gates and the lowest Gate-2 AUC is **Vivago** (0.656; but its within-set metadata AUC is 0.995). Vivago is evaluated in step 3 as an exploratory second hold-out (`coco_holdout_alt`); it never replaces the primary.
- Kling and Vidu fail Gate 2 (too hard for the frozen probe); every other generator fails Gate 1 (within-set metadata AUC 0.993 to 1.000).
