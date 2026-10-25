# m30: paired tests and the Veo 3.1 metadata diagnosis (Prompt 32 step 0) — PRELIMINARY (single seed)

Code: `src/dfd/eval/paired.py` (+ `tests/test_paired.py`, 5 tests), `scripts/paired_tests.py`. Raw: `reports/data/m30_paired.json`, `reports/data/m30_veo_metadata.json`.

## 1. Paired bootstrap
Method: both models are scored on the same resampled videos; clusters are drawn with replacement (1,000 resamples, seed 0). Clusters: GenVidBench pair id (the video itself when it has none), FF++ original id on the face sets, the CoCoVideo pair id on CoCoVideo, the video on DF26. Δ = AUC(first) − AUC(second). "sign flips" = fraction of resamples whose Δ has the opposite sign to the observed Δ. Verdict: first/second better if the 95% CI of Δ excludes 0, else inside noise.

**What this does and does not cover.** It measures the noise from *which clips* are in the set. It does not measure training-seed noise. The only seed spread available is m29 (ASUS, LayerNorm-only, 1,000 steps, seeds 0 and 1): the test AUCs differ by 0.003 (test_seen 0.8655 vs 0.8629; hold-out 0.9282 vs 0.9297; balanced 0.8577 vs 0.8552) , i.e. much less than most "significant" Δ below but it is two seeds of a different configuration. Treat |Δ| below about 0.02 as unreliable even when the CI excludes 0.

Pairs requested: C vs C2, C2 vs E, D vs E, on the m24 scene and face sets (r2 and r1), plus the m28 cross-dataset sets. Full table (66 rows):

| pair (first − second) | set | n | AUC first | AUC second | Δ AUC [95% CI] | sign flips | verdict |
|---|---|---|---|---|---|---|---|
| C vs C2 | scene test_seen r2 | 6953 | 0.887 | 0.917 | -0.030 [-0.035, -0.025] | 0.000 | second better |
| C vs C2 | scene Mora hold-out r2 | 5341 | 0.942 | 0.969 | -0.027 [-0.032, -0.023] | 0.000 | second better |
| C vs C2 | scene Mora hold-out r1 | 5341 | 0.934 | 0.932 | +0.002 [-0.003, +0.008] | 0.210 | inside noise |
| C vs C2 | scene sub3k r2 | 2999 | 0.885 | 0.917 | -0.032 [-0.039, -0.025] | 0.000 | second better |
| C vs C2 | scene sub3k r1 | 2999 | 0.869 | 0.878 | -0.008 [-0.015, -0.001] | 0.015 | second better |
| C vs C2 | face test_seen r2 | 258 | 0.514 | 0.548 | -0.035 [-0.059, -0.012] | 0.004 | second better |
| C vs C2 | face simswap hold-out r2 | 555 | 0.481 | 0.439 | +0.042 [+0.027, +0.058] | 0.000 | first better |
| C vs C2 | face all-data secondary r2 | 774 | 0.501 | 0.496 | +0.005 [-0.007, +0.017] | 0.229 | inside noise |
| C vs C2 | face overall r2 | 8537 | 0.502 | 0.509 | -0.007 [-0.013, +0.001] | 0.041 | inside noise |
| C vs C2 | face test_seen r1 | 258 | 0.527 | 0.575 | -0.048 [-0.073, -0.026] | 0.000 | second better |
| C vs C2 | face simswap hold-out r1 | 555 | 0.483 | 0.475 | +0.008 [-0.006, +0.021] | 0.128 | inside noise |
| C vs C2 | face all-data secondary r1 | 774 | 0.506 | 0.522 | -0.015 [-0.028, -0.004] | 0.004 | second better |
| C vs C2 | CoCoVideo test r2 | 2571 | 0.522 | 0.539 | -0.017 [-0.022, -0.013] | 0.000 | second better |
| C vs C2 | CoCoVideo Jimeng hold-out r2 | 1975 | 0.561 | 0.590 | -0.029 [-0.035, -0.023] | 0.000 | second better |
| C vs C2 | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.527 | 0.565 | -0.039 [-0.046, -0.031] | 0.000 | second better |
| C vs C2 | DF26 open-weight pooled r2 | 1897 | 0.523 | 0.563 | -0.040 [-0.067, -0.013] | 0.003 | second better |
| C vs C2 | DF26 closed-source pooled r2 | 1065 | 0.722 | 0.681 | +0.041 [+0.015, +0.069] | 0.000 | first better |
| C vs C2 | CoCoVideo test r1 | 2571 | 0.547 | 0.592 | -0.045 [-0.052, -0.038] | 0.000 | second better |
| C vs C2 | CoCoVideo Jimeng hold-out r1 | 1975 | 0.579 | 0.617 | -0.038 [-0.045, -0.031] | 0.000 | second better |
| C vs C2 | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.509 | 0.497 | +0.012 [+0.003, +0.020] | 0.003 | first better |
| C vs C2 | DF26 open-weight pooled r1 | 1897 | 0.500 | 0.495 | +0.005 [-0.023, +0.033] | 0.364 | inside noise |
| C vs C2 | DF26 closed-source pooled r1 | 1065 | 0.670 | 0.503 | +0.167 [+0.139, +0.197] | 0.000 | first better |
| C2 vs E | scene test_seen r2 | 6953 | 0.917 | 0.909 | +0.008 [+0.003, +0.012] | 0.001 | first better |
| C2 vs E | scene Mora hold-out r2 | 5341 | 0.969 | 0.944 | +0.025 [+0.021, +0.029] | 0.000 | first better |
| C2 vs E | scene Mora hold-out r1 | 5341 | 0.932 | 0.920 | +0.012 [+0.007, +0.018] | 0.000 | first better |
| C2 vs E | scene sub3k r2 | 2999 | 0.917 | 0.907 | +0.010 [+0.004, +0.017] | 0.000 | first better |
| C2 vs E | scene sub3k r1 | 2999 | 0.878 | 0.872 | +0.006 [-0.001, +0.013] | 0.056 | inside noise |
| C2 vs E | face test_seen r2 | 258 | 0.548 | 0.715 | -0.167 [-0.215, -0.113] | 0.000 | second better |
| C2 vs E | face simswap hold-out r2 | 555 | 0.439 | 0.793 | -0.353 [-0.383, -0.327] | 0.000 | second better |
| C2 vs E | face all-data secondary r2 | 774 | 0.496 | 0.750 | -0.254 [-0.279, -0.231] | 0.000 | second better |
| C2 vs E | face overall r2 | 8537 | 0.509 | 0.820 | -0.311 [-0.324, -0.299] | 0.000 | second better |
| C2 vs E | face test_seen r1 | 258 | 0.575 | 0.748 | -0.173 [-0.225, -0.119] | 0.000 | second better |
| C2 vs E | face simswap hold-out r1 | 555 | 0.475 | 0.813 | -0.338 [-0.366, -0.314] | 0.000 | second better |
| C2 vs E | face all-data secondary r1 | 774 | 0.522 | 0.779 | -0.258 [-0.282, -0.233] | 0.000 | second better |
| C2 vs E | CoCoVideo test r2 | 2571 | 0.539 | 0.529 | +0.010 [+0.005, +0.016] | 0.000 | first better |
| C2 vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.590 | 0.566 | +0.024 [+0.018, +0.031] | 0.000 | first better |
| C2 vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.565 | 0.556 | +0.009 [-0.004, +0.020] | 0.083 | inside noise |
| C2 vs E | DF26 open-weight pooled r2 | 1897 | 0.563 | 0.558 | +0.005 [-0.035, +0.043] | 0.404 | inside noise |
| C2 vs E | DF26 closed-source pooled r2 | 1065 | 0.681 | 0.533 | +0.148 [+0.108, +0.191] | 0.000 | first better |
| C2 vs E | CoCoVideo test r1 | 2571 | 0.592 | 0.590 | +0.001 [-0.007, +0.010] | 0.364 | inside noise |
| C2 vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.617 | 0.609 | +0.008 [-0.000, +0.016] | 0.029 | inside noise |
| C2 vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.497 | 0.514 | -0.017 [-0.029, -0.006] | 0.002 | second better |
| C2 vs E | DF26 open-weight pooled r1 | 1897 | 0.495 | 0.561 | -0.066 [-0.105, -0.026] | 0.001 | second better |
| C2 vs E | DF26 closed-source pooled r1 | 1065 | 0.503 | 0.502 | +0.000 [-0.044, +0.046] | 0.494 | inside noise |
| D vs E | scene test_seen r2 | 6953 | 0.618 | 0.909 | -0.291 [-0.302, -0.278] | 0.000 | second better |
| D vs E | scene Mora hold-out r2 | 5341 | 0.543 | 0.944 | -0.401 [-0.418, -0.384] | 0.000 | second better |
| D vs E | scene Mora hold-out r1 | 5341 | 0.425 | 0.920 | -0.495 [-0.514, -0.477] | 0.000 | second better |
| D vs E | scene sub3k r2 | 2999 | 0.592 | 0.907 | -0.315 [-0.337, -0.295] | 0.000 | second better |
| D vs E | scene sub3k r1 | 2999 | 0.512 | 0.872 | -0.360 [-0.383, -0.337] | 0.000 | second better |
| D vs E | face test_seen r2 | 258 | 0.742 | 0.715 | +0.027 [-0.010, +0.064] | 0.081 | inside noise |
| D vs E | face simswap hold-out r2 | 555 | 0.862 | 0.793 | +0.070 [+0.048, +0.092] | 0.000 | first better |
| D vs E | face all-data secondary r2 | 774 | 0.801 | 0.750 | +0.051 [+0.031, +0.072] | 0.000 | first better |
| D vs E | face overall r2 | 8537 | 0.878 | 0.820 | +0.058 [+0.048, +0.068] | 0.000 | first better |
| D vs E | face test_seen r1 | 258 | 0.756 | 0.748 | +0.008 [-0.029, +0.043] | 0.341 | inside noise |
| D vs E | face simswap hold-out r1 | 555 | 0.874 | 0.813 | +0.062 [+0.041, +0.081] | 0.000 | first better |
| D vs E | face all-data secondary r1 | 774 | 0.815 | 0.779 | +0.035 [+0.015, +0.056] | 0.002 | first better |
| D vs E | CoCoVideo test r2 | 2571 | 0.609 | 0.529 | +0.080 [+0.067, +0.092] | 0.000 | first better |
| D vs E | CoCoVideo Jimeng hold-out r2 | 1975 | 0.586 | 0.566 | +0.020 [+0.009, +0.033] | 0.000 | first better |
| D vs E | CoCoVideo Vivago (exploratory) r2 | 2000 | 0.552 | 0.556 | -0.004 [-0.018, +0.008] | 0.244 | inside noise |
| D vs E | DF26 open-weight pooled r2 | 1897 | 0.527 | 0.558 | -0.031 [-0.066, +0.005] | 0.044 | inside noise |
| D vs E | DF26 closed-source pooled r2 | 1065 | 0.418 | 0.533 | -0.115 [-0.151, -0.075] | 0.000 | second better |
| D vs E | CoCoVideo test r1 | 2571 | 0.621 | 0.590 | +0.031 [+0.017, +0.044] | 0.000 | first better |
| D vs E | CoCoVideo Jimeng hold-out r1 | 1975 | 0.595 | 0.609 | -0.014 [-0.028, +0.000] | 0.030 | inside noise |
| D vs E | CoCoVideo Vivago (exploratory) r1 | 2000 | 0.522 | 0.514 | +0.008 [-0.007, +0.022] | 0.151 | inside noise |
| D vs E | DF26 open-weight pooled r1 | 1897 | 0.537 | 0.561 | -0.025 [-0.061, +0.013] | 0.093 | inside noise |
| D vs E | DF26 closed-source pooled r1 | 1065 | 0.366 | 0.502 | -0.137 [-0.177, -0.094] | 0.000 | second better |

### Reading
- **C vs C2 (lr 1e-4 vs 1e-3, same data):** C2 is better on the seen scene sets by about 0.03 (r2; Δ −0.030 [−0.035, −0.025] on test_seen, −0.027 on the Mora hold-out), and by 0.008 or less on r1 (Mora hold-out r1 inside noise). C2 also leads on CoCoVideo (+0.02 to +0.04) and DF26 open-weight r2. On DF26 closed-source Run C is better (+0.041 r2, +0.167 r1), and the C2 collapse on r1 (0.503) is a real difference, not noise. On the face sets both are at chance; the significant face differences are ±0.04 around 0.5.
- **C2 vs E (scene-only vs joint):** the scene-only model is better on the seen scene sets but by 0.008 to 0.025, a small difference; on the face sets the joint model is far better (+0.17 to +0.35). On CoCoVideo C2 − E is +0.010 (test) and +0.024 (Jimeng) r2 with CIs excluding 0, but about 0 on r1; DF26 open-weight is inside noise on r2 (and E better on r1 by 0.066); DF26 closed-source: C2 much better on r2 (+0.148), tie on r1.
- **D vs E (face-only vs joint):** the face-only model is better on the face sets by 0.03 to 0.07 (test_seen inside noise), and much worse on every scene set (−0.29 to −0.50). On CoCoVideo D is better on test (+0.080 r2, +0.031 r1), on Jimeng +0.020 r2 and inside noise on r1, and Vivago inside noise. On DF26 closed-source D is worse (−0.115 r2, −0.137 r1; D is below 0.5), open-weight inside noise.
- Inside the noise (CI includes 0): C vs C2 on Mora hold-out r1, face all-data and overall; C2 vs E on sub3k r1, CoCoVideo test r1, Vivago r2, DF26 open r2, DF26 closed r1; D vs E on face test_seen, Vivago, DF26 open-weight (both recipes), Jimeng r1.

## 2. Why Veo 3.1 has a metadata shortcut in DF26 (diagnosis)
DF26 Veo 3.1 (200 videos) against the 271 DF26 reals. All 1280x720 H.264 at 24 fps vs the reals' 23.976 to 50 fps. AUC of each field alone (r1 = original files; r2 = N2 re-encode), and the 5-fold CV boosted-tree AUC on that field alone:

| field | r1 AUC alone | r2 AUC alone | CV-AUC alone (r1 / r2) |
|---|---|---|---|
| duration | 0.025 | 0.025 | 0.991 / 0.984 |
| fps | 0.221 | 0.500 | n/a (a constant after N2) |
| bitrate | 0.407 | 0.729 | 0.726 / 0.686 |
| width, height | 0.500 | 0.500 | 0.499 |
| all four | | | 0.993 / 0.984 |

**The cue is duration.** 195 of the 200 Veo clips are exactly 4.00 s (5 are 6.00 s) while all 271 reals are 5.00 to 5.02 s; duration alone gives CV-AUC 0.991 (r1) and 0.984 (r2), the same as all four fields. Re-encoding to 24 fps / short side 256 (N2) keeps the durations (4.00 vs 5.00), so N2 does not remove it. fps (24 vs mixed) separates r1 only (0.22) and is constant after N2; bitrate is a weak cue (0.69 to 0.73) and resolution carries none.
**Can a per-frame model see it?** No, not directly: the models take 8 frames of pixels and mean-pool per-frame logits; container duration, fps and bitrate are not inputs, and the frame timestamps are not fed to the network. The only indirect trace is that 8 uniformly sampled frames are 0.50 s apart for Veo and 0.625 s apart for the reals, which a model averaging independent per-frame scores cannot use. Bitrate-driven texture (CRF 23 on r2 equalises it) is the one cue partially visible in pixels. So Run C's 0.72 on Veo is not explained by the duration shortcut, but the dataset's metadata-only ceiling (0.98) means a model with access to clip length (e.g. any temporal or timestamp feature) could reach ~0.98 without looking at the content. Other closed generators: Grok and Kling are separated by duration alone (1.000), Wan 2.6 only by bitrate (r2 0.785), duration 0.495 on r2.
