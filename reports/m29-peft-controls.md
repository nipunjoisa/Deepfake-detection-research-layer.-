# m29 — PEFT controls: Effort learning rate, capacity-matched DevFD, seed spread (PRELIMINARY)

**Everything below is PRELIMINARY.** Same machine (ASUS, GTX 1660 Ti, fp32, batch 4 clips), same data, split files, evaluation sets and config as `reports/m25-peft-ablation.md` (1,000 steps x 4 clips, balanced sampling, live degradation p = 0.5, cosine with 100 warm-up steps, weight decay 0.01, validation every 250 steps on the same fixed 1,000-clip subset, best checkpoint by that validation AUC only, evaluation on test_seen 3,000, the Mora hold-out 5,341 and a balanced 3,000, bootstrap 95% CIs, metadata-only AUC beside each). The only changes are the ones named below. Budget 8 h from 22:12 on 2026-10-24; the last run finished at 05:34, and a further run needs at least 2 h, so I stopped there. **Only five new runs fit; the seeds part is incomplete** (section 4).

## 1. What was run
| Run | What changes versus the m25 run of the same family | Trainable | Notes |
|---|---|---|---|
| `m29_effort_lr1e-3` | Effort, adapted-parameter lr 1e-3 (head 1e-3), seed 0 | 74,289 | step 1 |
| `m29_devfd_matched` | DevFD with **rank 1, one Fake-LoRA + Real-LoRA (2 experts), LoRA only in blocks 7-11** (both FFN matrices), lr 1e-4, seed 0 | **77,313** (76,800 LoRA + 513 head; **+4.1 %** vs Effort's 74,289) | step 2. The default rank 8 x 2 experts x 12 blocks gives 1,474,560; even rank 1 x 2 experts in all 12 blocks would give 184,320, above Effort's 73,776, so the number of adapted blocks had to shrink as well. 5 blocks was the closest rank-1 setting (4 blocks = 61,953, -17 %). Experts cannot go below 2 (Real + one Fake) |
| `m29_ln_s1` | LayerNorm-only, seed 1 (validation subset pinned to the seed-0 subset with the new `eval.val_seed=0`) | 40,449 | step 3 |
| not run | LayerNorm-only seed 2, DevFD default seeds 1 and 2, Effort seeds 1 and 2 | | budget |

Effort lr choice (validation AUC only): lr 1e-4 (m25) 0.8277 vs **lr 1e-3 0.8760** -> **1e-3**; the test-set numbers did not influence the choice. Code added: `blocks` option in `dfd.models.peft.devfd` (+ test), `eval.val_seed` in the trainer, `scripts/m29_chain.ps1` (restart-safe driver with the 8 h budget rule), `scripts/m29_summary.py`. All runs finished on attempt 1 (no retries).

## 2. Results (AUC; 95% CI over test videos in the sub-rows; seeds as listed)
Per-variant table. "mean / range" is across the seeds that exist; with one seed there is no range.

| Variant | Trainable | Seeds run | test_seen 3,000: mean (range) | hold-out 5,341: mean (range) | balanced 3,000: mean (range) | best val AUC (seeds) |
|---|---|---|---|---|---|---|
| LayerNorm-only, lr 1e-4 | 40,449 | 0, 1 | 0.864 (0.863-0.866) | 0.929 (0.928-0.930) | 0.857 (0.855-0.858) | 0.848, 0.842 |
| Effort/SVD, lr 1e-4 (m25) | 74,289 | 0 | 0.848 | 0.905 | 0.839 | 0.828 |
| Effort/SVD, **lr 1e-3** (chosen) | 74,289 | 0 | **0.886** | **0.945** | **0.881** | 0.876 |
| DevFD default (rank 8, 12 blocks, lr 1e-4) (m25) | 1,475,073 | 0 | **0.898** | **0.956** | **0.892** | 0.898 |
| DevFD capacity-matched (rank 1, blocks 7-11, lr 1e-4) | 77,313 | 0 | 0.881 | 0.932 | 0.875 | 0.875 |

Per-seed values (LayerNorm-only): test_seen 0.8655 (seed 0), 0.8629 (seed 1); hold-out 0.9282, 0.9297; balanced 0.8577, 0.8552. 95% CIs of the single runs (test-sample noise): Effort lr 1e-3: 0.886 [0.874, 0.897] / 0.945 [0.938, 0.951] / 0.881 [0.868, 0.893]; matched DevFD: 0.881 [0.869, 0.893] / 0.932 [0.924, 0.939] / 0.875 [0.862, 0.887]; the others are in m25 (`reports/data/m25_eval_*.json`, `m29_summary.json`). Metadata-only AUC next to every set is unchanged (0.999 / 0.998 / 1.000, same videos).

Paired bootstrap of the AUC difference on the same videos (1,000 resamples; test-sample noise only; `reports/data/m29_summary.json`), seed-0 runs:

| Difference | test_seen | hold-out | balanced |
|---|---|---|---|
| Effort lr 1e-3 - LayerNorm | +0.021 [+0.013, +0.028] | +0.016 [+0.010, +0.022] | +0.023 [+0.016, +0.031] |
| Effort lr 1e-4 - LayerNorm (m25) | -0.017 [-0.021, -0.013] | -0.024 [-0.028, -0.020] | -0.019 [-0.023, -0.014] |
| DevFD matched - LayerNorm | +0.016 [+0.011, +0.021] | +0.003 [-0.001, +0.007] | +0.017 [+0.011, +0.022] |
| DevFD matched - Effort lr 1e-3 | -0.005 [-0.011, +0.001] | -0.013 [-0.018, -0.008] | -0.006 [-0.013, -0.001] |
| DevFD default - DevFD matched | +0.017 [+0.012, +0.021] | +0.024 [+0.020, +0.028] | +0.017 [+0.012, +0.022] |
| DevFD default - Effort lr 1e-3 | +0.012 [+0.007, +0.016] | +0.011 [+0.008, +0.015] | +0.011 [+0.006, +0.016] |
| DevFD default - LayerNorm | +0.032 [+0.026, +0.040] | +0.027 [+0.022, +0.033] | +0.034 [+0.027, +0.042] |

## 3. Plain reading (PRELIMINARY)
1. **Is Effort's gap an lr effect? Yes, largely.** At lr 1e-4 Effort was 0.02 below LayerNorm-only; at lr 1e-3 it is 0.02 above it, on all three sets, and its validation AUC rose from 0.828 to 0.876 (training loss 0.51 -> 0.37, the lowest of the 74k-parameter runs). The m25 conclusion "Effort < LayerNorm-only" was an under-training artefact of the shared 1e-4. **Caveat in the other direction:** only Effort got a learning-rate check (two values). LayerNorm-only was never run at 1e-3, so "Effort (1e-3) > LayerNorm-only (1e-4)" may partly be LayerNorm-only's own lr being too low; DevFD at 1e-3 failed to learn in the 200-step smoke test (m20) and was not retried here. All lrs except Effort's remain untuned.
2. **Does DevFD stay ahead when capacity is matched? Partly, and not against Effort.** Cutting DevFD from 1.48M to 77k parameters (rank 1, 5 blocks) loses 0.017-0.024 AUC, i.e. more than half of its 0.027-0.034 lead over LayerNorm-only. The matched DevFD is still above LayerNorm-only on test_seen (+0.016) and balanced (+0.017) but **not on the hold-out (+0.003, CI includes 0)**, and it is **below Effort at lr 1e-3** (-0.005 to -0.013). The full-size DevFD remains ahead of Effort at lr 1e-3 by +0.011. So a large part of m25's "DevFD wins" was capacity; a smaller residual may be capacity-independent or may simply be "more parameters keep helping" (the effect of the matched design's other differences - 5 blocks only, rank 1, lr 1e-4 - cannot be separated here).
3. **Seed-to-seed spread against the gaps:** the only variant with two seeds, LayerNorm-only, differs by 0.003 / 0.002 / 0.003 AUC between seeds (and by 0.005 in validation AUC), while the gaps discussed above are 0.011-0.034 (about 4-12 times larger) and Effort's lr effect is 0.04. That supports the larger gaps, but **it is one variant and two seeds**; DevFD and Effort have a single seed each, so their own spread is unmeasured. The seed in this harness changes sampling order and live-degradation draws; the pretrained backbone and the zero-initialised head are the same for every seed (DevFD's LoRA A matrices do depend on the seed), so these spreads probably understate what a different initialisation would give. Gaps below about 0.01 (matched DevFD vs Effort on test_seen and balanced; matched DevFD vs LayerNorm on the hold-out) should be regarded as inside the noise.
4. **Where the order stands (seed 0, all PRELIMINARY):** DevFD default (0.898 / 0.956 / 0.892) > Effort lr 1e-3 (0.886 / 0.945 / 0.881) > matched DevFD (0.881 / 0.932 / 0.875) > LayerNorm-only (0.864 / 0.929 / 0.857, two-seed mean) > Effort lr 1e-4 (0.848 / 0.905 / 0.839). The hold-out set still scores higher than the seen test set for every variant, as in m25 and in the Mac's Run C, so none of this shows better generalisation to unseen generators.
5. The metadata-only classifier stays at 0.998-1.000 on every set (duration), so nothing here tests duration-related shortcuts.

## 4. GPU slow mode per run (times are NOT comparable between runs)
The ASUS GPU switches between a fast mode (about 23 img/s at this batch) and a thermally triggered slow mode (about 6 img/s) at random; whether a run mostly sat in one of them decided its wall time (`reports/m16-asus-gpu-diagnosis.md`). Slow = a step below 11.75 img/s; "monitor" = share of busy 10 s GPU samples below 45 W.

| Run | Steps in slow mode | Compute time in slow mode | Monitor slow share | Training wall (incl. validation) | Median img/s | VRAM peak |
|---|---|---|---|---|---|---|
| m25_ln (LayerNorm seed 0) | 52 % | 80 % | not recorded (CSV overwritten) | 82.9 min | 6.3 | 3,784 MiB |
| m29_ln_s1 (LayerNorm seed 1) | 85 % | 96 % | 93 % | 107.7 min | 6.1 | 3,784 MiB |
| m25_effort (lr 1e-4) | 92 % | 98 % | 96 % | 124.6 min | 5.6 | 4,072 MiB |
| m29_effort_lr1e-3 | 26 % | 58 % | 56 % | 61.2 min | 21.4 | 4,072 MiB |
| m25_devfd (default) | 29 % | 63 % | 59 % | 64.0 min | 21.7 | 4,746 MiB |
| m29_devfd_matched | 21 % | 53 % | 52 % | 44.4 min | 32.9 | 2,233 MiB |

The matched DevFD is genuinely cheaper, not just lucky: LoRA sits only in blocks 7-11, so the backward pass stops at block 7 (median 32.9 img/s, higher than the 23.6 fast-mode reference of the other variants; VRAM 2.2 GiB vs 3.8-4.7). That is a side effect of the matching, not a free improvement.

## 5. Not done / limits
Budget: DevFD seeds 1-2, Effort seeds 1-2 and LayerNorm seed 2 were not run (the chain's rule: start a run only with at least 2 h of budget left; the last run ended at 05:34 of a 06:12 budget). So the spread claim rests on LayerNorm-only seeds 0 and 1. Not tested: LayerNorm-only and DevFD learning rates, other capacity-matched DevFD layouts (for example more blocks with a lower-capacity expert, or LoRA in different blocks), and a matched Effort/LayerNorm comparison at equal wall time. The m25 caveats (single machine, 1,000 steps, 3,000-clip evaluation subsets, DevFD identification and implementation choices in m20) carry over. Seeds in this harness do not re-initialise the frozen or pretrained weights.

## 6. Files
`scripts/m29_chain.ps1`, `scripts/m29_summary.py`, `configs/train/m25_ablation.yaml` (unchanged), `src/dfd/models/peft/devfd.py` (`blocks`), `src/dfd/train/train.py` (`eval.val_seed`), `tests/test_peft_variants.py`; `reports/data/m25_eval_m29_*.json`, `reports/data/m29_summary.json`. Not in git: `C:\dfd-data\r2_subset\runs\m29_*`, `C:\dfd-data\scratch\bench\m29\`.
