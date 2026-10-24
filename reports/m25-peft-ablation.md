# m25 — PEFT ablation on the ASUS: LayerNorm-only vs Effort/SVD vs DevFD (PRELIMINARY)

**Everything below is PRELIMINARY: one seed (0), untuned learning rates, 1,000 steps x 4 clips.** Machine: ASUS (GTX 1660 Ti Max-Q 6 GB, fp32, torch 2.6.0+cu124), 2026-10-23/24, AC power, system settings unchanged. Data: a LAN copy of the r2 subset moved from the Mac (section 1). The result table is **ASUS-only**; the Mac's Run C appears only as a labelled footnote.

## 1. Data transfer (step 1)
| Item | Value |
|---|---|
| Package | `reports/data/lan_transfer.txt` appeared on origin/main at 11:45 on 2026-10-23 (polled every 2 min from 10:07). 60,574 files, 33,656,824,870 bytes: GenVidBench S-N2 r2 pixels (51,997 rows), FF++ originals (1,000), DF40 full-frame (7,567), manifests, splits |
| Route | HTTP over the local Wi-Fi from the Mac's IP address (the `.local` mDNS name did not resolve; the IP URL did). curl, 8 then 24 parallel workers, file-level resume (the server has no Range support) |
| Free disk before | 183 GB (needed 60) |
| Speed | about 2 MB/s for the first 2 hours (ping 0.5-1 s under load; 8 and 24 connections gave the same rate), then faster; I pushed a progress note asking the Mac to keep its 4-hour server up (it was not needed in the end) |
| Verification | **all 60,574 files match `package_sha256.txt`**; 5 files were re-fetched after I restarted the downloader; `reports/data/lan_transfer_done.txt` pushed (commit 9f6f539) |
| Elapsed | **3 h 03 min** (11:45 to 14:48) |
| Stored at | `C:\dfd-data\r2_subset` (inside the data root; nothing was sent anywhere else) |

## 2. Harness on the subset (step 2)
`DFD_DATA_ROOT=C:\dfd-data\r2_subset`, manifest `manifests/n2_lan.parquet`, split `splits/holdout_r2_primary.csv.gz`, config `configs/train/m25_ablation.yaml` (the OpenAI CLIP weights cache was copied into `r2_subset\scratch\hf_cache`). Every split row has its pixel file: train 36,220 / val 4,587 / test_seen 6,953 / hold-out 5,341 (4,000 Mora fakes + 1,341 same-pair reals) / excluded_blank 237. Training generators: CogVideo, ModelScope, MuseV, Pika, SVD, Text2Video-Zero, VideoCrafter2 (+ HD-VG and Vript reals); **Mora is not in train**. Full pytest suite: 103 passed. 20-step smoke ran (validation, checkpoints, 25 img/s in fast mode). Details: `reports/data/m25_data_check.txt`.

## 3. Setup (step 3)
Same data, seed 0 and recipe for all three runs; the only difference is `model.peft`.

| Item | Value |
|---|---|
| Training data | S-N2 train role without Mora, r2 pixels, 36,145 clips (36,220 train-role rows minus 75 with a constant frame, removed by the trainer's blank filter, as in Run C) |
| Sampling | class- and generator-balanced: 2 real + 2 fake per batch, fakes uniform over the 7 training generators (as the Mac's Run C) |
| Degradation | live, p = 0.5, at least one op, seeded per sample |
| Schedule | AdamW, weight decay 0.01, cosine to 0 with **100 warm-up steps** (Run C: 300; scaled to 1,000 steps), **1,000 steps x 4 clips**, fp32, no gradient clipping |
| Learning rates (UNTUNED, same for all three) | **1e-4** for the adapted parameters (LayerNorm gains and biases | Effort residual factors | DevFD LoRA matrices), **1e-3** for the head. DevFD at 1e-3 did not learn in the earlier smoke test, so 1e-4 was kept for it; nobody tuned any of the three |
| Validation | every 250 steps on a fixed seeded 1,000-clip seen-distribution val subset (clean only; metadata-only reference AUC is logged beside it); the best checkpoint by this val AUC only. The hold-out was never used for selection |
| Retries | auto-resume wrapper (`scripts/train_with_retries.ps1`), up to 3 retries: **all three runs finished on attempt 1** (no retry was needed) |
| Parameters | LayerNorm-only **40,449** trainable; Effort/SVD **74,289** (48 attention matrices, residual rank 1; 73,776 + 513 head); DevFD **1,475,073** (rank 8, Real-LoRA + 1 Fake-LoRA in both FFN matrices of 12 blocks; 1,474,560 + 513 head). Totals 86.19M / 86.27M / 87.67M |

Validation AUC (clean, 1,000 clips) at steps 250 / 500 / 750 / 1,000: LayerNorm-only 0.828 / 0.841 / 0.847 / **0.848**; Effort 0.808 / 0.820 / 0.827 / **0.828**; DevFD 0.857 / 0.883 / 0.893 / **0.898**. The best step was 1,000 for all three (no run had peaked and declined). Training loss (250-step means, includes DevFD's small auxiliary term): LayerNorm-only 0.630 / 0.531 / 0.477 / 0.472; Effort 0.638 / 0.555 / 0.513 / 0.510; DevFD 0.572 / 0.451 / 0.371 / 0.372.

### Speed and slow mode
The ASUS GPU alternates between a fast mode (about 23 img/s at 4 clips) and a thermally triggered slow mode (about 6 img/s, SW power cap, 36 W), see `reports/m16-asus-gpu-diagnosis.md`. "Slow" below = a step under 11.75 img/s (half of 23.5).

| Run | Training wall (incl. validation) | Compute-only img/s mean / median | Images per wall second (incl. validation) | Steps in slow mode | Compute time in slow mode | GPU monitor: busy samples at < 45 W / mean power / max temp | Validation time (4 evaluations) |
|---|---|---|---|---|---|---|---|
| LayerNorm-only | 82.9 min | 14.3 / 6.3 | 6.4 | 52 % | 45.2 of 56.4 min (80 %) | **not available** (see below) | 29 min |
| Effort | 124.6 min | 6.8 / 5.6 | 4.3 | 92 % | 88.3 of 90.2 min (98 %) | 96 % / 35.6 W / 84 C | 41 min |
| DevFD | 64.0 min | 17.0 / 21.7 | 8.3 | 29 % | 29.1 of 46.4 min (63 %) | 59 % / 43.1 W / 84 C | 22 min |

**The speed differences are mostly the GPU's mode, not the method:** Effort happened to run almost entirely in slow mode and DevFD mostly in fast mode, so wall times (125 vs 64 min) must not be read as method cost. The only like-for-like cost figures are fast-mode steps: m20 measured LayerNorm 23.6, Effort about 21.6 and DevFD about 22.2 img/s (about 8 % and 6 % slower) and VRAM peaks of 3.78 / 4.07 / 4.75 GiB, which this run reproduced (3,784 / 4,072 / 4,746 MiB). The LayerNorm run's GPU-monitor CSV was overwritten when I restarted the chain after the session had ended (the monitor is started before the skip check); its slow-mode figures come from the per-step log only. At the planned ASUS rate of about 6 img/s, a 1,000 x 4 run takes about 1.5-2 h of compute plus about 0.5-0.7 h of validation.

## 4. Evaluation (step 4)
Forward-only, fp32, best checkpoint (step 1,000 for all), r2 pixels, bootstrap 95% CIs from 1,000 resamples (seed 0) over test videos; AUC; balanced accuracy at logit 0; metadata-only AUC = 5-fold CV gradient-boosted trees on the same set's own file metadata (width, height, duration, bitrate; the r2 files). Sets: (a) seeded random 3,000 of the 6,953 test_seen clips; (b) the primary hold-out generator (Mora, 4,000 fakes) vs the same pair's 1,341 test reals = 5,341 videos (the full pre-registered set that exists in the package; the leak-free subset is 529 fakes + the same reals); (c) a seeded balanced random 3,000 of test_seen (1,500 + 1,500). Evaluator: `scripts/eval_m25.py`; raw: `reports/data/m25_eval_m25_*.json`.

| Set (n fake / real) | LayerNorm-only AUC [95% CI] | Effort/SVD AUC [95% CI] | DevFD AUC [95% CI] | metadata-only AUC (same set) |
|---|---|---|---|---|
| (a) test_seen, 3,000 (1,536 / 1,464) | 0.865 [0.852, 0.879] | 0.848 [0.834, 0.862] | **0.898** [0.886, 0.909] | 0.999 |
| (b) hold-out Mora vs same-pair reals, 5,341 (4,000 / 1,341) | 0.928 [0.920, 0.935] | 0.905 [0.895, 0.913] | **0.956** [0.950, 0.961] | 0.998 |
| (b) leak-free subset, 1,870 (529 / 1,341) | 0.930 [0.917, 0.942] | 0.902 [0.885, 0.918] | **0.952** [0.941, 0.962] | 0.998 |
| (c) balanced random, 3,000 (1,500 / 1,500) | 0.858 [0.844, 0.871] | 0.839 [0.825, 0.854] | **0.892** [0.880, 0.903] | 1.000 |

Balanced accuracy at logit 0 [95% CI]: (a) 0.808 [0.794, 0.822] / 0.783 [0.767, 0.796] / 0.840 [0.827, 0.853]; (b) 0.845 [0.834, 0.855] / 0.821 [0.808, 0.832] / 0.890 [0.881, 0.900]; (c) 0.796 [0.782, 0.809] / 0.767 [0.752, 0.781] / 0.834 [0.821, 0.846] (same order of columns).

Paired bootstrap of the AUC difference on the same videos (`scripts/m25_paired.py`, `reports/data/m25_paired.json`; test-sample noise only):

| Set | Effort - LayerNorm | DevFD - LayerNorm | DevFD - Effort |
|---|---|---|---|
| (a) test_seen | -0.017 [-0.021, -0.013] | +0.032 [+0.026, +0.040] | +0.050 [+0.042, +0.058] |
| (b) hold-out | -0.024 [-0.028, -0.020] | +0.027 [+0.022, +0.033] | +0.051 [+0.044, +0.058] |
| (c) balanced | -0.019 [-0.023, -0.014] | +0.034 [+0.027, +0.042] | +0.053 [+0.044, +0.062] |

Footnote, not a comparison (different machine, training budget and test subsets): the Mac's Run C (LayerNorm-only, 2,000 steps x 8 clips = 4x more training clips, m19) reports 0.887 on its full test_seen (6,953), 0.942 on the hold-out (5,341) and 0.885 on its balanced 3,000 subsample. The ASUS LayerNorm-only run is 0.02-0.03 lower on those three sets, which is the direction one expects from 4x fewer training clips, but nothing here isolates that.

## 5. Plain reading (all PRELIMINARY)
1. **The ordering DevFD > LayerNorm-only > Effort is the same on all four sets and in validation**, and every paired difference is far outside the test-sample noise: DevFD +0.03 AUC over LayerNorm-only, Effort -0.02 below it. Test-sample CIs, however, cover only which videos were drawn; they say nothing about training noise.
2. **What is inside the noise or cannot be settled by this run:** (i) **seed-to-seed variation was not measured** (one seed per variant); Effort vs LayerNorm-only (0.017-0.024 AUC) is small enough that I would not trust its sign without more seeds; the DevFD gain (0.03-0.05) is bigger but also unreplicated; (ii) **the learning rate is untuned and shared**: 1e-4 is the Effort paper's order of magnitude for a different parameterisation and is likely too low for rank-1 SVD residual factors (Effort's training loss, 0.51, is the highest of the three, i.e. it under-fits), while DevFD's LoRAs are the paper's 1e-4; a different lr could reorder the methods; (iii) **capacity is confounded with method**: DevFD trains 1.48M parameters, LayerNorm-only 40k and Effort 74k, so "DevFD wins" may just be "more adaptable parameters win at 1,000 steps"; this run cannot tell; (iv) 1,000 steps of 4 clips is short: DevFD's validation was still rising (0.893 to 0.898) at the end, the others had flattened under the cosine schedule.
3. **The hold-out (Mora) scores higher than the seen test set for all three variants** (0.93 / 0.91 / 0.96 vs 0.87 / 0.85 / 0.90), as in the Mac's Run C; Mora is an easy hold-out relative to the seen mix, so these numbers do not show better generalisation to unseen generators, only that the ordering is the same on the unseen generator.
4. **The metadata-only classifier reaches 0.998-1.000 on every set** (duration; see m19), so all these AUCs sit far below what file metadata alone can do; none of the models is close to that, and nothing here tests whether any variant relies on duration-related cues.
5. **Speed is not comparable between runs** because the GPU mode differed (section 3); use the fast-mode figures and VRAM for cost.

## 6. Limits and what was not done
Single seed; untuned, shared learning rates (and the Effort lr is probably too low); 1,000 steps; the validation subset is 1,000 clips; the evaluation uses 3,000-clip random subsets of test_seen; metadata-only AUCs from the same file metadata that the r2 re-encode leaves (duration); no robustness, open-world or face-domain evaluation (not requested); the LayerNorm-only GPU monitor trace is missing; the LayerNorm evaluation was interrupted once by the end of the session and resumed from its cached logits (set (a) was cached; (b), (c) were recomputed), which does not change results. The earlier m20 findings (DevFD identification caveat, no tuned hyperparameters, continual-learning method used jointly, the paper's gradient-orthogonality term not implemented) apply unchanged. `scripts/m25_speed.py` writes `reports/data/m25_speed.json`.

## 7. Files
`configs/train/m25_ablation.yaml`, `scripts/m25_chain.ps1`, `scripts/train_with_retries.ps1`, `scripts/eval_m25.py`, `scripts/m25_speed.py`, `scripts/m25_paired.py`, `scripts/lan_fetch.py`, `scripts/lan_poll.ps1`; `reports/data/lan_transfer_done.txt`, `lan_transfer_progress.txt`, `m25_data_check.txt`, `m25_eval_m25_{ln,effort,devfd}.json`, `m25_speed.json`, `m25_paired.json`. Not in git: `C:\dfd-data\r2_subset\runs\m25_*` (logs, checkpoints, cached logits), `C:\dfd-data\scratch\bench\m25\`.
