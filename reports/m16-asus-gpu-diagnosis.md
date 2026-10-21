# m16 — ASUS GPU slow-mode diagnosis, endurance run, FF++ originals (Part A)

Machine: ASUS laptop, GTX 1660 Ti Max-Q (6 GB), Windows 11, torch 2.6.0+cu124, fp32, venv `C:\dfd-data\venvs\dfd`. AC power throughout.
Dates: 2026-10-21 18:30 to 2026-10-22 01:06 (about 6.6 h of runs). Stand-in slice LocalV1 (`configs/train/smoke_local.yaml`), batch 4 clips x 8 frames = 32 images/step unless stated.
Whether the laptop was on a stand was not something I could check from software; I did not ask. Ambient temperature was not measured.

## 1. Summary

* **Part A done.** 124 FF++ c23 originals inventoried, r1 pixel master built, frozen-CLIP embeddings stored in `data/ff_originals_r1_embeddings.npz` (0.98 MB, committed).
* **The slow mode is a temperature-triggered power step-down with hysteresis.** In all 5 runs the GPU switched fast -> slow when its temperature reached **80 C** (median 80 C in every condition, range 77–81) and slow -> fast when it had cooled to **73–74 C**. In slow mode power is about 36 W against about 56 W in fast mode and steps take about 3.8x longer (6.1 vs 23.5 img/s), **but the sampled SM clock is the same in both modes (median 1140 MHz, memory clock 6000 MHz)**; see section 3 and the MISMATCH in section 7. NVML only ever reported **SW power cap** (and idle); it never reported HW slowdown, SW thermal or HW thermal. So the driver-visible reason is "power cap", the trigger tracks GPU temperature. Which component imposes the lower power budget (driver, firmware, embedded controller, ASUS fan/power profile) I could not determine without admin access.
* **No condition fixed it.** Sustained throughput is decided by whether a run keeps re-entering fast mode (about 5-minute oscillation) or gets stuck in slow mode. Across the 5 runs: 2 oscillated (c2, c3), 3 stuck in slow mode (c1 after minute 14, c4 after about minute 5, c5 after about minute 9). Slow-mode temperature in the stuck runs sat at a median of 75–76 C and almost never reached 73 C; in the oscillating runs it did.
* **Windows "Best performance" did not demonstrably help.** c2 (power mode on) averaged 13.1 img/s, but the same mode in the Part C run (c5) got stuck at 5.9 img/s, and c3 (power mode off, pauses on) oscillated like c2. One run per condition cannot separate a power-mode effect from run-to-run variation; my reading is that the variation dominates.
* **Plan ASUS training for about 6 img/s sustained** (worst case seen, 3 of 5 runs), not the 23 img/s of the first minutes. Best sustained seen: 13.1 img/s (c2).
* **Part C: kill-and-resume is exact.** 65 re-run steps after the resume reproduced the pre-kill losses bit for bit (max abs diff 0.0, tolerance 1e-5), with identical sample ids, seeds and degradations.

## 2. Part A — FF++ originals for the DF40 pairing check

Script: `scripts/ff_originals_embed.py`. Outputs: `reports/data/ff_originals_inventory.csv` (124 rows), `reports/data/ff_originals_determinism.json`, `data/ff_originals_r1_embeddings.npz`, r1 pixel master under `C:\dfd-data\pixels\FFppOriginals\r1\` (not in git).

| Fact (measured) | Value |
|---|---|
| Local FF++ c23 originals found | 150 |
| DF40 `faceswap_ff.json` real ids (all splits) | 859 |
| Intersection (the set processed) | 124 |
| Resolutions | 640x480: 34, 1280x720: 37, 1920x1080: 16, 854x480: 13, 656x480: 9, 600x480: 8, others: 7 |
| Embedding file | `data/ff_originals_r1_embeddings.npz`, 0.98 MB, 124 float16 arrays `[8,512]` keyed by video id (e.g. `"071"`) plus `__meta__` JSON (frame indices, timestamps, recipe, model, torch version) |
| Embedding definition | frozen OpenAI CLIP ViT-B/16 vision tower via `dfd.models.build_backbone()` (contiguous attention), fp32, eval, no_grad; 512-d projection output, **not** L2-normalised; input = r1 pixels /255, CLIP mean/std |

Determinism, 10 seeded-random videos run twice (`ff_originals_determinism.json`):

| Check | Result |
|---|---|
| Re-sampled pixels identical | yes |
| PNG round trip identical | yes |
| Embedding rerun, same batch composition | bitwise equal (max diff 0.0) |
| Batch of 1 vs batch of 4 video, fp32 | max abs diff 1.0e-5 |
| fp16 storage error vs fp32 | max abs 1.9e-3 (embedding abs max 6.38) |
| CPU vs CUDA (3 videos) | max abs diff 8.4e-6, min cosine 0.99999988 |

Follow-up check against the **stored fp16 file** (run interactively, not saved as a file): a rerun with the same batch composition (4 videos per batch) differs in 0 of 49,152 entries. A rerun with a different batch composition differs in a small fraction of fp16 entries: batch of 1 video: 1.648 % of entries, max diff 9.8e-4; batch of 12 videos: 0.104 %, max diff 2.4e-4. So the stored file is reproducible only with the same batch shape; across batch shapes it agrees to about 1e-3 in absolute value, which is far below the differences a DF40 matching would use. The embeddings are `stored_fp16_equals_rerun_cast_to_fp16 = false` in the JSON for exactly this reason (the rerun used another batch composition).

## 3. Part B — the five conditions

Method. The existing trainer (`dfd.train.train`) on the stand-in slice, fp32, 4 clips/step (condition 4: 2), no checkpointing, no eval, `train.max_seconds=3600` per condition. A monitor (`scripts/gpu_monitor.ps1`) logged every 10 s: SM and memory clock, power, GPU temperature, utilisation, P-state, all throttle-reason flags, power limit, CPU utilisation, and the ACPI thermal-zone temperature. Before each run the script waited up to 10 minutes for the GPU to fall to 55 C; it never did (idle GPU temperature stayed at 60-62 C), so each run started from about 60 C after a full 10-minute cooldown. Runs: `scripts/run_condition.ps1`, `scripts/m16_chain.ps1`; analysis `scripts/m16_analyze.py` -> `reports/data/m16_conditions.json`, `reports/data/m16_transitions.json`.

Definitions. A step is **slow** when its img/s is below 50 % of that run's 90th-percentile img/s (the fast reference was 23.5–25.6 img/s). "Fraction in slow mode" is the share of *compute time* spent in slow steps (pauses excluded). "Sustained" is total images / wall time of the hour, pauses included. Mean/median img/s are per-step means over steps (compute time only). Power is the mean over monitor samples with GPU utilisation > 0 (the run, not the idle cooldown).

| # | Condition | Steps in 60 min | Slow-mode share of compute time | Mean img/s (per step) | Median img/s | **Sustained img/s (wall)** | Mean power (W) | Max GPU temp (C) | Throttle reasons seen |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Baseline (High Performance plan, "Best power efficiency" overlay) | 801 | 91.3 % | 10.7 | 6.1 | **7.1** | 37.4 | 80 | SW power cap only (+ idle) |
| 2 | Windows power mode "Best performance" | 1472 | 53.2 % | 19.1 | 23.0 | **13.1** | 44.8 | 81 | SW power cap only (+ idle) |
| 3 | Duty cycle: 20 s sleep every 100 steps (13 pauses) | 1320 | 57.1 % | 18.7 | 22.9 | **11.7** | 44.0 | 81 | SW power cap only (+ idle) |
| 4 | Lower load: 2 clips/step (16 images/step) | 1605 | 95.9 % | 9.5 | 7.0 | **7.1** | 37.0 | 80 | SW power cap only (+ idle) |
| 5 | Locked clocks (`nvidia-smi -lgc`) | not run | | | | | | | needs admin; this session is not admin |
| (C) | Part C endurance, condition 2 settings, 90 min, with kill/resume | 998 unique | 94.9 % | 8.9 | 6.0 | **5.9** | 36.4 | 81 | SW power cap only (+ idle) |

Throttle-reason hex values seen in every run: `0x0` (none), `0x1` (idle), `0x4` (SW power cap). Samples with SW power cap active: 157 (c1), 243 (c2), 231 (c3), 228 (c4), 238 (c5) of roughly 355 busy samples each. HW slowdown, SW thermal, HW thermal and HW power brake were Not Active in every sample of every run. GPU power limit reads 60 W; the enforced limit and fan speed read N/A on this laptop.

Transitions (`m16_transitions.json`, power >= 45 W = fast mode):

| Run | fast -> slow events | GPU temp just before (min / median / max) | slow -> fast events | GPU temp just before (min / median / max) | Slow-mode GPU temp after minute 15 (median / share of samples <= 73 C) |
|---|---|---|---|---|---|
| c1 baseline | 5 | 80 / 80 / 80 | 4 | 73 / 73 / 74 | 75 / 1 % |
| c2 best perf. | 31 | 79 / 80 / 81 | 31 | 72 / 73 / 74 | 74 / 24 % |
| c3 duty cycle | 25 | 77 / 80 / 81 | 24 | 73 / 74 / 80 | 74 / 7 % |
| c4 batch 2 | 2 | 80 / 80 / 80 | 1 | 73 / 73 / 73 | 76 / 0 % |
| c5 endurance | 5 | 79 / 80 / 81 | 4 | 73 / 74 / 75 | 75 / 0 % |

Other facts: CPU utilisation was 17 % in slow mode and 24–26 % in the faster runs, so it is not CPU-bound. The ACPI thermal-zone sensor read about 78 C in slow mode and about 90 C in fast mode, peaking at 97.9 C (c1, c2) and 99.9 C (c3). I do not know which component that sensor belongs to (`\_tz.thrm`).

Fast vs slow mode, monitor samples with GPU utilisation > 50 % (10 s samples; fast = power >= 45 W):

| Run | Fast: samples / mean power / SM clock mean, median, max (MHz) | Slow: samples / mean power / SM clock mean, median, max (MHz) | Utilisation fast / slow |
|---|---|---|---|
| c1 | 30 / 56.2 W / 1146, 1140, 1695 | 315 / 35.7 W / 1098, 1140, 1140 | 97 % / 95 % |
| c2 | 162 / 56.3 W / 1119, 1133, 1755 | 183 / 35.4 W / 1100, 1140, 1305 | 97 % / 95 % |
| c3 | 133 / 56.1 W / 1117, 1125, 1545 | 189 / 36.0 W / 1107, 1140, 1800 | 98 % / 94 % |
| c5 | 24 / 56.5 W / 1129, 1140, 1230 | 490 / 35.6 W / 1075, 1140, 1245 | 97 % / 95 % |

Memory clock is 6000 MHz in both. So the 3.8x throughput loss is **not visible as a lower SM clock** in nvidia-smi: the GPU reports the same clock and "busy" utilisation while drawing 20 W less and doing a quarter of the work. A 10 s sampling interval could miss short clock dips (the minimum column shows brief 300–360 MHz samples, which are the idle gaps at start/stop of the run). I have not measured what the GPU does inside a slow-mode step (no per-kernel profile was taken), so the mechanism (for example clock modulation not reported through the SM clock field, or a hidden duty-cycle) is undetermined.

![time series](figures/m16_conditions_timeseries.png)

### Condition 2, ASUS mode (skipped part)
The ASUS performance/Turbo mode could not be set: the ACPI WMI class `AsusAtkWmi_WMNB` returns "Access denied" for a non-admin user. I did not install or call Armoury Crate. Condition 2 therefore tested the Windows power mode only. It was set with `powercfg /overlaysetactive ded574b5-45a0-4f42-8737-46345c09c238` (Best performance); the original AC overlay was `961cc777-2547-4f9d-8174-7d86181b8a7a` (Best power efficiency) and was restored after c2 and after Part C (checked: both times the registry value reads back `961cc777-...`; active plan stayed High Performance throughout). No other setting was changed.

### Condition 5 (skipped)
`nvidia-smi -lgc` is refused without administrator rights. Nothing was locked and so nothing needed unlocking.

## 4. Conclusions (stated as measured, with what is and is not established)

1. **Which condition gives the best sustained img/s?** Condition 2 (Windows Best performance): 13.1 img/s over its hour, 11.7 for condition 3, 7.1 for the baseline and for batch 2. **Caveat: one 60-minute run per condition, and the endurance run in the condition-2 settings gave 5.9 img/s.** Condition 2 and 3 differ from 1, 4, 5 mainly in whether the run kept escaping slow mode, and that happened in 2 of 5 runs regardless of setting. I therefore do not claim that Best performance or duty-cycling helps. Batch 2 does not help: slow-mode img/s was 7.0 (vs 6.1 at 4 clips), i.e. about the same throughput, and it stayed in slow mode for 96 % of the compute time.
2. **Cause: thermal trigger, enforced as a power cap, not a vendor "hard" thermal slowdown.** Evidence: (a) 31 of 31 fast -> slow transitions in c2 occurred at 77–81 C with a median of 80 C, similarly in all other runs; (b) returns to fast mode came at 72–74 C; (c) the power drops from about 56 W to 36 W while the reported SM clock does not change, labelled SW power cap by NVML while every thermal flag stayed clear; (d) the stuck runs hover at 75–76 C in slow mode, just above the return point. Not established: which component applies the lower budget (NVIDIA driver, ASUS firmware / embedded controller, a shared CPU+GPU thermal budget). The ACPI zone, which reaches 90–100 C during fast phases and sits at about 78 C in slow phases, suggests a platform-level (shared heat pipe or CPU-side) limit, but that is inference from correlation, not a measurement of cause. A pure NVIDIA power-limit explanation is not supported (the 60 W limit is not reached: fast mode draws 55–58 W).
3. **Not a CPU, data, batch-size or fp32 effect:** CPU use is 17 % in slow mode, data wait is negligible (logged per step), batch 2 does not change the picture.
4. **Plan for ASUS training:** size jobs for about 6 img/s sustained (about 0.19 steps/s at 4 clips x 8 frames); treat 13 img/s as the best case, 23 img/s as a burst of 2–3 minutes. Use batch 4, fp32, the contiguous-attention backbone, checkpoint every 250 steps (resume is exact), and keep the Windows power mode at Best performance only if you want to; it is harmless but not shown to help. Duty cycling does not pay: c3 lost 4.3 minutes to pauses and was not better than c2.

## 5. Part C — endurance

Settings: condition 2 (Best performance overlay set, then restored), batch 4, `ckpt_every=250`, no eval. Phase 1 ran 44.4 min (steps 1–565) and was hard-killed with `taskkill /T /F` at 00:19:19, between checkpoints. Phase 2 started at 00:19:30 with `--resume auto`, which loaded `last.pt` = step 500, and ran 45.0 min to step 998. Checkpoints written: 250, 500, 750 (`C:\dfd-data\runs\m16_c5_endurance\`, not in git). `scripts/m16_endurance.ps1`, `scripts/m16_continuity.py` -> `reports/data/m16_endurance.json`.

| Item | Result |
|---|---|
| Steps logged before the kill / re-run after the resume | 565 / 65 (steps 501–565 exist twice) |
| Max abs loss difference on the 65 re-run steps | **0.0** (tolerance 1e-5): all 65 bitwise equal |
| Same sample ids, seeds and degradations on re-run steps | yes |
| Unique steps completed in about 90 min | 998 |
| Sustained img/s | 5.9 (unique images / wall time, including the 1.2 min kill and restart gap); 6.3 counting the re-run steps as work done |
| Mean / median per-step img/s | 8.9 / 6.0 |
| Time in fast mode | 5.1 % of compute time (fast bursts at 0–9 min, 45–46 min, 68 min) |
| GPU max temp / mean power | 81 C / 36.4 W |

The endurance run therefore reproduced the stuck-slow pattern and did **not** show the 13 img/s of c2. The training loss in the plot is noisy (4 clips per step); I did not evaluate it and draw no conclusion from it.

![endurance](figures/m16_endurance.png)

## 6. What a human could try (not done by me)

* Raise airflow and lower the starting temperature: cooling pad or a raised rear on a stand, clear the intake and exhaust vents, run with the lid open. The data say the return to fast mode happens at 73–74 C and the stuck runs hover at 75–76 C, so a few degrees of extra cooling is the most direct lever.
* Armoury Crate / BIOS: set the fan profile to Turbo or Performance (fan speed reads N/A to me, so I cannot say what the current curve is); check whether a "GPU power / Dynamic Boost" or "MUX/dGPU" option exists; update BIOS and the NVIDIA driver. Not tested: needs admin and a vendor UI.
* With admin rights: `nvidia-smi -lgc <min>,<max>` (condition 5, not run) and compare sustained img/s against the 6–7 img/s of the stuck runs. Since the reported SM clock is the same in fast and slow mode, locking it may not remove the slowdown; whether a lower, stable clock keeps the GPU under the 80 C trigger and so avoids slow mode is unknown.
* Repeat each condition at least 3 times, and in a different order, before concluding that any setting works; this report's order was c1, c2, c3, c4, c5 on one evening.

## 7. Mismatches, limits and things I could not determine

* **MISMATCH with the earlier notes (m13, a1):** they described slow mode as "SM clock drops to about 1.0–1.14 GHz at 35–38 W" versus "about 1.8 GHz at 50–58 W" in fast mode. Measured here (4 runs, 10 s sampling): fast-mode SM clock median 1125–1140 MHz (mean 1117–1146, occasional samples to 1.5–1.8 GHz), slow-mode median 1140 MHz, mean 1075–1107. The 36 W vs 56 W power difference and the 75 C vs 80 C temperatures match; the "clock drops" part does not. Also: slow mode is triggered at 80 C (not 75 C) and its plateau is 74–76 C.
* One run per condition, a single evening, ambient temperature and stand use not recorded: the condition ranking is not statistically supported.
* Which component sets the lower power budget is undetermined. Fan speed and the ASUS WMI mode were not readable. The ACPI thermal-zone value is of unknown origin.
* The idle GPU stayed at 60-62 C, so the "cool to 55 C" target was never reached; every run started from a similar warm state after the 10-minute cap.
* Part A: the pairing check itself (matching against DF40) is not done here; the file is the input for it.

## 8. Files

* Code: `src/dfd/train/train.py` (new options `train.max_seconds`, `train.pause_every`, `train.pause_s`, per-step `t`), `scripts/gpu_monitor.ps1`, `scripts/run_condition.ps1`, `scripts/m16_chain.ps1`, `scripts/m16_endurance.ps1`, `scripts/m16_analyze.py`, `scripts/m16_continuity.py`, `scripts/m16_plot_endurance.py`, `scripts/ff_originals_embed.py`.
* Data: `reports/data/m16_conditions.json`, `reports/data/m16_transitions.json`, `reports/data/m16_endurance.json`, `reports/data/ff_originals_inventory.csv`, `reports/data/ff_originals_determinism.json`, `data/ff_originals_r1_embeddings.npz`.
* Figures: `reports/figures/m16_conditions_timeseries.png`, `reports/figures/m16_endurance.png`.
* Raw logs (not in git): `C:\dfd-data\scratch\bench\m16\*_gpu.csv`, `C:\dfd-data\runs\m16_*`.
* Installed this task: matplotlib 3.11.2 (+ contourpy, cycler, fonttools, kiwisolver, pyparsing; download size not measured) into the project venv. No torch wheel was touched.
* Merge note: all m16 measurements were taken with 	rain.py as of commit a87f2c3 (before the P20 harness changes from the Mac). On pushing, my 3 new options (max_seconds, pause_every/pause_s, per-step 	) were re-applied on top of the P20 	rain.py (merged by hand, 4 conflict hunks); 	ests/test_train.py and 	ests/test_harness_p20.py pass (14 passed). The per-step compute path is unchanged, but the merged file itself was not re-run for an hour.
* The P20 code imports scikit-learn (dfd.train.metadata_ref), which is not listed in pyproject.toml and was not installed in the ASUS venv; I installed scikit-learn 1.9.1 (+ scipy, joblib, threadpoolctl, cloudpickle, narwhals) to run the tests. Someone should add it to the dependencies.
