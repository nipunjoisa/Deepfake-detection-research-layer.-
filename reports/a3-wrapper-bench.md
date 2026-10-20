# A3: contiguous-attention wrapper on the ASUS (CUDA): tests and training-step re-benchmark

Date: 2026-10-20. Machine: ASUS laptop (Windows 11), GTX 1660 Ti Max-Q (6,144 MiB, 1,013.7 MiB already used by the desktop before any model loads), `torch 2.6.0+cu124`, `open_clip_torch 3.3.0`, venv `C:\dfd-data\venvs\dfd`. Wrapper: `src/dfd/models/clip_backbone.py` (written on the MacBook, see `reports/m3-attn-layout.md`). **All timings are PRELIMINARY and use SYNTHETIC random 224x224 input.** No LOCKED decision is touched: the wrapper changes how attention is computed, not the function (LayerNorm-only PEFT, 224x224, 8 frames per clip all unchanged).

## 1. Wrapper tests on this machine (MEASURED)
Two edits to `tests/test_clip_backbone.py` so it runs here: `cuda` is added to the device list, and the real-frame fixture path now follows the data root (`<data_root>/scratch/test_fixtures/frames8.npy`) instead of a Mac path. The fixture on this machine is 8 real frames of a Celeb-DF clip (`id13_0007.mp4`, from the throwaway cache of A1), not the GenVidBench clip used on the Mac. `pytest tests/test_clip_backbone.py`: **7 passed**, 65.6 s. Stock and wrapped models both in train mode, fp32, same weights:
| Check | CPU | CUDA | Tolerance |
|---|---|---|---|
| image embedding max abs diff, random input (max abs value 7.374) | 6.676e-06 | 1.001e-05 | 1e-4 |
| image embedding max abs diff, real frames (max abs value 5.810) | 1.907e-06 | 4.292e-06 | 1e-4 |
| head logits (`Linear(512,2)`) max abs diff, random | 3.427e-07 | 5.364e-07 | 1e-4 |
| head logits max abs diff, real frames | 3.129e-07 | 8.941e-07 | 1e-4 |
| LayerNorm gradients, worst relative error over 52 tensors (26 LayerNorms x weight, bias) | 2.982e-05 | 2.406e-05 | 1e-3 |
| state_dict keys identical to stock | yes | yes | |
Full `pytest tests`: 23 passed, **3 failed**, all in `tests/test_sampler.py` with `ModuleNotFoundError: No module named 'av'` (PyAV is not installed in this venv; installing it is outside this task and was not done). The failures are unrelated to the wrapper.

## 2. Training-step benchmark, before / after (fp32, SYNTHETIC / PRELIMINARY)
Protocol of A1, unchanged: LayerNorm + `Linear(512,2)` trainable (40,962 parameters, identical for both variants), AdamW, 8 frames per clip so images per step = 8 x clips, each configuration in a **fresh process**, 3 warm-up steps and 20 timed steps (1 + 5 when a step takes over 4 s), median. fp32 only. "Device used" includes the 1,013.7 MiB baseline. `scripts/bench_asus.py` now builds the model through `dfd.models.clip_backbone` with `--attn stock|contiguous`; the stock variant builds the same network as before.
Runs: stock = A1 sweep A, A1 sweep B and a same-session stock sweep today (3 sweeps) plus 3 standalone re-runs; wrapper = 2 sweeps (A, B) plus 5 standalone re-runs. **Disturbed runs happen at random in both variants** (a few steps or the whole median inflates 2 to 7 times, as already seen in A1/A2) and only ever inflate times, so the table uses the lowest median among all runs of each variant as the undisturbed estimate and lists every run's median in brackets.

| grad ckpt | clips (images) | stock best median s [all runs] | wrapper best median s [all runs] | stock img/s | wrapper img/s | speed-up | stock peak alloc / device used MiB | wrapper peak alloc / device used MiB |
|---|---|---|---|---|---|---|---|---|
| off | 1 (8) | 0.537 [0.54, 0.54, 0.55] | **0.301** [0.30, 0.32] | 14.9 | **26.6** | 1.79x | 1193 / 2358 | 1192 / 2366 |
| off | 2 (16) | 1.111 [1.11, 1.12, 1.17] | **0.611** [0.61, 0.62] | 14.4 | **26.2** | 1.82x | 2042 / 3186 | 2039 / 3200 |
| off | 4 (32) | 1.554 [1.55, 1.60, 3.69] | **1.408** [1.41, 1.43] | 20.6 | **22.7** | 1.10x | 3743 / 4888 | 3736 / 4952 |
| off | 8 (64) | exceeds VRAM (reserved 7,296 MiB) | exceeds VRAM (reserved 7,380 MiB) | - | - | - | - | - |
| on | 1 (8) | 0.772 [0.77, 0.79, 0.82] | **0.431** [0.43, 0.45] | 10.4 | **18.6** | 1.79x | 531 / 1640 | 531 / 1646 |
| on | 2 (16) | 1.604 [1.60, 1.61, 1.68] | **0.768** [0.77, 0.78, 0.82, 3.00] | 10.0 | **20.8** | 2.09x | 716 / 1826 | 716 / 1818 |
| on | 4 (32) | 2.096 [2.10, 2.10, 2.15, 7.72] | **1.869** [1.87, 1.89, 1.91, 6.92] | 15.3 | **17.1** | 1.12x | 1087 / 2210 | 1086 / 2194 |
| on | 8 (64) | 11.824 [11.82, 11.84, 11.89] | **3.220** [3.22, 3.27] | 5.4 | **19.9** | 3.67x | 1826 / 2986 | 1826 / 2950 |
| on | 16 (128) | 7.201 [7.20, 7.20, 7.28, 25.41] | 7.279 [7.28, 7.58, 18.85] | 17.8 | 17.6 | 0.99x | 3308 / 4534 | 3308 / 4460 |

Reading (all PRELIMINARY):
- **At 1 to 2 clips the wrapper is about 1.8 to 2.1 times faster**, with or without checkpointing; the largest effect is at small batches. It matches the scratch-script experiment in A2 (1 clip: 0.501 to 0.295 s; module: 0.537 to 0.301 s).
- At 4 clips the gain shrinks to about 1.1 times, and at 16 clips with checkpointing there is none (7.28 vs 7.20 s, equal within the noise).
- **The fp32 checkpointing batch-8 anomaly noted in A1 (11.8 s, reproduced in every stock sweep) is gone with the wrapper: 3.2 s** (stock re-measured today at 11.9 s). The cause of that anomaly in the stock path remains undetermined; the wrapper simply does not show it.
- Peak allocated memory is unchanged (within 1%); device used differs by under 70 MiB in either direction (allocator noise), so on CUDA the wrapper does not save memory, unlike the 6 to 8% seen on the Mac without checkpointing.
- Best throughput measured is now 26.6 images/s (1 clip, no checkpointing) against 20.6 before. One pass over the 141,995 labelled GenVidBench videos at 8 frames (1,135,960 images) would take about 12 hours at 26.6 images/s (14 hours at 22.7 images/s, the best rate at the largest unchekpointed batch), against about 15 hours before. This is arithmetic from the synthetic benchmark, not a measurement, and excludes data loading.
- Disturbed medians seen this round: wrapper checkpointing batch 2 (sweep A 3.00 s), batch 4 (sweep B 6.92 s), batch 16 (one re-run 18.85 s); stock checkpointing batch 4 (one re-run 7.72 s) and batch 16 (same-session sweep 25.41 s). Their minimum-to-maximum spread inside the run is wide (for example 0.83 to 11.28 s); the cause is undetermined. The table's "best median" ignores them; the bracketed lists show them.

### Largest batch that fits in 6 GB with at least 0.5 GB margin
Margin test: device used at peak at most 6,144 - 512 = 5,632 MiB, counting the 1,013.7 MiB baseline. Same batch sizes as A1 (1, 2, 4, 8, 16).
- **Without gradient checkpointing: 4 clips (32 images)**: wrapper uses 4,952 MiB (margin 1,192 MiB), 1.41 s per step, 22.7 images/s. Stock was 4,888 MiB. 8 clips exceeds VRAM in both variants (reserved 7,380 MiB for the wrapper, 7,296 MiB for stock), and PyTorch/Windows then spills to system RAM instead of raising an error, so the sweep stops there.
- **With gradient checkpointing: 16 clips (128 images)**: wrapper uses 4,460 MiB (margin 1,684 MiB), 7.28 s per step, 17.6 images/s. 16 is the largest size tested, so the true limit is higher (not tested).
- The fastest configurations are the smallest ones (1 to 2 clips, no checkpointing, about 26 images/s), because larger batches cost more per image on this GPU (22.7 images/s at 4 clips). Batch size therefore matters for optimisation settings, not for throughput.

## 3. Could not determine
- Why disturbed runs occur (random, both variants), and why the stock path shows the checkpointing batch-8 anomaly.
- Whether the real-frame equivalence differs on GenVidBench frames (a Celeb-DF clip was used here).
- fp16 with the wrapper (not run; A2 showed fp16 stays 3.0 to 3.6 times slower than fp32 even after the layout fix).
- Anything beyond 16 clips, and real-data throughput.
