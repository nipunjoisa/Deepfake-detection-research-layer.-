# A1: ASUS CUDA environment, LayerNorm-only ViT-B/16 benchmark, degradation CPU test

Date: 2026-10-16. Machine: ASUS laptop (Windows 11), GTX 1660 Ti Max-Q. **All benchmark numbers are PRELIMINARY. The GPU numbers use SYNTHETIC random 224x224 tensors** (no real data, no loss meaning). Nothing here changes a LOCKED decision. Scripts: `scripts/bench_asus.py`, `src/dfd/data/degrade.py`, `tests/test_degrade.py`.

> **Update (A2, 2026-10-16):** 
eports/a2-fp16-diagnosis.md finds that the fp16 slowdown is not a power or thermal limit (fp16 ran unthrottled at 1,830 MHz), that fp16 GEMM runs at only about 0.55 TFLOPS (library path, root cause unknown), and that open_clip's attention runs the QKV projection as 197 tiny batched GEMMs outside the eval fast path, which inflates the training steps measured below (fp32 batch 1 would be 0.30 s instead of 0.50 s with a contiguous layout). The remark below that the GPU is 'power-capped by Max-Q' was my inference, not a measurement of the cause.

> **Update (A3, 2026-10-20):** 
eports/a3-wrapper-bench.md re-runs the fp32 rows below with the contiguous-attention wrapper (src/dfd/models/clip_backbone.py). Training steps are about 1.8 to 2.1 times faster at 1 to 2 clips (fp32, no checkpointing: 0.54 to 0.30 s at 1 clip, 14.9 to 26.6 images/s), about 1.1 times at 4 clips, equal at 16 clips with checkpointing; the batch-8 checkpointing anomaly disappears (11.8 to 3.2 s). Largest batch with a 0.5 GB margin is unchanged: 4 clips without checkpointing, 16 clips (the largest tested) with it. The fp32 numbers in this report are the stock open_clip attention path.

> **Update (2026-10-20): wrapper adopted as default on CUDA after tests.** dfd.models.build_backbone (contiguous attention) is now what scripts/bench_asus.py builds by default (--attn stock keeps plain open_clip for comparisons). PyAV v 18.1.0 (27.6 MB wheel; 19.x needs Python 3.12) was installed in the venv and added to pyproject.toml (v>=17). Full pytest tests: 26 passed, 0 failed (65 s for the wrapper tests plus the sampler tests). The fp32 benchmark rows below are the stock path; wrapper numbers are in 
eports/a3-wrapper-bench.md. Versions now: Python 3.11.5, torch 2.6.0+cu124, open_clip_torch 3.3.0, av 18.1.0, pytest 9.1.1.

## 1. Environment (MEASURED)
| Item | Value |
|---|---|
| Venv | `C:\dfd-data\venvs\dfd` (4.88 GB, under the data root, not in git), Python 3.11.5 from Anaconda |
| GPU / driver | NVIDIA GeForce GTX 1660 Ti with Max-Q Design, driver 555.97 (CUDA 12.5 capable), compute capability 7.5 |
| VRAM | 6,144 MiB total; **1,013.7 MiB already in use before any model is loaded** (display and desktop apps plus the CUDA context) |
| PyTorch wheel | `torch 2.6.0+cu124` (wheel 2.53 GB; CUDA runtime 12.4, cuDNN 9.1.0), `torchvision 0.21.0+cu124`. cu124 chosen because the driver's CUDA 12.5 is at least 12.4 |
| Model library | `open_clip_torch 3.3.0` (with `timm 1.0.30`). Chosen over `transformers` because it loads the exact OpenAI ViT-B/16 weights, exposes `model.visual` with its `ln_pre`, `ln_post` and per-block LayerNorms directly, and pulls fewer dependencies |
| Other packages | numpy 2.4.6, opencv-python-headless 4.11.0.86, pillow 12.3.0, pandas 3.0.6, pyarrow 26.0.0, pytest 9.1.1, huggingface_hub 2.2.0, safetensors 0.8.0, ftfy 6.3.1, regex 2026.9.29, PyYAML 6.0.3, tqdm 4.70.1; `dfd 0.1.0` installed editable (`pip install -e . --no-deps`). 44 packages in total |
| `torch.cuda.is_available()` | True; arch list includes sm_75 |
| bf16 | Not natively supported: `torch.cuda.is_bf16_supported()` returns True only through emulation; `including_emulation=False` returns False. Do not use bf16 |
| fp16 | Works numerically (loss finite in every run) but is **slow on this GPU**, see section 3 |
| Weights | OpenAI CLIP ViT-B/16 via open_clip (`ViT-B-16-quickgelu`, `pretrained='openai'`), `open_clip_model.safetensors` 598,516,980 bytes (includes the unused text tower); cached under `C:\dfd-data\scratch\hf_cache` (570.8 MiB) |
| OpenCV note | I pinned 4.11.0.86 after OpenCV 5.0.0.93 reported 1 frame for one Celeb-DF file. That turned out to be the file itself (ffprobe also says 1 frame), not OpenCV, so the pin is precautionary |

## 2. Model and trainable parameters (MEASURED)
Vision tower only (`model.visual`), all weights frozen except every `LayerNorm` (ln_pre, 12 blocks x 2, ln_post) and a new linear head `Linear(512, 2)` on the projected 512-d image embedding; the 8 frame logits are averaged per clip (a stand-in for the undecided temporal module).
| Count | Parameters |
|---|---|
| Full CLIP ViT-B/16 (both towers) | 149,620,737 |
| Vision tower | 86,192,640 |
| Trainable LayerNorm | 39,936 |
| Trainable head | 1,026 |
| **Trainable total** | **40,962** |
| Total of the trained model (vision tower + head) | 86,193,666 (trainable fraction 0.0475%) |
Optimiser AdamW lr 1e-4 on the trainable parameters only. Weights are kept in fp32 (345 MB) in all runs.

## 3. GPU benchmark (SYNTHETIC / PRELIMINARY)
Unit: a clip of 8 frames, images per step = 8 x batch. Each step: forward, cross-entropy, backward, AdamW. Timing after warm-up (3 steps; 1 when a step takes more than 4 s), median of 20 timed steps (5 when a step takes more than 4 s). "Device used" is total minus free VRAM at the last step, so it includes the 1,013.7 MiB baseline. Every configuration was run in a **fresh process**, in two complete sweeps (A and B). The fp16 rows are the autocast + GradScaler setup from the brief; the **fp32 rows were added because fp16 turned out slower** (see below).

| precision | grad ckpt | clips/step | images/step | sweep A s/step, median (min-max) | sweep B s/step, median (min-max) | images/s A / B | peak allocated MiB | peak reserved MiB | device used MiB | timed steps | A and B agree within 20% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16 | off | 1 | 8 | 2.63 (2.61-2.65) | 2.61 (2.61-2.64) | 3.0 / 3.1 | 997.2 | 1086.0 | 2129.7 | 20 | yes |
| fp16 | off | 2 | 16 | 3.44 (3.41-3.44) | 3.42 (3.41-3.43) | 4.7 / 4.7 | 1477.9 | 1624.0 | 2667.7 | 20 | yes |
| fp16 | off | 4 | 32 | 5.02 (5.01-5.02) | 5.02 (5.01-5.02) | 6.4 / 6.4 | 2448.6 | 2586.0 | 3629.7 | 5 | yes |
| fp16 | off | 8 | 64 | 8.17 (8.15-16.83) | 8.21 (8.16-8.26) | 7.8 / 7.8 | 4396.2 | 4564.0 | 5607.7 | 5 | yes |
| fp16 | off | 16 | 128 | exceeds VRAM (reserved 8,590 MiB, aborted) | same | - | - | 8590.0 | - | - | - |
| fp16 | on | 1 | 8 | 3.75 (3.75-3.79) | 3.75 (3.75-3.80) | 2.1 / 2.1 | 460.1 | 524.0 | 1567.7 | 5 | yes |
| fp16 | on | 2 | 16 | 4.79 (4.75-4.80) | 4.76 (4.75-4.79) | 3.3 / 3.4 | 564.4 | 638.0 | 1681.7 | 5 | yes |
| fp16 | on | 4 | 32 | 6.81 (6.76-6.83) | 6.82 (6.79-6.85) | 4.7 / 4.7 | 772.4 | 864.0 | 1907.7 | 5 | yes |
| fp16 | on | 8 | 64 | 10.90 (10.82-59.86) | 10.96 (10.83-55.79) | 5.9 / 5.8 | 1189.4 | 1280.0 | 2323.7 | 5 | yes |
| fp16 | on | 16 | 128 | 21.56 (21.36-78.69) | 21.59 (21.49-88.18) | 5.9 / 5.9 | 2022.8 | 2168.0 | 3211.7 | 5 | yes |
| fp32 | off | 1 | 8 | 0.54 (0.53-0.55) | 0.54 (0.54-0.55) | 14.9 / 14.8 | 1193.3 | 1316.0 | 2357.7 | 20 | yes |
| fp32 | off | 2 | 16 | 1.11 (1.09-1.13) | 1.12 (1.10-4.12) | 14.4 / 14.3 | 2042.2 | 2144.0 | 3185.7 | 20 | yes |
| fp32 | off | 4 | 32 | 3.69 (1.55-5.78) | 1.55 (1.52-1.57) | 8.7 / 20.6 | 3742.8 | 3846.0 | 4887.7 | 20 | **no** (sweep A disturbed; a standalone re-run gave 1.48, 21.6 img/s) |
| fp32 | off | 8 | 64 | exceeds VRAM (reserved 7,296 MiB, aborted) | same | - | - | 7296.0 | - | - | - |
| fp32 | on | 1 | 8 | 0.77 (0.76-0.78) | 0.79 (0.78-0.80) | 10.4 / 10.1 | 530.8 | 598.0 | 1639.7 | 20 | yes |
| fp32 | on | 2 | 16 | 1.61 (1.57-5.98) | 1.60 (1.56-5.96) | 10.0 / 10.0 | 715.8 | 784.0 | 1825.7 | 20 | yes |
| fp32 | on | 4 | 32 | 2.10 (2.05-2.14) | 2.10 (2.05-2.13) | 15.3 / 15.2 | 1087.0 | 1168.0 | 2209.7 | 20 | yes |
| fp32 | on | 8 | 64 | 11.82 (3.29-12.33) | 11.84 (3.31-12.29) | 5.4 / 5.4 | 1825.8 | 1944.0 | 2985.7 | 20 | yes (but anomalous, see below) |
| fp32 | on | 16 | 128 | 7.20 (7.11-7.29) | 7.20 (7.14-13.70) | 17.8 / 17.8 | 3308.1 | 3492.0 | 4533.7 | 5 | yes |

Findings (all PRELIMINARY):
- **fp16 AMP is 3 to 5 times slower than fp32 on this GPU**, at equal configuration: batch 1 without checkpointing 2.63 vs 0.54 s; batch 4 5.02 vs 1.55 s; batch 4 with checkpointing 6.81 vs 2.10 s; batch 16 with checkpointing 21.6 vs 7.2 s. A separate matmul test (4096x4096) gave 3.25 TFLOPS in fp32 and 0.60 TFLOPS in fp16; an 8-image forward pass took 0.154 s in fp32 and 1.28 s under fp16 autocast. The GTX 1660 Ti has no tensor cores and PyTorch's fp16 path is slow on it. `the project rules file` plans "mixed precision" for the ASUS; on this evidence that plan should be revisited (a ruling for you; nothing changed).
- Memory: fp16 saves activation memory (fp16 batch 8 without checkpointing fits at 4,396 MiB allocated; fp32 batch 8 exceeds VRAM) but costs speed. Gradient checkpointing cuts peak allocated memory 2.9 to 3.4 times (fp32 batch 4: 3,743 to 1,087 MiB) and costs about 1.4 times the step time (fp32 batch 4: 1.55 to 2.10 s).
- Over-subscription: configurations that exceed physical VRAM do not raise an out-of-memory error on this driver; they spill to system RAM and run very slowly (steps of 20 to 25 s), so the script aborts a configuration when peak reserved plus the 1,014 MiB baseline exceeds 6,144 MiB and records it as "exceeds VRAM".
- Anomaly, reproducible: fp32 with checkpointing at batch 8 runs 11.8 s per step in both sweeps (3.3 s minimum), but 3.4 s per step (18.7 img/s) when run alone twice; batch 4 (2.1 s) and batch 16 (7.2 s) are normal. Cause not determined. Some configurations also show isolated steps of 4 to 80 s (see the max column). The GPU is power-capped by Max-Q (about 37 W, SM clock 870 to 990 MHz of a 2,100 MHz maximum while loaded).
- Throughput ceiling: best measured rate is 20.6 images/s (fp32, no checkpointing, batch 4; 1.48 s standalone, 21.6 images/s). One pass over 141,995 videos at 8 frames (1,135,960 images) would take about 15 hours at 20.6 images/s, 21 hours at 15 images/s (arithmetic from the synthetic benchmark, not a measurement).

### Largest batch that fits in 6 GB with at least 0.5 GB margin
The margin test is device used at peak at most 6,144 - 512 = 5,632 MiB, counting the 1,014 MiB the desktop already holds.
- **With gradient checkpointing: 16 clips (128 images) fits**, 4,534 MiB used (margin 1,610 MiB), fp32 7.2 s per step, 17.8 images/s. 16 is the largest size I tested, so the true limit is higher.
- **Without checkpointing: fp32 fits 4 clips (32 images)**, 4,888 MiB used (margin 1,256 MiB), 1.55 s, 20.6 images/s; 8 clips exceeds VRAM. fp16 fits 8 clips (5,608 MiB used, margin 536 MiB), 8.2 s, 7.8 images/s, which is slower despite the larger batch.
- Closing desktop apps that hold the 1,014 MiB baseline would add that much room (not tested).

## 4. Degradation CPU test (PRELIMINARY)
Throwaway pixel cache (MEASURED): 200 Celeb-DF v2 videos (100 from Celeb-real, 100 from Celeb-synthesis, seeded random sample, 0 skipped), 8 uniformly spaced frames each, full frame resized to 224x224 uint8 RGB, 1,600 frames, 240.8 MB, in `C:\dfd-data\scratch\bench\` (not in git). During development one candidate file turned out to hold a single frame and the builder now skips such files.
`src/dfd/data/degrade.py`: per-clip seed (`make_seed(base_seed, epoch, index)`), parameters drawn once per clip from that seed, noise from a second stream of the same seed. Order: Gaussian blur (sigma 0.1 to 3.0), resize down-up (scale 0.25 to 0.9, random interpolation), Gaussian noise (sigma 1 to 25 on the 0-255 scale), JPEG (quality 30 to 95). These ranges are first-pass defaults, not a project ruling. `pytest tests` passes (5 tests, including that the same seed gives byte-identical output and parameters, and that different seeds differ).
Hardware: AMD Ryzen 7 3750H, 4 physical cores, **8 logical cores**. DataLoader batch 8 clips (64 frames), uint8 tensors, persistent workers, median of 3 passes after one warm-up pass, nothing else running.
| Setting | workers 0 clips/s (frames/s) | workers 2 | workers 4 |
|---|---|---|---|
| load only, no degradation | 1112.9 (8,903) | 1173.1 (9,385) | 1663.4 (13,307) |
| each op with probability 0.5 | 29.5 (236) | 58.3 (466) | 90.5 (724) |
| all four ops on every clip (worst case) | 15.3 (122) | 27.1 (217) | 46.2 (370) |
Single-process cost per 8-frame clip: blur 7.2 ms, resize 4.5 ms, noise 33.7 ms, JPEG 5.3 ms, all four 51.1 ms. Noise generation dominates and could be made cheaper (for example a smaller noise tensor or float16 noise).

**Verdict: no, the CPU does not starve the GPU.** The best GPU rate measured is 20.6 images/s; the worst-case degradation pipeline delivers 370 frames/s with 4 workers, about 18 times more, and even a single process (122 frames/s) is about 6 times more. With each op at probability 0.5, 4 workers give 724 frames/s, about 35 times the GPU. Caveats: the main training process also needs CPU time, and the factor would shrink to near 1 only on a GPU roughly 20 to 35 times faster than this one.

## 5. Method notes (what went wrong first)
- The first GPU sweep ran in one process and was stopped after more than an hour with output buffered. Later in-process sweeps also gave erratic, non-monotonic step times (for example 5.8 s for 16 images with checkpointing, 0.77 s for 8). The cause was that configurations which exceeded physical VRAM (fp16 batch 16 reserved 8.5 GB) left later runs in the same process slow. Every reported number therefore comes from one fresh process per configuration, in two full sweeps; the earlier interfered runs are kept only in scratch.
- At one point I ran a small matmul test while a sweep was still running, which disturbed that sweep; it was discarded, not used.
- A few residual outliers remain and are visible in the max column.

## 6. Could not determine
- Why fp32 with checkpointing at batch 8 is slow inside a sweep but not standalone.
- Whether cuBLAS or driver changes (another PyTorch wheel) would make fp16 faster on this GPU; not tested.
- Whether more than 16 clips fits (not tested).
- Real-data throughput (the GPU numbers are synthetic and exclude data loading).
