# M2: open_clip pin + MPS LayerNorm-only training-step benchmark

Date: 2026-10-16. Machine: MacBook (Apple M5, 32 GB, MPS). **All numbers are PRELIMINARY and use SYNTHETIC random 224x224 tensors.** Nothing here changes a LOCKED decision.

## 1. Library pin
- `pyproject.toml`: `dependencies = ["torch", "open_clip_torch==3.3.0"]`. torch is deliberately unpinned (ASUS `2.6.0+cu124`, Mac `2.14.1`). README has one line saying why.
- Mac venv `~/.venvs/dfd-v2`: torch 2.14.1, open_clip_torch 3.3.0, timm 1.0.30 (unchanged since m1).

## 2. Setup (mirrors the fp32 rows of `scripts/bench_asus.py gpu`)
- Model: `open_clip.create_model_and_transforms("ViT-B-16-quickgelu", pretrained="openai")`, vision tower only. Weights `open_clip_model.safetensors` **598,516,980 bytes** (size stated before download and matched exactly), cached in `$DFD_DATA_ROOT/scratch/hf_cache` (not in git).
- Trainable: every LayerNorm + `Linear(512, 2)` = **40,962** parameters (same count as ASUS). Logits are averaged over the 8 frames per clip, then cross-entropy and AdamW (lr 1e-4). fp32 throughout.
- 1, 2, 4 and 8 clips (8 to 64 images per step), with and without `set_grad_checkpointing`. Each configuration runs in a fresh process with 3 warm-up steps and 20 timed steps, and the median is reported. Two full sweeps (A and B).
- Memory: "current after fwd" is the max of `torch.mps.current_allocated_memory()` sampled right after the loss (saved activations held; weights included). After the optimizer step it falls back to 338 to 371 MiB. "driver" is the max of `torch.mps.driver_allocated_memory()` (Metal total incl. allocator cache). `torch.mps.recommended_max_memory()` = 25,559 MiB.
- Conditions: on **battery** (no AC available during the run), under `caffeinate -i -s`. AC numbers may differ.
- Script: kept outside the repo (task allowed only pyproject, README and this report to be committed): `/private/tmp/claude-501/-Users-nipunjoisa-projects/c9c6955d-a68c-43c5-ba48-4e5dc073181f/scratchpad/bench_mps_train.py`. It can be added to `scripts/` on request.

## 3. Results (SYNTHETIC / PRELIMINARY)
| grad ckpt | clips | images/step | s/step A median (min-max) | s/step B median (min-max) | images/s A / B | current after fwd MiB | driver max MiB |
|---|---|---|---|---|---|---|---|
| off | 1 | 8 | 0.261 (0.261-0.261) | 0.262 (0.261-0.280) | 30.7 / 30.5 | 1,744 | 2,435 |
| off | 2 | 16 | 0.538 (0.538-0.544) | 0.543 (0.539-0.592) | 29.7 / 29.5 | 3,155 | 3,505 |
| off | 4 | 32 | 1.081 (1.079-1.117) | 1.081 (1.075-1.087) | 29.6 / 29.6 | 5,965 | 6,573 |
| off | 8 | 64 | 2.141 (2.139-2.242) | 2.148 (2.137-2.177) | 29.9 / 29.8 | 11,595 | 12,699 |
| on | 1 | 8 | 0.351 (0.350-0.353) | 0.358 (0.350-0.368) | 22.8 / 22.4 | 403 | 1,411 |
| on | 2 | 16 | 0.716 (0.712-0.729) | 0.719 (0.718-0.729) | 22.3 / 22.3 | 473 | 1,457 |
| on | 4 | 32 | 1.432 (1.431-1.445) | 1.451 (1.441-1.462) | 22.3 / 22.1 | 611 | 2,477 |
| on | 8 | 64 | 2.826 (2.824-2.847) | 2.875 (2.828-2.974) | 22.6 / 22.3 | 889 | 3,483 |

- **No failures**, so the "stop at first failure" rule never fired. Loss was finite in all 16 runs.
- **No unsupported-op warnings and no CPU fallbacks.** No Python warnings were captured, and stderr held only the HF unauthenticated-request notice. `PYTORCH_ENABLE_MPS_FALLBACK` was unset, so an unsupported op would have raised an error, and none did.
- Throughput is flat in batch size (about 30 img/s without checkpointing, about 22.4 with it), so the GPU is saturated at 1 clip. Checkpointing costs 1.33x the step time and cuts activation memory 13x at 8 clips (11,595 to 889 MiB).
- Sweeps A and B agree within 2% on every row.

## 4. Mac vs ASUS (fp32 rows of `reports/a1-env-gpu.md`)
| config | ASUS s/step (img/s) | Mac s/step (img/s) | Mac speed-up |
|---|---|---|---|
| no ckpt, 1 clip | 0.54 (14.9) | 0.261 (30.7) | 2.1x |
| no ckpt, 2 clips | 1.11 (14.4) | 0.538 (29.7) | 2.1x |
| no ckpt, 4 clips | 1.55 standalone 1.48 (20.6 / 21.6) | 1.081 (29.6) | 1.4x |
| no ckpt, 8 clips | exceeds 6 GB VRAM | 2.141 (29.9), 11.6 GiB | fits only on Mac |
| ckpt, 1 clip | 0.77 (10.4) | 0.351 (22.8) | 2.2x |
| ckpt, 4 clips | 2.10 (15.3) | 1.432 (22.3) | 1.5x |
| ckpt, 8 clips | 11.82 in sweep / 3.4 standalone (5.4 / 18.7) | 2.826 (22.6) | 1.2x to 4.2x |
| ckpt, 16 clips | 7.20 (17.8) | not tested (outside the task's 1 to 8 range) | |

**Can the Mac train? Yes, on this synthetic evidence. It is at least as fast as the ASUS and has far more memory headroom.** Best Mac rate 30.7 img/s against the ASUS best of 20.6 (21.6 standalone), about 1.4 to 1.5x. 8 clips without checkpointing fits at 11.6 GiB current / 12.4 GiB driver, against the 25.0 GiB recommended max. Arithmetic, not measured: one pass over 1,135,960 images (141,995 videos x 8) would take about 10.3 h at 30.7 img/s, against about 15 h on the ASUS.

Caveats:
- The project plans the Mac as a base M4 and says not to size anything to the M5's extra headroom; this measures the M5 itself.
- MPS and CUDA are not bit-identical.
- CLAUDE.md assigns all backprop training to the ASUS, so using the Mac for training needs your ruling (machine split; not a lock change made here).
- Real-data throughput (decode, degradation, dataloader) was not measured on the Mac.
- The run was on battery power.

## 5. Could not determine
Performance on AC power. Whether sustained multi-hour training throttles (each run lasted about 1 minute). Bit-level agreement with the ASUS.
