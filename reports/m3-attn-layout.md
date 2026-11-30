# M3: contiguous-layout attention for CLIP ViT-B/16 (open_clip 3.3.0)

Date: 2026-10-18. Machine: MacBook (Apple M5, 32 GB, MPS, torch 2.14.1), on AC power, lid open. **Benchmark numbers are PRELIMINARY and use SYNTHETIC input.** No change to the training objective or to any PEFT choice.

## 1. What was built
- `src/dfd/models/clip_backbone.py`:
  - `build_visual(contiguous_attn=True)` builds `ViT-B-16-quickgelu` with `pretrained="openai"` (open_clip 3.3.0, weights 598,516,980 B, cached under `$DFD_DATA_ROOT/scratch/hf_cache`).
  - `patch_attention()` replaces all 12 `nn.MultiheadAttention(batch_first=True)` modules with `ContiguousMHA`.
  - `set_layernorm_trainable()` freezes everything except the LayerNorm parameters.
- `ContiguousMHA` reuses the original `in_proj_weight`, `in_proj_bias` and `out_proj` tensors, so the state_dict keys are unchanged and the weights are shared. It computes one contiguous QKV GEMM on (N, L, D), reshapes to (3, N, H, L, 64), calls `F.scaled_dot_product_attention` and applies `out_proj`. It is mathematically the same function as MHA self-attention without dropout or mask (the vision tower uses neither). It refuses masks, cross-attention, dropout and bias_k.
- Background, from the ASUS (`reports/a2-fp16-diagnosis.md`, section 4): outside PyTorch's fused eval fast path, MHA hands `linear` a transposed tensor, and the QKV projection then ran as 197 small batched GEMMs on CUDA.

## 2. Equivalence tests (`tests/test_clip_backbone.py`, MEASURED)
Stock and patched models were both put in train mode, so stock takes the non-fast MHA path, and both use the same fp32 weights. Random input is `randn(8,3,224,224)` with seed 0. Real input is 8 frames of a GenVidBench ModelScope clip (`ms-001c5b92-….mp4`, 256x256, 16 frames, indices 0,2,4,6,9,11,13,15, bicubic resize to 224, CLIP mean/std), stored at `$DFD_DATA_ROOT/scratch/test_fixtures/frames8.npy`.

| Check | CPU | MPS | Tolerance |
|---|---|---|---|
| image embedding max abs diff, random | 1.144e-05 (max abs value 7.374) | 0.0 | 1e-4 |
| image embedding max abs diff, real frames | 6.437e-06 (max abs value 7.427) | 0.0 | 1e-4 |
| head logits `Linear(512,2)` max abs diff, random / real | 7.67e-07 / 1.09e-06 | 0.0 / 0.0 | 1e-4 |
| LayerNorm gradients (52 tensors = 26 LNs x weight, bias), worst relative L2 error | 6.58e-05 | 0.0 | 1e-3 |
| state_dict keys identical | yes | yes | |

Why these tolerances: fp32 unit roundoff is 6e-8. A 768-long dot product accumulates about sqrt(768) x 6e-8 ≈ 2e-6 relative error per GEMM in a different summation order, and 12 residual blocks with LayerNorm can amplify that by one to two orders of magnitude. 1e-4 absolute on O(1 to 10) embeddings is about 1e-5 relative, 10x above the measured CPU value. Gradients pass back through all 12 blocks and are small, so a relative 1e-3 bound is used.

On MPS the outputs are bit-identical. That is consistent with MPS's stock MHA path (`need_weights=False`) also ending in `scaled_dot_product_attention` with the same GEMM (INFERRED; not traced). Full test run: `pytest tests`: 12 passed at 12:10 (includes `tests/test_degrade.py`).

## 3. MPS benchmark, before / after (SYNTHETIC, PRELIMINARY)
Script: `scripts/bench_mps_attn.py`. Protocol of `reports/m2-mps-train-bench.md`: each configuration runs in a fresh process, 3 warm-up steps and 20 timed steps, median, with `torch.mps.synchronize()` around each step. Two full sweeps (A, B) of 24 configurations x 2 variants, 48 runs, 0 failures, 0 warnings captured. A 22 s pytest run overlapped the first few sweep-A forward rows; A and B agree within 2% everywhere. Raw results: `$DFD_DATA_ROOT/scratch/bench/m3_attn.json`.

Training step (LN + head trainable, 40,962 params; AdamW; 8 frames per clip):

| grad ckpt | clips (images) | stock s/step A / B | contiguous s/step A / B | images/s stock -> contiguous | speed-up | activation memory stock -> contiguous (MiB, current after fwd) |
|---|---|---|---|---|---|---|
| off | 1 (8) | 0.2627 / 0.2603 | 0.2585 / 0.2577 | 30.4-30.7 -> 30.9-31.0 | 1.013x | 1,744 -> 1,629 |
| off | 2 (16) | 0.5402 / 0.5365 | 0.5315 / 0.5298 | 29.6-29.8 -> 30.1-30.2 | 1.015x | 3,155 -> 2,924 |
| off | 4 (32) | 1.0890 / 1.0706 | 1.0867 / 1.0590 | 29.4-29.9 -> 29.4-30.2 | 1.006x | 5,965 -> 5,515 |
| off | 8 (64) | 2.1497 / 2.1232 | 2.1960 / 2.1270 | 29.8-30.1 -> 29.1-30.1 | 0.988x | 11,595 -> 10,695 |
| on | 1 (8) | 0.3450 / 0.3444 | 0.3464 / 0.3405 | 23.2 -> 23.1-23.5 | 1.004x | 403 -> 403 |
| on | 2 (16) | 0.7150 / 0.7128 | 0.7167 / 0.7047 | 22.4 -> 22.3-22.7 | 1.005x | 473 -> 473 |
| on | 4 (32) | 1.4338 / 1.4322 | 1.4133 / 1.4123 | 22.3 -> 22.6-22.7 | 1.014x | 611 -> 611 |
| on | 8 (64) | 2.8108 / 2.8148 | 2.8350 / 2.8339 | 22.7-22.8 -> 22.6 | 0.992x | 889 -> 889 |

Forward only (eval, `no_grad`; stock uses PyTorch's fused fast path here):

| images | stock s A / B (img/s) | contiguous s A / B (img/s) | speed-up |
|---|---|---|---|
| 8 | 0.1048 / 0.1039 (76.4 / 77.0) | 0.0991 / 0.0987 (80.7 / 81.1) | 1.055x |
| 16 | 0.2098 / 0.2085 (76.3 / 76.7) | 0.1970 / 0.1965 (81.2 / 81.4) | 1.063x |
| 32 | 0.4231 / 0.4195 (75.6 / 76.3) | 0.3956 / 0.3950 (80.9 / 81.0) | 1.066x |
| 64 | 0.8122 / 0.8108 (78.8 / 78.9) | 0.7902 / 0.7895 (81.0 / 81.1) | 1.027x |

The stock training rows reproduce m2 within 1% (m2: 30.7 / 29.7 / 29.6 / 29.9 img/s without checkpointing).

## 4. Reading
- **On MPS the layout fix does not change training speed** (-1.2% to +1.5%, within the A/B spread) and gives +3 to 7% in forward-only inference. Without checkpointing it saves 6 to 8% of activation memory (900 MiB at 8 clips); with checkpointing it saves none. The large effect the ASUS measured (1 clip fp32 training 0.501 -> 0.295 s, 1.7x, a2 section 4) is a CUDA effect; on MPS the stock path already produces bit-identical results, so it is evidently not doing the slow batched QKV GEMM (INFERRED).
- Recommendation (a ruling for you, nothing locked changed): use `build_visual(contiguous_attn=True)` on both machines. It is exactly equivalent on MPS, equivalent to 1e-5 on CPU, keeps checkpoint compatibility, saves memory on MPS, and is expected to give the ASUS its measured 1.7x at 1 clip (to be re-measured on the ASUS with this module rather than the a2 scratch script).
- Not covered: CUDA/ASUS numbers with this exact module, fp16/autocast on MPS (fp32 only on MPS, per the project rules file), sustained multi-hour throughput.
