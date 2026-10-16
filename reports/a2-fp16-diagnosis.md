# A2: why fp16 is 3-5x slower than fp32 on the GTX 1660 Ti (diagnosis)

Date: 2026-10-16. Machine: ASUS laptop (Windows 11), GTX 1660 Ti Max-Q, driver 555.97, `torch 2.6.0+cu124` in `C:\dfd-data\venvs\dfd`. No torch reinstall and no venv change; everything below is a measurement or a scratch-script experiment. Raw outputs are in `C:\dfd-data\scratch\bench\fp16_diag*.json` (not in git). Tags: MEASURED / INFERRED. Benchmark numbers are PRELIMINARY and, where a ViT is run, SYNTHETIC input.

## 0. Cleanup (MEASURED)
Deleted `C:\dfd-data\scratch\df40_hf` (1,446 files, 3.457 GB, the DF40 mirror probe files; authorised). Free space on C: went from 161.77 GB to 165.23 GB (3.46 GB freed).

## 1. Verdict
| Hypothesis | Verdict | Evidence |
|---|---|---|
| Thermal or power limit causes the fp16 slowness | **NOT the cause: CONFIRMED** | Section 2: during the fp16 loop the GPU runs at 1,830 MHz, 50 W of a 60 W limit, with no throttle reason active, and still delivers only 0.60 TFLOPS. During the fp32 loop it is power-capped (1,305-1,335 MHz, 58 W, "SW Power Cap" active) and delivers 3.72 TFLOPS |
| The GPU hardware cannot do fp16 faster | **NOT supported by the evidence** (not proven either way) | fp16 matmul reaches 0.3-0.6 TFLOPS at every size, a small fraction of what 1,536 cores at 1.83 GHz should give (INFERRED peak: fp32 about 5.6 TFLOPS at that clock, and NVIDIA's spec gives this chip a 2:1 fp16:fp32 rate, which I did not measure). A cuDNN fp16 convolution on the same device is not slower than fp32 (0.72 vs 0.83 ms, section 3) |
| A library path problem: the fp16 GEMM (matrix multiply) kernels that cuBLAS selects on this GPU are very slow | **LIKELY, root cause UNKNOWN** | All fp16 GEMM shapes, aligned or not, with cuBLAS or through cuDNN's 1x1 convolution (which lands on the same GEMM), give the same 0.57 TFLOPS; `cudnn.benchmark` has no effect; `preferred_blas_library` is documented as unsupported on Windows, so the cuBLASLt route could not be tested. Which component (the cuBLAS bundled in this wheel, the driver, or the GPU itself) is responsible is **UNKNOWN** |
| A separate software inefficiency in the model code | **CONFIRMED** (explains part of the training/autocast gap, not the GEMM gap) | Section 4: under fp16 autocast (and in training with frozen weights) open_clip's attention runs the QKV projection as 197 tiny batched GEMMs. A contiguous-layout attention makes fp16 autocast forward 2.5 times faster and removes about 40% of an fp32 training step at 1 clip |

## 2. Clocks, power state and throttle reasons (MEASURED, `nvidia-smi -q -d CLOCK,PERFORMANCE,POWER`)
| State | SM clock | Memory clock | Power draw | Limit | P-state | Throttle reasons |
|---|---|---|---|---|---|---|
| Idle | 300 MHz | 405 MHz | 10.2 W | 60 W | P8 | Idle: Active; all others Not Active |
| 30 s fp32 matmul loop (4096x4096) | 1,305-1,335 MHz | 6,000 MHz | 57.8-58.4 W | 60 W | P0 | **SW Power Cap: Active** (HW slowdown, thermal slowdown: Not Active); temperature 58-61 C |
| 30 s fp16 matmul loop (4096x4096) | 1,815-1,830 MHz | 6,000 MHz | 50.0-50.9 W | 60 W | P0 | none active; temperature 69-72 C |

Sustained loop throughput (5-second windows): fp32 3.67-3.81 TFLOPS (overall 3.72), about 93% of the INFERRED 4.0 TFLOPS peak at 1,305 MHz (1,536 cores x 2 x clock); fp16 0.60 TFLOPS in every window (overall 0.60). So the fp16 kernels run at higher clocks and lower power than fp32 yet do far less work: they are not compute-bound at the hardware's rate.
Observation that complicates the power picture: in the earlier GEMM-heavy ViT training runs (`reports/a1-env-gpu.md`) I saw "SW Power Cap" active at only about 37 W and 870-990 MHz. That is below the 60 W limit reported here, and I attributed it to Max-Q in that report without evidence. The cause of that lower cap is **UNKNOWN** (possibly a vendor or thermal management layer); it does not explain the fp16 gap because the fp16 loop above ran uncapped.

## 3. Matmul micro-benchmark (MEASURED, CUDA events, median of 50 after 10 warm-up calls)
`torch.backends.cudnn.benchmark` True and False gave the same matmul times within noise (it only affects convolutions), so the table lists the False run; both runs are in the JSON. TFLOPS = 2MKN / time.
| Shape (M x K @ K x N) | fp32 ms | fp32 TFLOPS | fp16 ms | fp16 TFLOPS | fp16 time / fp32 time |
|---|---|---|---|---|---|
| 512 x 512 x 512 | 0.109 | 2.47 | 0.522 | 0.51 | 4.8x |
| 1024 x 1024 x 1024 | 0.917 | 2.34 | 4.079 | 0.53 | 4.4x |
| 2048 x 2048 x 2048 | 5.90 | 2.91 | 32.38 | 0.53 | 5.5x |
| 4096 x 4096 x 4096 | 43.29 | 3.18 | 232.5 | 0.59 | 5.4x |
| CLIP qkv/proj, 1 image: 197 x 768 x 768 | 0.093 | 2.50 | 0.778 | 0.30 | 8.4x |
| CLIP MLP up, 1 image: 197 x 768 x 3072 | 0.327 | 2.84 | 2.056 | 0.45 | 6.3x |
| CLIP MLP down, 1 image: 197 x 3072 x 768 | 0.341 | 2.73 | 3.070 | 0.30 | 9.0x |
| CLIP qkv/proj, 8 images: 1576 x 768 x 768 | 0.552 | 3.37 | 3.606 | 0.52 | 6.5x |
| CLIP MLP up, 8 images: 1576 x 768 x 3072 | 2.584 | 2.88 | 13.30 | 0.56 | 5.1x |
| CLIP MLP down, 8 images: 1576 x 3072 x 768 | 2.657 | 2.80 | 13.64 | 0.55 | 5.1x |
| MLP up, 8 images padded to 1600 rows (multiple of 8) | 2.752 | 2.74 | 13.30 | 0.57 | 4.8x |
Other matmul-path checks (MEASURED): `allow_fp16_reduced_precision_reduction` True/False and `F.linear` all take 13.30 ms for the 8-image MLP-up shape; cuDNN's fp16 1x1 convolution formulation of the same GEMM takes 13.08 ms (0.57 TFLOPS) versus 2.46 ms in fp32 (3.0 TFLOPS); `torch.backends.cuda.preferred_blas_library('cublaslt')` produced the same fp16 time (13.2 ms) and PyTorch prints that the setting "is not supported on Windows", so no cuBLASLt comparison exists. Padding to a multiple of 8 does not help, so misalignment is not the cause.
Convolution, for contrast (MEASURED): the patch-embedding convolution on 8 images takes 0.83 ms in fp32 and 0.73 ms in fp16 (cudnn.benchmark False; 0.85 and 0.72 with True), about 2.5 TFLOPS in both, so fp16 is not slow on cuDNN's direct convolution path.

## 4. Attention and the full ViT-B/16 (MEASURED)
Scaled dot-product attention, 8 images x 12 heads x 197 tokens x 64 dims, forward only (median ms): fp32 0.666 (default), 0.659 (efficient), 1.096 (math); fp16 1.612 (default), 1.544 (efficient), 1.323 (math). So fp16 attention is also slower (2.4 times with the default/efficient kernels), and `bmm` of the attention shapes is about 5 times slower in fp16 (0.28 vs 1.50 ms for QK^T).

Full vision tower, forward only (`torch.no_grad`), 8 images, three repeats, clocks 1,800-1,815 MHz and 52-57 W during the runs with no throttle reason:
| Variant | ms (3 repeats) | vs fp32 |
|---|---|---|
| fp32 (uses PyTorch's fused eval fast path) | 146, 155, 160 | 1.0x |
| fp16 autocast, as shipped | 1,286, 1,291, 1,291 | **8.3x slower** |
| fp16 autocast, attention patched to a contiguous layout | 512, 513, 515 | 3.3x slower |
| fp16 weights (`.half()`, fused fast path) | 508, 509, 513 | 3.3x slower |
At 32 images the same forward pass takes 687-693 ms in fp32 (one repeat read 2,708 ms, a transient disturbance of the kind noted in A1), 2,418-2,437 ms under autocast (3.5x) and 1,963-1,979 ms in pure half (2.9x). **So fp16 is slower in the forward pass alone, not only in the backward pass.**

Where the extra autocast time goes (MEASURED, profiler, 8 images): under autocast `aten::bmm` takes 890 ms in 12 calls on shapes `[197, 8, 768] @ [197, 768, 2304]`, i.e. the QKV projection executed as 197 tiny batched GEMMs with the weight expanded across the sequence. Cause (INFERRED from the shapes and PyTorch's code path): `nn.MultiheadAttention` outside its eval fast path passes a transposed (non-contiguous) tensor to `linear`, which then becomes a batched matmul. The fp32 eval pass avoids it through the fused fast path (`_native_multi_head_attention`, 12 calls), which is disabled under autocast and when weights need gradients.

Experiment (scratch script only, `FastMHA` = same math, contiguous layout, `F.scaled_dot_product_attention`; fp32 outputs identical, max difference 0.0; fp16 autocast outputs differ from the fp32 reference by 1.45e-2 versus 2.07e-2 for the original path): training step, LN + head trainable, synthetic input:
| Step | original attention | contiguous attention | speed-up | fp16 still slower than fp32 by |
|---|---|---|---|---|
| 1 clip (8 images), fp32 | 0.501 s | 0.295 s | 1.7x | |
| 1 clip, fp16 autocast | 2.605 s | 1.061 s | 2.5x | 3.6x |
| 4 clips (32 images), fp32 | 1.524 s | 1.356 s | 1.1x | |
| 4 clips, fp16 autocast | 4.990 s | 4.133 s | 1.2x | 3.0x |
Reading: the layout inefficiency is real and worth fixing for fp32 training too (27 img/s at 1 clip instead of 16 img/s), but it does not remove the fp16 deficit, which stays at 3.0-3.6x because the underlying GEMMs run at about 0.55 TFLOPS. (The same script printed an inconsistent 640 ms for fp32 forward-only; the separate repeat above, 146-160 ms, matches four earlier independent measurements, so the 640 ms reading is treated as a transient disturbance and not used.)

## 5. Power plan and GPU settings (read-only, MEASURED)
- AC power: `PowerLineStatus=Online`, battery 100% and `BatteryStatus=2` (on AC). The laptop was on AC for every measurement above.
- Power plan: High Performance is active; Balanced, Power saver and "ASUS Recommended" also exist. Processor min/max state 100% on AC; maximum processor state is 100%.
- GPU: driver model WDDM; display not driven by the dGPU (`Display Mode/Active: Disabled`, the desktop runs on the integrated GPU); compute mode Default; power limit 60 W enforced and default; max SM clock 2,100 MHz; no application clocks set.
- Software that could manage performance but cannot be read from the command line: Armoury Crate Service, ASUS Optimization, ROG Live Service and NVIDIA Container/Display services are running, plus NVIDIA Share. Windows per-app GPU preferences are set only for games (VALORANT, Minecraft runtimes) and the ASUS framework; none for Python. The NVIDIA Control Panel's power management mode and Armoury Crate's operating mode (Silent/Performance/Turbo) are **not readable** from here, so whether they cap clocks is UNKNOWN. I changed nothing.
- About 1,014 MiB of VRAM is held by other software before any model loads (A1), which is a memory limit, not a speed limit.

## 6. Options (not done)
1. **Use fp32 on this GPU** (what A1 found fastest). Combine with the contiguous-layout attention above for training, which is a code change in our own model wrapper, not an environment change. Needs your decision.
2. **A different torch wheel could carry a different cuBLAS and might change the fp16 GEMM speed. This is an untested option only**, and I do not know that it would help. Candidates and sizes (header requests, not downloaded): `torch 2.5.1+cu121` 2.45 GB; `torch 2.6.0+cu126` 2.50 GB; `torch 2.6.0+cu118` 2.73 GB. The installed 2.6.0+cu124 bundles `cublas64_12.dll` (96 MB) and `cublasLt64_12.dll` (451 MB). A quick test would be the 4096x4096 fp16 matmul in a throwaway venv, about 2.5 GB of download.
3. Since fp16 does save memory (batch 8 without checkpointing fits in fp16 and not in fp32), fp16 could still be useful for memory, but not for speed here.

## 7. Could not determine
- Which component makes cuBLAS fp16 GEMM slow on this GPU (library version, driver 555.97, or the chip), because `preferred_blas_library` is unsupported on Windows and no second PyTorch build was installed.
- Why the SW power cap appeared at about 37 W in earlier ViT runs when the reported limit is 60 W, and whether Armoury Crate or the NVIDIA Control Panel influences it.
- The cause of the occasional slow steps and the fp32 checkpointing batch-8 anomaly noted in A1.
