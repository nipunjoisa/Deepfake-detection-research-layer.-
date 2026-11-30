# A0: ASUS environment baseline

Date: 2026-10-14. Machine: ASUS laptop (Windows). Read-only checks; nothing was installed.

| Item | Measured |
|---|---|
| OS | Windows 11 Home Single Language 10.0.26200 (build 26200), 64-bit |
| CPU | AMD Ryzen 7 3750H, 4 cores / 8 logical |
| RAM | 15.7 GB |
| GPU | NVIDIA GeForce GTX 1660 Ti with Max-Q Design (plus AMD Radeon RX Vega 10 integrated) |
| VRAM | 6144 MiB (nvidia-smi) |
| NVIDIA driver | 555.97 |
| CUDA | 12.5 is the driver-supported CUDA version (nvidia-smi). `nvcc` is NOT on PATH, so no CUDA toolkit was found. |
| ffmpeg / ffprobe | installed, `C:\ffmpeg\bin`, ffmpeg 7.1.1 (gyan.dev essentials build) |
| git | installed, 2.54.0.windows.1 |

## Disk
Only one drive exists.

| Drive | Label | Size | Free |
|---|---|---|---|
| C: | OS | 475.7 GB | 172.8 GB |

## Python
- Default `python`: 3.11.5 (Anaconda, `C:\Users\nipun\anaconda3`).
- `py` launcher also lists CPython 3.14.6 (uv-managed, under `AppData\Roaming\uv\python`).
- `WindowsApps\python.exe` / `python3.exe` are the Microsoft Store stubs.
- Conda envs present: `deepfake`, `deepfake-v2`, `prison_mgmt`, `research-env`.

## PyTorch
PyTorch is NOT installed in the default Python, nor in `deepfake`, `deepfake-v2` or `research-env` (`ModuleNotFoundError: torch`). `prison_mgmt` and the uv 3.14.6 interpreter were not checked. `torch.cuda.is_available()` could therefore not be evaluated; it is not "False", it is untested.

## Network reachability (HEAD requests, no redirects followed)
| Host | Result |
|---|---|
| github.com | HTTP 200 |
| huggingface.co | HTTP 200 |
| drive.google.com | HTTP 302 (redirect, reachable) |

## MISMATCH with the project rules file
- the project rules file says the ASUS has "~150 GB disk". Measured: 475.7 GB total, 172.8 GB free on C:. Free space is what matters for planning, and it is about 23 GB above the stated figure. the project rules file should probably be amended to state free space rather than total.

## Could not determine
- Whether a CUDA-enabled PyTorch build will work with driver 555.97 / CUDA 12.5 (needs an install, which was out of scope).
