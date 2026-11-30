# M1: MacBook tooling + MPS forward-only benchmark

Date: 2026-10-16. Machine: MacBook (MPS). No datasets or model weights were downloaded.

## 1. Installs
Homebrew 7.0.9. Measured disk use of the brew installs: +403 MB on the data volume (df before/after).

| Tool | Version | Source |
|---|---|---|
| Python | 3.11.17 | `brew install python@3.11` (`/opt/homebrew/bin/python3.11`) |
| ffmpeg / ffprobe | 9.0.2 (formula 9.0.2_1) | brew |
| 7zz | 7-Zip 26.04 (arm64, 2026-10-05) | brew `sevenzip` |
| 7z / 7za | p7zip 7-Zip [64] 17.05 (formula 17.06) | brew `p7zip` |
| unar / lsar | v1.10.7 (formula 1.10.8_7) | brew `unar` |

**Virtualenv:** `/Users/nipunjoisa/.venvs/dfd-v2` (Python 3.11.17), outside the repo. 831 MB after the installs below.

| Package | Version |
|---|---|
| torch | 2.14.1 (default macOS arm64 wheel, MPS built in) |
| torchvision | 0.29.1 |
| open_clip_torch | 3.3.0 (pulled in timm 1.0.30, safetensors 0.8.0) |
| huggingface_hub | 2.2.0 |
| numpy | 2.4.6 |

**CLIP library choice:** `reports/a1-env-gpu.md` does not exist and no doc or config names a CLIP library (grep for open_clip/transformers in docs/, configs/, src/ found nothing). I installed **open_clip_torch** as a working default. This is **UNRESOLVED**: the ASUS must install the same library, and `transformers` was not installed. Pin it in `pyproject.toml` once ruled on.

**`~/.zprofile`** did not exist; I created it with two entries: `eval "$(/opt/homebrew/bin/brew shellenv)"` (Homebrew was not on PATH in login shells, see m0) and `export DFD_DATA_ROOT="/Users/nipunjoisa/dfd-data"`, which matches `configs/paths.yaml`. Checked in a clean login shell (`env -i HOME=$HOME zsh -l`): `DFD_DATA_ROOT=/Users/nipunjoisa/dfd-data`, the folder lists the 8 data-root subfolders, and brew, ffmpeg, 7zz and python3.11 all resolve under `/opt/homebrew/bin`.

## 2. Hardware, disk, sleep
| Item | Measured |
|---|---|
| Chip | Apple M5, 10 cores (4 Super + 6 Efficiency); Mac17,2 MacBook Pro |
| RAM | 32 GB (34,359,738,368 bytes) |
| Data volume free | 864 GiB available of 926 GiB (`df -h /Users/nipunjoisa/dfd-data`, `/System/Volumes/Data`, after all installs) |

Matches m0 and the corrected the project rules file (base M5, 32 GB).

**Sleep (`pmset -g`):** `sleep 1` (system sleep after **1 minute** idle) on **both AC and battery**; displaysleep 2 min on battery and 10 min on AC; standby 1, hibernatemode 3, powernap 1, networkoversleep 0. During this session sleep was only held off by app assertions (the Claude app, and powerd while the display is on). The machine ran on battery (40%, discharging).

**Verdict: yes, sleep can interrupt long downloads.** Once the display sleeps or the app releases its assertion, the system sleeps within about a minute, and closing the lid sleeps it regardless. I changed no system settings. Suggestions:
- Wrap long jobs: `caffeinate -i -s <command>` (`-s` only applies on AC power), or `caffeinate -dimsu -w <pid>` to keep an already running job's process awake.
- Run long downloads on AC power with the lid open.
- Optional, only if you approve: `sudo pmset -c sleep 0` to stop idle sleep while on AC.

## 3. Archive tools
I made tiny test archives (one text file and 4 KiB of random bytes) in the session scratchpad.

| Test | 7zz 26.04 | unar 1.10.7 | lsar 1.10.7 |
|---|---|---|---|
| .7z extract | exit 0, byte-identical (cmp) | exit 0, byte-identical | lists `7-Zip` + 3 entries |
| .tar extract | exit 0, byte-identical | exit 0, byte-identical | lists `Tar`; each entry appears twice (likely the macOS bsdtar xattr/AppleDouble headers from the `@` provenance attribute; harmless) |
| RAR5 support | `7zz i` lists `Rar5` (sig `52 61 72 21 1A 07 01 00`) as format codec | binary contains the RAR5 handler symbols (`RAR5DictionarySize`, `RAR5CRC32`, ...) | same library as unar |

p7zip `7z` 17.05 also lists Rar5 and passes `7z t test.7z`, but its core dates from 2017.

**Recommendation for .rar: `7zz` (sevenzip 26.04).** It is the current upstream 7-Zip, it handles RAR5 including multi-volume `.partN.rar`/`.r00` sets, and it has the same CLI (`x`, `t`, `l`) as for .7z. Use `unar`/`lsar` as a fallback and second opinion. Avoid p7zip because it is outdated. Not tested: an actual RAR5 extraction (no RAR file available, and creating one needs proprietary `rar`).

## 4. PyTorch / MPS
`torch.backends.mps.is_built() = True`, `torch.backends.mps.is_available() = True`; `torch.ones(3, device='mps') * 2` returned `tensor([2., 2., 2.])`.

## 5. Forward-only benchmark: PRELIMINARY
Script: `scripts/bench_mps_forward.py`. It runs the CLIP ViT-B/16 image tower (`open_clip.create_model('ViT-B-16', pretrained=None).visual`, 86.2M params, weights resident 333 MiB) in fp32 on MPS under `torch.no_grad()`, with synthetic `randn` 224x224 input and **random weights**. Throughput does not depend on weight values, so I downloaded no weights. Each batch size gets 3 warm-up iterations and 10 timed iterations, with `torch.mps.synchronize()` around the timing. The run used `caffeinate -i`, on battery power. I ran it twice; run 2 is shown, and run 1 was within 0.4 img/s on every row.

| Batch | images/s | ms/batch | peak allocated MiB | driver allocated MiB |
|---|---|---|---|---|
| 8 | 83.0 | 96.4 | 393 | 1403 |
| 16 | 83.6 | 191.4 | 454 | 1463 |
| 32 | 84.3 | 379.8 | 574 | 1473 |
| 64 | 87.4 | 732.0 | 814 | 1389 |

- "Peak allocated" is the maximum of `torch.mps.current_allocated_memory()`, sampled by a forward hook on every module. It includes the 333 MiB of weights. It estimates the activation high-water mark; it is not a peak reported by the allocator (MPS has no such API). "Driver allocated" is `torch.mps.driver_allocated_memory()` (Metal driver total, including the cache pool) at the end of each batch size.
- Throughput is almost flat with batch size (83 to 87 img/s), so the GPU is already saturated at batch 8. At 8 frames per video that is about 10.4 to 10.9 videos/s for the forward pass alone, excluding decode and preprocessing. Not measured on AC power, where results may differ.

**ffmpeg 8-frame decode timing: SKIPPED.** No video file exists locally (searched `/Users/nipunjoisa` for mp4/mov/webm/mkv/avi/m4v, skipping Library, .venvs and .Trash). No downloads were allowed in this task.

## Mismatches
None with the project rules file (chip and RAM match). Disk: 864 GiB (≈ 928 GB) free of 926 GiB (≈ 994 GB) total, consistent with the "900 GB" stated in the project rules file and the m0 note.

## Could not determine
- Which CLIP library the ASUS will use (no a1 report yet). open_clip_torch is installed here provisionally.
- Real RAR5 extraction and ffmpeg decode speed: no sample files.
