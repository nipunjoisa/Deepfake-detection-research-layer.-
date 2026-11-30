# Downloads on the MacBook (raw archives, not extracted)

Data root `$DFD_DATA_ROOT` = `/Users/nipunjoisa/dfd-data`; archives under `raw/<dataset>/` keep the HF repo paths. Nothing here is in git. Tool: `hf download` (huggingface_hub 2.2.0, hf-xet 1.7.0, unauthenticated) under `caffeinate -i -s`, resumable. Expected bytes and SHA-256 come from the HF API (`dataset_info(files_metadata=True)`, LFS `sha256`); repo `jian-0/GenVidBench` at revision `701cafb6f999d7ea0cbf3c354df6177311a4d824`, not gated, no licence tag.

Integrity method: local byte size and full-file SHA-256 (Python hashlib) against the HF values; archive test with **`lsar -t`** for .rar (decompresses each member and checks its CRC; a one-byte corruption test on a clone of ms.rar gave "13501 passed, 1 failed (Checksum failed!)", so the test is real); member count = non-directory entries from `7zz l -slt`, videos = `.mp4/.avi/.mov/.mkv/.webm/...` members excluding `._*`/`__MACOSX`. "Expected" counts are from `reports/genvidbench-pairs.md` (label files).

**MISMATCH with `reports/m1-env-tooling.md`:** m1 recommended 7zz for .rar. The GenVidBench .rar files are RAR5 with the **v6 compression method** (`Method = v6:m3:512K`, written by WinRAR 7.x); `7zz t` (7-Zip 26.04) reports `Unsupported Method` for every compressed member (ms 11,594, t2vz 2,453, vc2 198, pika 4,209; stored members pass) and exits 2. `lsar`/`unar` 1.10.7 decode them. Use unar for .rar extraction. RARLAB `rar` is disabled in Homebrew (fails Gatekeeper since 2026-09-01) and was not installed.

## Stage 1: GenVidBench Pair1 (2026-10-16)
Expected 74,028,504,676 bytes (5 files). Downloaded 16:13:22 to 19:29:47 IST, 11,784 s, mean 6.3 MB/s (first GiB 315 s at 3.4 MB/s while on battery; ~7 to 8 MB/s after switching to AC). No login, gate, quota or 429. Free disk after: 795.6 GiB.

| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | video members | expected | lsar -t | date |
|---|---|---|---|---|---|---|---|---|
| GenVidBench/Pair1/vript.rar | 49,190,751,379 | 49,190,751,379 | yes | `ccb448ddcbbf14dc…` | 20,131 | 20,131 | 20132 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair1/ms.rar | 2,750,170,191 | 2,750,170,191 | yes | `27359fa0ff7aa948…` | 13,501 | 13,501 | 13502 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair1/pika.rar | 8,376,651,610 | 8,376,651,610 | yes | `1e870f50a27f3e90…` | 13,501 | 13,501 | 13502 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair1/t2vz.rar | 5,269,180,979 | 5,269,180,979 | yes | `75f69fc11dbc14ed…` | 13,501 | 13,501 | 13502 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair1/vc2.rar | 8,441,750,517 | 8,441,750,517 | yes | `e9d68507e10c882e…` | 13,501 | 13,501 | 13502 passed, 0 failed. | 2026-10-16 |

Notes: every archive holds one top folder (`vript/`, `ms/`, `pika/`, `t2vz/`, `vc2/`) of `.mp4` only ("passed" counts include that folder entry). All counts match. `lsar -t` reports no CRC failure. **Correction (2026-10-18, reports/m4-genvidbench-inventory.md):** the 17 pika files the authors list as unreadable are 0-byte members (they pass the CRC test only because they are empty), and the 2 t2vz files are 398,504 B and 262 B. They are not "intact".

## Stage 2: GenVidBench Pair2 fakes (2026-10-16)
Expected 39,986,427,506 bytes (4 files). Downloaded 19:30:06 to 20:43:01 IST, 4,375 s, mean 9.1 MB/s (first GiB 435 s, 2.5 MB/s, because hf-xet writes in large chunks). No login, gate, quota or 429. Free disk after: 757.4 GiB.

| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | video members | expected | lsar -t | date |
|---|---|---|---|---|---|---|---|---|
| GenVidBench/Pair2/cogvideo.rar | 3,943,010,817 | 3,943,010,817 | yes | `9722942b72ebe99f…` | 13,853 | 13,853 | 13854 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/mora.rar | 5,592,101,933 | 5,592,101,933 | yes | `0a569053c13c4c97…` | 13,853 | 13,853 | 13854 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/musev.rar | 25,986,946,384 | 25,986,946,384 | yes | `ecae4ede3d8ed188…` | 13,369 | 13,369 | 13370 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/svd.rar | 4,464,368,372 | 4,464,368,372 | yes | `eb39d83c3cc291b1…` | 13,369 | 13,369 | 13370 passed, 0 failed. | 2026-10-16 |

Notes: one top folder each (`cogvideo/`, `mora/`, `musev/`, `svd/`), `.mp4` only. All counts match.

## Stage 3: GenVidBench Pair2 real, HD-VG-130M (in progress; status 2026-10-18 11:22 IST)
Expected 80,019,158,036 bytes (4 volumes).
- Attempt 1 (2026-10-16 21:33 to 22:29): failed after about 27 GB. `hf download` crashed: hf-xet could not resolve `us.aws.cdn.hf.co`, and it deleted its partial files. Cause measured then: the router's DNS (10.213.3.52) failed 10 of 30 lookups for that host; 8.8.8.8 answered 10 of 10.
- Attempt 2 (from 22:42, with retries, one file at a time): `.001`, `.002` and `.003` completed (23:19, 23:38, 23:57). `.004` reached 9,388,314,394 bytes by 00:50 on 2026-10-17, then stopped. The power log shows Clamshell Sleep on battery at 00:01 and 01:10 (lid closed, AC unplugged), a Thermal Emergency Sleep at 00:01, and a system restart at 20:50 on 2026-10-17.
- Attempt 3 (from 2026-10-18 11:17, nohup + `caffeinate -i -s`, retries with back-off): `hf download` does not resume the old partial; it started a new `.incomplete` from 0. The old 9.39 GB partial (`…6ab46bfb….790b32bc.incomplete`) is kept on disk, not deleted.
- DNS on 2026-10-18: 30 of 30 lookups succeeded for huggingface.co and for us.aws.cdn.hf.co (failure rate 0%). The Mac is on a different network (resolver 192.168.1.1). No DNS settings were changed (`networksetup -getdnsservers Wi-Fi`: none set).
- Tools and logs now live in `$DFD_DATA_ROOT/scratch/tools` and `scratch/logs`; the earlier session copies in `/tmp` were lost at the restart.

| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | video members | expected | 7z test | date |
|---|---|---|---|---|---|---|---|---|
| GenVidBench/Pair2/hd_vg_130m.7z.001 | 21,474,836,480 | 21,474,836,480 | yes | `fdbbb77a0d0146f6…` | (set) | 13,416 | after .004 | 2026-10-18 |
| GenVidBench/Pair2/hd_vg_130m.7z.002 | 21,474,836,480 | 21,474,836,480 | yes | `4cadb0dfde03b396…` | (set) | | after .004 | 2026-10-18 |
| GenVidBench/Pair2/hd_vg_130m.7z.003 | 21,474,836,480 | 21,474,836,480 | yes | `57392f14607cdee0…` | (set) | | after .004 | 2026-10-18 |
| GenVidBench/Pair2/hd_vg_130m.7z.004 | downloading | 15,594,648,596 | | | | | | |

Stages 4 (6.7m) and 5 (DF40 train) are queued after `.004` in the same runner; not started.

### Watchdog and resume check (2026-10-18 11:35 IST)
- **The old .004 partial was not adopted.** huggingface_hub 2.2.0 (`file_download.py`, `_download_to_tmp_and_move`) downloads every attempt into a fresh process-unique file `<etag>.<uuid8>.incomplete`, opened with `"wb"` (truncate), and hf-xet reconstructs the whole file into it. So no partial is ever resumed. The 9,388,314,394-byte partial is in the right folder with the same etag (`6ab46bfb…`); it was skipped by design, not because of a different directory, etag or deletion. Finishing it by hand with byte-range HTTP would mean plain HTTP (measured 0.7 MB/s on 2026-10-16), and an hf-xet partial is not guaranteed to be a contiguous prefix, so it is not trivial or safe. Skipped. The partial is kept on disk.
- Consequence: any restart (crash, sleep, or a watchdog kill) begins the current file from zero. Keep the Mac awake, on AC, with the lid open.
- `scripts/dl_watchdog.sh` runs under `nohup caffeinate -i -s` (PID 2335, started 11:30:40), with log `$DFD_DATA_ROOT/logs/dl_watchdog.log`, hf output in `logs/dl_watchdog_hf.log`, and verifications in `logs/dl_verified.tsv`. It adopted the running .004 download. It restarts after a stall (no disk or network growth for 10 min) or a sleep gap (more than 5 min, after DNS + HTTPS recover), verifies size + SHA-256 for each completed file and appends a row below, and exits when all 24 files are verified or on a stop condition.
- Queue (`logs/dl_queue.tsv`): hd_vg_130m.7z.004; OpenAI_Sora.zip, keling.zip, OpenSora_13800.tar.gz; then DF40 train/ by ascending size: mraa, facevid2vid, sadtalker, fomm, oneshot, tpsm, mcnet, hyperreenact, dagan, pirender, faceswap, facedancer, lia, e4s, wav2lip, inswap, fsgan, mobileswap, blendface, simswap. `cogvideo_mora_svd_ms_fix.tar` is not queued.
- `scripts/heavy_guard.sh`: run before each heavy step. It blocks until the Mac is on AC with the lid open and `pmset -g therm` shows no thermal or performance warning and no `CPU_Speed_Limit` below 100. On thermal pressure it pauses 600 s and logs to `logs/heavy_guard.log`. It sets `DFD_MAX_WORKERS=6`. Self-test at 11:32 logged "on battery: waiting for AC" (correct; the Mac was on battery).
- Rate at 11:33: 5.1 MB/s (10-minute window). .004: 4.36 of 15.59 GB, ETA about 12:10 IST.

## Watchdog verifications (size + SHA-256 only; archive tests and member counts are added separately)

| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | verified at |
|---|---|---|---|---|---|
| jian-0/GenVidBench/GenVidBench/Pair2/hd_vg_130m.7z.004 | 15594648596 | 15594648596 | yes | `6ab46bfb6d56f1ba…` | 2026-10-18 12:09:58 |
| jian-0/GenVidBench/GenVidBench/6.7m/OpenAI_Sora.zip | 490403474 | 490403474 | yes | `fe7f41af1d1354ec…` | 2026-10-18 12:12:06 |
| jian-0/GenVidBench/GenVidBench/6.7m/keling.zip | 1378908258 | 1378908258 | yes | `c596cc8f65752cb6…` | 2026-10-18 12:16:26 |
| jian-0/GenVidBench/GenVidBench/6.7m/OpenSora_13800.tar.gz | 3133786450 | 3133786450 | yes | `f895a99f46b55501…` | 2026-10-18 12:27:16 |
| ohjoonhee/DF40-Fake-Videos/train/mraa.zip | 117876586 | 117876586 | yes | `f1356df2c07e01b7…` | 2026-10-18 12:29:24 |
| ohjoonhee/DF40-Fake-Videos/train/facevid2vid.zip | 229899221 | 229899221 | yes | `9f0068bd1c1663b0…` | 2026-10-18 12:31:33 |
| ohjoonhee/DF40-Fake-Videos/train/sadtalker.zip | 561134262 | 561134262 | yes | `9438e1a918bb092d…` | 2026-10-18 12:33:41 |
| ohjoonhee/DF40-Fake-Videos/train/fomm.zip | 627808160 | 627808160 | yes | `3088f97ad1ef35e4…` | 2026-10-18 12:35:51 |
| ohjoonhee/DF40-Fake-Videos/train/oneshot.zip | 643867625 | 643867625 | yes | `f70af275ad20b8c6…` | 2026-10-18 12:38:00 |
| ohjoonhee/DF40-Fake-Videos/train/tpsm.zip | 656500459 | 656500459 | yes | `e4e96f41874bbfd5…` | 2026-10-18 12:40:10 |

### Stage 3 integrity: HD-VG-130M (2026-10-18)
- **MISMATCH with reports/genvidbench-pairs.md:** the 4-volume `hd_vg_130m.7z.001-.004` set (all four SHA-256 match HF) holds one member, `hd_vg_130m.rar` (80,030,858,235 B, LZMA2:24, 1 block, CRC 927BBA15), not the clips.
- `7zz x hd_vg_130m.7z.001`: "Everything is Ok" (7z CRC verified across all 4 volumes), 37 s. The inner RAR is stored at `raw/genvidbench/GenVidBench/Pair2/hd_vg_130m.rar`.
- `lsar -t hd_vg_130m.rar` (RAR5, method v6:32M, not solid): **13417 passed, 0 failed** (13,416 `.mp4` + 1 folder), 774 s. **Video members 13,416 = expected 13,416.**

### Stage 4 integrity: GenVidBench 6.7m (2026-10-18; size + SHA-256 by the watchdog above, all "yes")
| archive | bytes | archive test | members | videos | note |
|---|---|---|---|---|---|
| 6.7m/OpenAI_Sora.zip | 490,403,474 | `lsar -t`: 52 passed, 0 failed | 51 files | 51 | folder `OpenAI_Sora/`, files named by prompt (e.g. `Amalfi Coast.mp4`) |
| 6.7m/keling.zip | 1,378,908,258 | `lsar -t`: 543 passed, 0 failed | 543 zip entries | **269** (corrected 2026-10-20; first reported as 538) | subfolders `keling/I2V/` (47) and `keling/T2V/` (216 .mp4 + 6 .mov); every .mp4 has a `__MACOSX/._` AppleDouble twin, which lsar lists as a same-named resource fork, so the first count doubled the .mp4 files and missed the .mov |
| 6.7m/OpenSora_13800.tar.gz | 3,133,786,450 | `lsar -t`: gzip container checksum correct; 13,800 tar members "unknown" (tar has no per-file CRC) | 13,800 | 13,800 | folder `train_OpenSora_13800/`; count equals the name |
No label files exist for 6.7m (reports/genvidbench-pairs.md), so there is no expected count beyond the OpenSora file name. These are eval or audit only (the project rules file: training data is DF40, GenVidBench-143k, CoCoVideo only).
| ohjoonhee/DF40-Fake-Videos/train/mcnet.zip | 678287013 | 678287013 | yes | `487dc3f43ba4b54c…` | 2026-10-18 12:44:30 |
| ohjoonhee/DF40-Fake-Videos/train/hyperreenact.zip | 695312214 | 695312214 | yes | `2dfd81ff90ae8f37…` | 2026-10-18 12:46:39 |
| ohjoonhee/DF40-Fake-Videos/train/dagan.zip | 724308794 | 724308794 | yes | `bc4d487fb58f05b4…` | 2026-10-18 12:48:48 |
| ohjoonhee/DF40-Fake-Videos/train/pirender.zip | 880029107 | 880029107 | yes | `dd93678dbb7bae08…` | 2026-10-18 12:53:07 |
| ohjoonhee/DF40-Fake-Videos/train/faceswap.zip | 1205885307 | 1205885307 | yes | `9ed4e6ad11f9106e…` | 2026-10-18 12:57:26 |

<!-- DF40-PROBE-START -->

### Stage 5 DF40 train/ probe tables (20 of 20 zips probed; MEASURED)
Mirror `ohjoonhee/DF40-Fake-Videos` (revision 0f9e21e80fec2f8ef78cc105569b1f39b8feeb3c) is **unofficial and shows no licence** (no dataset card, no licence tag); DF40's and FaceForensics++'s own terms apply and were not checked. Every video was probed inside its zip without extracting the zip (`scripts/probe_df40_zips.py`: ffprobe with `-count_packets`; frames = exact packet count). Per-video records: `$DFD_DATA_ROOT/manifests/df40_probe/<zip>.jsonl`.

**Face reenactment (12 of 12 train zips)**

| zip | videos | CRC (7zz t) | resolution | fps | codec / pix_fmt | frames min / p50 / max | duration s min / p50 / max | full frame? |
|---|---|---|---|---|---|---|---|---|
| dagan | 719 | OK | 256x256 (719) | 60.0 (349), 72.0 (347), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (719) | 701 / 1105 / 3593 | 6.90 / 16.64 / 53.57 | no: 256x256 face-sized output |
| facevid2vid | 717 | OK | 256x256 (717) | 24.0 (717) | h264/yuv420p (717) | 292 / 459 / 1497 | 12.17 / 19.12 / 62.38 | no: 256x256 face-sized output |
| fomm | 719 | OK | 256x256 (719) | 60.0 (349), 72.0 (347), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (719) | 702 / 1105 / 3594 | 6.90 / 16.64 / 53.58 | no: 256x256 face-sized output |
| hyperreenact | 587 | OK | 256x256 (587) | 25.0 (587) | mpeg4/yuv420p (587) | 701 / 1109 / 3593 | 28.04 / 44.36 / 143.72 | no: 256x256 face-sized output |
| lia | 719 | OK | 256x256 (719) | 25.0 (719) | h264/yuv420p (719) | 292 / 460 / 1497 | 11.68 / 18.40 / 59.88 | no: 256x256 face-sized output |
| mcnet | 719 | OK | 256x256 (719) | 60.0 (349), 72.0 (347), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (719) | 701 / 1105 / 3593 | 6.90 / 16.64 / 53.57 | no: 256x256 face-sized output |
| mraa | 719 | OK | 256x256 (719) | 25.0 (719) | h264/yuv420p (719) | 292 / 460 / 1497 | 11.68 / 18.40 / 59.88 | no: 256x256 face-sized output |
| oneshot | 719 | OK | 256x256 (719) | 60.0 (349), 72.0 (347), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (719) | 702 / 1105 / 3594 | 6.90 / 16.64 / 53.58 | no: 256x256 face-sized output |
| pirender | 718 | OK | 256x256 (718) | 60.0 (349), 72.0 (346), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (718) | 73 / 1097 / 3594 | 1.22 / 16.61 / 53.58 | no: 256x256 face-sized output |
| sadtalker | 708 | OK | 1280x720 (232), 640x480 (174), 1920x1080 (87), 854x480 (68), 656x480 (52), other (95) | 25.0 (708) | mpeg4/yuv420p (708) | 125 / 150 / 156 | 5.00 / 6.00 / 6.24 | yes: native frame sizes |
| tpsm | 719 | OK | 256x256 (719) | 60.0 (349), 72.0 (347), 57.6 (16), 144.0 (2), other (5) | mpeg4/yuv420p (719) | 701 / 1105 / 3593 | 6.90 / 16.64 / 53.57 | no: 256x256 face-sized output |
| wav2lip | 716 | OK | 1280x720 (237), 640x480 (176), 1920x1080 (87), 854x480 (69), 656x480 (52), other (95) | 25.0 (349), 30.0 (344), 24.0 (16), 29.0 (2), other (5) | h264/yuv420p (716) | 92 / 159 / 349 | 5.10 / 6.10 / 6.38 | yes: native frame sizes |

**Face swap (8 of 8 train zips)**

| zip | videos | CRC (7zz t) | resolution | fps | codec / pix_fmt | frames min / p50 / max | duration s min / p50 / max | full frame? |
|---|---|---|---|---|---|---|---|---|
| blendface | 712 | OK | 1280x720 (235), 640x480 (175), 1920x1080 (87), 854x480 (68), 656x480 (52), other (95) | 25.0 (347), 30.0 (342), 24.0 (16), 29.0 (2), other (5) | h264/yuv420p (712) | 292 / 459 / 1496 | 6.92 / 16.60 / 53.56 | yes: native frame sizes |
| e4s | 718 | OK | 1280x720 (238), 640x480 (174), 1920x1080 (89), 854x480 (70), 656x480 (52), other (95) | 24.0 (718) | h264/yuv420p (718) | 292 / 460 / 1497 | 12.17 / 19.17 / 62.38 | yes: native frame sizes |
| facedancer | 716 | OK | 1280x720 (235), 640x480 (173), 1920x1080 (89), 854x480 (70), 656x480 (52), other (97) | 25.0 (347), 30.0 (344), 24.0 (18), 60.0 (2), other (5) | h264/yuv420p (716) | 292 / 460 / 1981 | 6.90 / 16.64 / 82.54 | yes: native frame sizes |
| faceswap | 720 | OK | 1280x720 (238), 640x480 (176), 1920x1080 (89), 854x480 (70), 656x480 (52), other (95) | 25.0 (349), 30.0 (348), 24.0 (16), 29.0 (2), other (5) | h264/yuv444p (720) | 292 / 375 / 861 | 6.90 / 13.80 / 30.04 | yes: native frame sizes |
| fsgan | 686 | OK | 1280x720 (220), 640x480 (171), 1920x1080 (83), 854x480 (67), 656x480 (51), other (94) | 25.0 (341), 30.0 (322), 24.0 (16), 29.0 (2), other (5) | mpeg4/yuv420p (686) | 292 / 458 / 1496 | 6.90 / 16.65 / 53.56 | yes: native frame sizes |
| inswap | 883 | OK | 1280x720 (275), 640x480 (226), 1920x1080 (117), 854x480 (89), 656x480 (62), other (114) | 30.0 (434), 25.0 (415), 24.0 (21), 60.0 (6), other (7) | h264/yuv420p (883) | 287 / 457 / 1814 | 5.07 / 16.63 / 72.56 | yes: native frame sizes |
| mobileswap | 719 | OK | 1280x720 (238), 640x480 (175), 1920x1080 (89), 854x480 (70), 656x480 (52), other (95) | 25.0 (349), 30.0 (347), 24.0 (16), 29.0 (2), other (5) | mpeg4/yuv420p (719) | 292 / 460 / 1496 | 6.90 / 16.63 / 53.56 | yes: native frame sizes |
| simswap | 989 | OK | 1280x720 (318), 640x480 (256), 1920x1080 (121), 854x480 (97), 656x480 (66), other (131) | 25.0 (476), 30.0 (472), 24.0 (25), 60.0 (7), other (9) | h264/yuv420p (989) | 287 / 457 / 1814 | 5.08 / 16.63 / 72.56 | yes: native frame sizes |

<!-- DF40-PROBE-END -->
| ohjoonhee/DF40-Fake-Videos/train/facedancer.zip | 1279299860 | 1279299860 | yes | `173eeba2ed31b201…` | 2026-10-18 13:10:27 |
| ohjoonhee/DF40-Fake-Videos/train/lia.zip | 1861569253 | 1861569253 | yes | `939362ee5bac71cb…` | 2026-10-18 13:16:56 |
| ohjoonhee/DF40-Fake-Videos/train/e4s.zip | 1952762085 | 1952762085 | yes | `d8afc206c5348440…` | 2026-10-18 13:23:27 |
| ohjoonhee/DF40-Fake-Videos/train/wav2lip.zip | 2854773348 | 2854773348 | yes | `15a27557a425490b…` | 2026-10-19 01:52:33 |
| ohjoonhee/DF40-Fake-Videos/train/inswap.zip | 3228791432 | 3228791432 | yes | `66507c753b489ae4…` | 2026-10-19 02:03:24 |
| ohjoonhee/DF40-Fake-Videos/train/fsgan.zip | 3544516110 | 3544516110 | yes | `d62b13a0068c4cc6…` | 2026-10-19 02:14:15 |
| ohjoonhee/DF40-Fake-Videos/train/mobileswap.zip | 3731975244 | 3731975244 | yes | `330bb9536a5b56ae…` | 2026-10-19 02:25:06 |
| ohjoonhee/DF40-Fake-Videos/train/blendface.zip | 8280811669 | 8280811669 | yes | `ae4f63b217ef7a3f…` | 2026-10-20 12:36:22 |
| ohjoonhee/DF40-Fake-Videos/train/simswap.zip | 11179351178 | 11179351178 | yes | `d46f0d3f35f42ed8…` | 2026-10-20 12:49:27 |

## Stage 5 summary: DF40 mirror train/ (completed 2026-10-20 12:49 IST)
- Expected 44,934,758,927 bytes (20 zips, from the HF listing); downloaded and verified **20 of 20**: size and SHA-256 equal to the HF LFS values (watchdog rows above), and `7zz t` "Everything is Ok" on all 20. The watchdog logged "DONE: all 24 files complete and verified" at 12:49:30 (Stage 3 .004, Stage 4 x3, Stage 5 x20).
- Videos: **14,622** (face reenactment 12 zips, 8,479; face swap 8 zips, 6,143); ffprobe errors 0. Counts that reports/df40-hf-mirror.md measured on the ASUS match: faceswap 720, oneshot 719. No other expected per-zip counts exist.
- Full frame or not (tables above): **10 of 12 reenactment zips are 256x256 face-sized output** (dagan, facevid2vid, fomm, hyperreenact, lia, mcnet, mraa, oneshot, pirender, tpsm). sadtalker and wav2lip are full frame (native FF++ resolutions, 5 to 6.4 s clips). **All 8 face-swap zips are full frame** (FF++ resolutions, 25/30 fps).
- The download was interrupted by Mac sleep (lid closed on battery, 2026-10-18 13:25 to 2026-10-19) and a reboot (2026-10-20 12:17). wav2lip took 33 attempts, each restart beginning from zero. The last two zips (blendface + simswap, 19.46 GB) took 12:27:39 to 12:49:27, a mean of 14.9 MB/s.
- Mirror licence: **unofficial, no licence shown** (no dataset card or licence tag). DF40's and FF++'s own terms apply and were not checked.
- Orphaned partial files from interrupted attempts are kept (never deleted, per instructions): 16.0 GB in `raw/genvidbench/.cache/.../*.incomplete` (9.39 GB, old hd_vg .004) and `raw/df40_hf/.cache/.../*.incomplete` (blendface 5.28 + 1.02 GB, wav2lip leftovers). They can be deleted on your OK.
