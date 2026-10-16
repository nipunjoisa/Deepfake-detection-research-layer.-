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

Notes: every archive holds one top folder (`vript/`, `ms/`, `pika/`, `t2vz/`, `vc2/`) of `.mp4` only ("passed" counts include that folder entry). All counts match. `lsar -t` reports no CRC failure, so the 17 pika and 2 t2vz files the authors list as unreadable are intact in the archive (decodability of the video itself not tested).

## Stage 2: GenVidBench Pair2 fakes (2026-10-16)
Expected 39,986,427,506 bytes (4 files). Downloaded 19:30:06 to 20:43:01 IST, 4,375 s, mean 9.1 MB/s (first GiB 435 s, 2.5 MB/s, because hf-xet writes in large chunks). No login, gate, quota or 429. Free disk after: 757.4 GiB.

| archive | bytes | expected bytes | sha256 match | sha256 (prefix) | video members | expected | lsar -t | date |
|---|---|---|---|---|---|---|---|---|
| GenVidBench/Pair2/cogvideo.rar | 3,943,010,817 | 3,943,010,817 | yes | `9722942b72ebe99f…` | 13,853 | 13,853 | 13854 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/mora.rar | 5,592,101,933 | 5,592,101,933 | yes | `0a569053c13c4c97…` | 13,853 | 13,853 | 13854 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/musev.rar | 25,986,946,384 | 25,986,946,384 | yes | `ecae4ede3d8ed188…` | 13,369 | 13,369 | 13370 passed, 0 failed. | 2026-10-16 |
| GenVidBench/Pair2/svd.rar | 4,464,368,372 | 4,464,368,372 | yes | `eb39d83c3cc291b1…` | 13,369 | 13,369 | 13370 passed, 0 failed. | 2026-10-16 |

Notes: one top folder each (`cogvideo/`, `mora/`, `musev/`, `svd/`), `.mp4` only. All counts match.
