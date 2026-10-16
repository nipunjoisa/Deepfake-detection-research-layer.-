# GenVidBench: Pair1 / Pair2 structure

Date: 2026-10-16. Sources: Hugging Face `jian-0/GenVidBench` file listing (sizes only), small label/ID files already in `C:\dfd-data\scratch\genvidbench_meta`, GitHub `genvidbench/GenVidBench` `data/Pari1_sampled_dataset.zip` (2.45 MB; re-used, name has the typo "Pari1"), and 512-byte range reads of the tar headers. No archive was downloaded. Tags: MEASURED = computed this task or in `reports/genvidbench-labels.md` from those files; INFERRED = my deduction.

## 1. Archives, contents, counts

Sizes are exact bytes from the HF listing (GB = 1e9 bytes). Counts are rows in `Pair1_labels.txt` / `Pair2_labels.txt` (MEASURED); that the archives hold exactly those files is INFERRED from the authors' own check (`dataset_verify/video_check_results.txt`: 141,995 files checked, 19 unreadable), not re-verified.

| Group | Archive | Bytes | GB | Holds | Label | Videos |
|---|---|---|---|---|---|---|
| Pair1 | `Pair1/vript.rar` | 49,190,751,379 | 49.191 | real: Vript scene clips (from 1,746 YouTube videos, MEASURED) | 0 | 20,131 |
| Pair1 | `Pair1/ms.rar` | 2,750,170,191 | 2.750 | fake: ModelScope | 1 | 13,501 |
| Pair1 | `Pair1/pika.rar` | 8,376,651,610 | 8.377 | fake: Pika | 1 | 13,501 (17 unreadable per authors) |
| Pair1 | `Pair1/t2vz.rar` | 5,269,180,979 | 5.269 | fake: Text2Video-Zero | 1 | 13,501 (2 unreadable) |
| Pair1 | `Pair1/vc2.rar` | 8,441,750,517 | 8.442 | fake: VideoCrafter2 | 1 | 13,501 |
| **Pair1 total** | 5 archives | 74,028,504,676 | **74.029** | | 0: 20,131 / 1: 54,004 | 74,135 |
| Pair2 | `Pair2/hd_vg_130m.7z.001-.004` | 80,019,158,036 (21,474,836,480 x3 + 15,594,648,596) | 80.019 | real: HD-VG-130M clips named `<idx>___<YouTubeID>.<seg>`, one clip per YouTube video (13,416 distinct, MEASURED) | 0 | 13,416 (list has 13,853) |
| Pair2 | `Pair2/cogvideo.rar` | 3,943,010,817 | 3.943 | fake: CogVideo | 1 | 13,853 |
| Pair2 | `Pair2/mora.rar` | 5,592,101,933 | 5.592 | fake: Mora | 1 | 13,853 |
| Pair2 | `Pair2/musev.rar` | 25,986,946,384 | 25.987 | fake: MuseV | 1 | 13,369 |
| Pair2 | `Pair2/svd.rar` | 4,464,368,372 | 4.464 | fake: Stable Video Diffusion | 1 | 13,369 |
| **Pair2 total** | 8 files | 120,005,585,542 | **120.006** | | 0: 13,416 / 1: 54,444 | 67,860 |
| 6.7m | `6.7m/OpenAI_Sora.zip` | 490,403,474 | 0.490 | fake: Sora | no label file found | UNKNOWN |
| 6.7m | `6.7m/keling.zip` | 1,378,908,258 | 1.379 | fake: Kling | no label file found | UNKNOWN |
| 6.7m | `6.7m/OpenSora_13800.tar.gz` | 3,133,786,450 | 3.134 | fake: OpenSora | no label file found | name suggests 13,800 (INFERRED) |
| **6.7m total** | 3 files | 5,003,098,182 | 5.003 | | | not part of the 141,995 |
| fix tar | `cogvideo_mora_svd_ms_fix.tar` | 16,749,660,160 | 16.750 | bundle, see below | | |

**The `fix` tar (MEASURED by reading its four tar headers with 512-byte range requests):** it contains exactly four members, `./Pair2/cogvideo.rar` (3,943,010,817 B), `./Pair2/mora.rar` (5,592,101,933 B), `./Pair2/svd.rar` (4,464,368,372 B) and `./Pair1/ms_v3.rar` (2,750,170,191 B). Each has **exactly the same byte size** as the repo's own `cogvideo.rar`, `mora.rar`, `svd.rar` and `ms.rar`. So it is most likely a convenience bundle of the same four archives (identical content INFERRED from sizes only; I did not hash anything). It does not appear to contain extra videos, so it does not fill the 1,405 missing ones (see `reports/genvidbench-labels.md`).

Counts per label across Pair1 + Pair2 (MEASURED): real 33,547 (Vript 20,131 + HD-VG 13,416), fake 108,448, total 141,995 (not 143,400). Eight fake generators, no Sora, Kling or OpenSora in the labelled set.

## 2. Minimum archive set for a balanced real/fake set over all 8 generators
All eight fake archives are unavoidable (one archive per generator): Pair1 fakes 24,837,753,297 B + Pair2 fakes 39,986,427,506 B = 64,824,180,803 B (**64.824 GB**). Real:
- **Smallest real choice: `vript.rar`**, giving a minimum of **114.015 GB** (64.824 + 49.191). Real/fake counts would then be 20,131 vs up to 108,448, so a 1:1 balance needs subsampling fakes to about 2,500 per generator (INFERRED; archives cannot be fetched partially, so all of it must be downloaded).
- With `hd_vg_130m` instead: 144.843 GB (real 13,416).
- Both real sources (everything in Pair1 + Pair2, the full labelled set): 194.034 GB (see above).
Caveat on the minimum: real material from one source only (Vript) loses the Pair2 caption-matched real/fake pairs (section 3) and the real-source diversity.

## 3. How real and fake are paired

**Pair2 is paired by prompt/content (MEASURED).**
- Fake file names are `<5-digit index>___<text>.mp4`; the text equals the HD-VG-130M caption for that index in `HDVG_14k_classes.txt`: 13,853 of 13,853 (CogVideo), 13,853 of 13,853 (Mora), 13,369 of 13,369 (MuseV), 13,369 of 13,369 (SVD), after replacing punctuation with `_`.
- Every index where several generators exist carries identical text in all of them (13,853 of 13,853 compared with CogVideo).
- The real clip with the same index is named `<index>___<YouTubeID>.<seg>`, and its YouTube ID equals the one in the HD-VG list for that index: 13,416 of 13,416. The GitHub file `HDVG_14k_uuid.txt` is identical to the HF list and also carries the YouTube URL.
- So a Pair2 group is one real HD-VG clip plus up to four fakes generated from its caption (generation from the caption is INFERRED from the file names; the archives do not record generation inputs). 12,953 of 13,853 indices have all five clips (MEASURED); the other 900 are missing the real clip (437), or MuseV and SVD clips (484), with overlaps.

**Pair1 is matched by neither prompt nor source (MEASURED), but fakes are matched to each other.**
- The four fake generators use an identical set of 13,501 prompt UUIDs (set equality), all present in `VidProM_13k.txt` (prompts written by VidProM users).
- Real clips are Vript scenes (20,131 clips, ids `<YouTubeID>-Scene-NNN`), captions written by Vript's annotators. There is no shared ID between the two sides, the counts differ (13,501 vs 20,131), and **0 of 13,501 VidProM prompts equal any Vript caption** (exact text). Semantic similarity was not measured, so "content-matched" is not excluded, only "prompt-matched".
- Design consequence (MEASURED): the two pairs use **disjoint generators and disjoint real sources**: Pair1 = {ModelScope, Pika, T2V-Zero, VideoCrafter2} + Vript; Pair2 = {CogVideo, Mora, MuseV, SVD} + HD-VG-130M. So a generator hold-out equals a real-source hold-out; the two are perfectly confounded.

## 4. Mismatches with the project's documents
- `docs/data_prep_spec.md` says `pair_id` is null for "most of GenVidBench". By the file names, Pair2 (67,860 of 141,995 videos, 48%) can populate a `pair_id` from the 5-digit index. Pair1 cannot. (MEASURED data; the spec's statement was not tested against the authors' intent.)
- `docs/corrections.md` earlier text says GenVidBench-143k; labelled videos are 141,995 (MEASURED).

## 5. Could not determine
Contents of `6.7m` archives (no labels), whether the `fix` tar's members are byte-identical to the repo's archives, semantic similarity between Vript and VidProM items, and whether the authors' check covers the archives' real contents.
