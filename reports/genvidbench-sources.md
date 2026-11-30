# GenVidBench real-source and generator hosts: listings only

Date: 2026-10-14. Hugging Face file listings (sizes from the API) and READMEs only. No videos downloaded; no YouTube access attempted. Companion to [genvidbench-labels.md](genvidbench-labels.md).

## ⚠ Flag: YouTube
- The real half of the subset is YouTube-derived. Vript IDs are YouTube video IDs (`<YouTubeID>-Scene-NNN`), and the GenVidBench GitHub ID file for HD-VG-130M carries a YouTube URL for each of 13,853 clips. **Re-fetching real clips from their origin would require YouTube downloads. I did not attempt it and recommend against it.** All the needed real clips are also hosted in the GenVidBench HF repo (Vript `vript.rar`, HD-VG `hd_vg_130m.7z.*`), which avoids YouTube.

## 1. VidProM (`WenhaoWang/VidProM`)
- Public, not gated, license CC BY-NC 4.0 (Pika videos); the README says the VideoCrafter2, Text2Video-Zero and ModelScope videos keep their generators' licenses (Apache, CreativeML Open RAIL-M, CC BY-NC 4.0).
- 164 files, **3,190 GB** total.

| Folder | Files | Size | Generator |
|---|---|---|---|
| `pika_videos/` | 30 tars | 1,046.6 GB | Pika |
| `vc2_videos/` | 30 tars | 1,042.2 GB | VideoCrafter2 |
| `t2vz_videos/` | 30 tars | 652.1 GB | Text2Video-Zero |
| `ms_videos/` | 30 tars | 354.7 GB | ModelScope |
| `example/` | 9 | 46.0 GB | examples |
| `original_files/` | 10 | 25.9 GB | Pika Discord HTML |
| root (CSV, hdf5, json, images) | 19 | 22.5 GB | prompts, embeddings |
| `long_vs_short/` | 6 | 0.014 GB | demo mp4s |

- Video format: `.mp4` inside `.tar` shards of about 36 GB each (shard 30 of each set is small: 3-10 MB). Videos are named by prompt UUID, so a chosen-ID list maps directly to UUIDs (the GenVidBench Pair1 file names use these same UUIDs).
- Login/agreement: none needed to download.
- Downloading only a chosen ID list: not practical. Tar shards have no index, so selecting IDs means pulling whole shards (the four video sets = 3,095.6 GB). GenVidBench's `Pair1/` already contains the 4 x 13,501 chosen videos (24.84 GB), which is the sensible route.

## 2. Vript (`Mutonix/Vript`)
- Public on HF, `gated: False`, no license metadata tag. The README says "by downloading these datasets, you agree to the terms of the License": academic research use only, no distribution, no commercial use, and the license is modified from HD-VG. Videos come from YouTube / YouTube Shorts / TikTok.
- Distribution: 2,284 files, **1,620.3 GB**. `vript_long_videos_clips/` 1,095 zips, 882.2 GB (720p scene clips, named `<video_id>-Scene-NNN.mp4`); `vript_long_videos/` 715.8 GB (untrimmed); `vript_short_videos_clips/` 12.2 GB (42 zips); `vript_short_videos/` 9.4 GB; `vript_captions/` 0.71 GB; `vript_meta/` 0.06 GB.
- Login/agreement: none enforced by HF (not gated); license terms apply on download.
- Chosen-ID download: zips are organised by group of videos (`clips_N_of_1095.zip`). Zip files allow range reads of single members, but I did not find an ID-to-zip index, so I could not confirm that selecting specific clips avoids downloading whole zips. UNVERIFIED. The 20,131 chosen scenes are already packaged in GenVidBench `Pair1/vript.rar` (49.19 GB).

## 3. HD-VG-130M (https://github.com/daooshee/HD-VG-130M)
- The GitHub repo contains only `README.md` and `HDVG LICENSE AGREEMENT.pdf`. The README gives a **Google Drive folder** as the download link (HEAD request returned 200; I did not open or list the folder). Whether the Drive folder holds videos or only metadata (YouTube links plus clip timestamps) is UNVERIFIED. The GenVidBench ID file for HD-VG carries YouTube URLs, which suggests clip sources are on YouTube.
- License: academic use only; by downloading you agree to the license agreement (README and PDF); no distribution; the authors can ask you to delete the data. Same terms as Vript's, which says it was modified from this one.
- Size of the whole dataset: not stated in the README (130 million clips). No HF repo found under `daooshee/HD-VG-130M` (401/not found); a HF search for "HD-VG-130M" returned nothing and one unrelated partial (`ZenithVoyager/hdvg_part4`) exists, which I did not inspect.
- Login/agreement: yes: a Google Drive account/access and acceptance of the license agreement.
- Chosen-ID download: depends on the Drive content (unknown). If only YouTube links are provided, per-ID download is possible only by fetching from YouTube. **Flagged: do not do this.** GenVidBench `Pair2/hd_vg_130m.7z.001-.004` (80.02 GB, 13,416 clips present) hosts them without YouTube.

## 4. Estimate: GB to fetch only the videos named in the subset
Assumptions: the subset is Pair1 + Pair2 (labels file, 141,995 videos present of 143,400); GenVidBench HF archives are the source; archive size is the transfer size; videos are already compressed, so extracted size is about the archive size (not checked); rar/7z archives cannot be partially downloaded (not verified for non-solid rar).

| Piece | GB |
|---|---|
| Real Vript (`vript.rar`) | 49.19 |
| Real HD-VG (`hd_vg_130m.7z` x4) | 80.02 |
| Pair1 fakes (ms, pika, t2vz, vc2) | 24.84 |
| Pair2 fakes (musev, mora, svd, cogvideo) | 39.99 |
| **Total (HF archives for the whole subset)** | **194.04** |

- Cross-check on Vript: 882.2 + 12.2 GB of clips for about 400k clips (README) is about 2.2 MB per clip; x 20,131 = about 45 GB, consistent with `vript.rar`'s 49.19 GB (2.44 MB per clip).
- Fetching the same fakes from VidProM would mean up to 3,095.6 GB of shards (no per-ID access). Fetching the Vript clips from the Vript HF repo could be about 45-49 GB if per-member zip access works, otherwise up to 894 GB of zips.
- **Disk implication:** 194 GB of archives does not fit in the ASUS's 172.8 GB free (and extraction needs more). The subset belongs on the MacBook master store (900 GB). The `fix.tar` (16.75 GB) is not in this total.
- Task limit: the project rules file caps downloads at 3 GB per task unless the task says otherwise, so the full subset needs an explicit instruction.
- Extraction tools: whether 7-Zip / unrar are installed on this machine was not checked.

## 5. Summary per source

| Source | Login / agreement | Per-ID download possible | YouTube involved |
|---|---|---|---|
| VidProM | none | no (unindexed 36 GB tars) | no |
| Vript | none enforced; academic-use license | maybe (zip range reads; no ID index found) | origin yes, hosted copy no |
| HD-VG-130M | Google Drive + license agreement | unknown (Drive contents not inspected) | origin appears so; flagged, not attempted |
| GenVidBench HF | none | no (rar/7z archives) | no |
