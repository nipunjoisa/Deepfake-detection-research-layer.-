# m15 — CoCoVideo-26K download, verification and inventory (Prompt 22)

Machine: MacBook (MPS), terminal B, alongside Prompt 20 in terminal A. AC power, lid open; jobs under `caffeinate -i -s` and `nice -n 10`.

**Status: ABORTED by the user on 2026-10-23 at step 2 ("we already have most of the dataset we needed"). The archive was never completely downloaded, so steps 3-7 (extraction, inventory, metadata-only AUC, r1 pixels, embeddings) were not run and no CoCoVideo manifest exists. The licence was read from the signed EULA (see Licence).**

## Step 1 — file facts (measured, no download)
Source: the authors' Drive share, id `1PTBOO5ckPHPf0GX4Gnjc_FLEL6_u2FwW`.

- `uc?export=download` returns 303 to `drive.usercontent.google.com/download`, which serves the one-time page "Google Drive can't scan this file for viruses. CoCoVideo-26K.zip (52G) is too large…" with a `confirm=t` + `uuid` form. That page is not a quota or login page.
- HEAD with the confirm token returns `text/html`, content-length 0, so HEAD is not honoured. A 1-byte range GET (`-r 0-0`) returns the real headers:
  - HTTP 206, `content-type: application/octet-stream`, `content-disposition: attachment; filename="CoCoVideo-26K.zip"`
  - `content-range: bytes 0-0/56292293251` → **56,292,293,251 B (52.43 GiB, 56.3 GB)**
  - `accept-ranges: bytes`, `last-modified: Mon, 15 Jun 2026 08:30:11 GMT`
- Drive exposes no checksum on this endpoint, so verification has to be size match plus our own SHA-256.
- Free disk on the data volume: 466.4 GiB. The size is under the 200 GB stop limit.
- Expected footprint if completed: zip 52.4 GiB, extracted about 52 GiB (video is barely compressible; this is an estimate, not measured), r1 PNG pixels about 14-15 GB (about 26K videos × 563,632 B/video from m5; the video count is not yet measured). Total about 120 GiB.

## Step 2 — download: BLOCKED
- 2026-10-21 18:31:19 first attempt (`scripts/dl_gdrive.sh`). The 1-byte range probe returned binary as above, but the full GET returned HTTP 200 `text/html` 2,040 B: **"Google Drive - Quota exceeded. Sorry, you can't view or download this file at this time. Too many users have viewed or downloaded this file recently. Please try accessing the file again later. If the file you are trying to access is particularly large or is shared with many people, it may take up to 24 hours…"**
- 18:32:38 one guarded re-check: same quota page. Stopped per the task rules. No login was attempted, and no workaround was tried (Drive "make a copy" into an account, cookies, mirrors).
- Bug found and fixed: the first version of the script appended the HTML reply to the .zip, because curl exits 0 on a 200 HTML reply. The script now reads the reply's content type and, if it is not `application/octet-stream`, truncates the file back to its pre-attempt size, saves the reply as `*.rejected_reply.html` and exits 3. Verified on the live quota reply: the file was rolled back to 0 B.
- Files on disk in `$DFD_DATA_ROOT/raw/cocovideo/` (all from this task; nothing deleted):
  - `CoCoVideo-26K.zip`: 0 B, the resume target.
  - `quota_page_2026-10-21T1831.html`: 2,040 B, sha256 `25b8e11ad7c1d4890ef96b34c772086393f4cfe9c3722c588dd393dd9e4df882`. This is the first quota reply, moved out of the .zip path.
  - `CoCoVideo-26K.zip.rejected_reply.html`: 2,040 B, the second quota reply.
  - `.confirm_page.html`: the confirmation page.
- Log: `$DFD_DATA_ROOT/logs/dl_gdrive_CoCoVideo-26K.zip.log`.

## Step 2 retry window (Prompt 22 update, 2026-10-22)
- `scripts/dl_gdrive_poll.sh` (new): every 30 min, checks `~/Downloads/CoCoVideo-26K*.zip` for an exact-size manual copy (if found: stops retries, renames any partial aside, moves the copy, checks size, writes SHA-256), otherwise starts one guarded `dl_gdrive.sh` attempt. Deadline 12 h. Run under `caffeinate -i -s nice -n 10`.
- Started 2026-10-22 08:33:13, deadline 20:33:13. Attempts at 08:33, 09:04, 09:35, 10:06 and 10:37 all returned the quota page, and each was rolled back to 0 B (exit 3).
- **Only 5 of the planned 24 attempts ran.** At 10:38:16 the Mac entered `Clamshell Sleep` on battery (pmset log: "Using Batt (Charge:99%)"). `caffeinate -s` only prevents system sleep on AC, so the poller was frozen until the Mac woke; its next tick (20:50:14) was past the deadline and it exited 2 (gave up). No manual copy appeared in ~/Downloads.
- 20:50:47: one more guarded attempt on AC, about 26 h after the first refusal: same quota page, rolled back to 0 B.
- Lesson: an unattended retry window on this Mac needs AC power with the lid open; caffeinate cannot stop lid-closed sleep on battery.

## Browser download and abort (2026-10-23)
- The user downloaded the file signed in to Safari (URL with `authuser=0`; that session's Drive quota allowed it). The download is stored as the bundle `~/Downloads/CoCoVideo-26K.zip.download/`.
- At 13:02 the file was 52,158,028,224 B, growing at about 0.4 MB/s. At **13:38:22 IST** Safari stopped with `NSURLErrorDomain -1005` (network connection lost) at **52,787,520,789 / 56,292,293,251 B (93.8%; 3,504,772,462 B left)**. Info.plist confirms the same total, and Safari kept its resume data.
- It did not resume by itself; it was still 0 B/s at 15:02. A zip's index is at its end, so a partial archive cannot be extracted. The user then aborted the task.
- Left untouched: the Safari bundle in ~/Downloads (the user's file), which can be resumed with ↻ in Safari's Downloads list, and in `$DFD_DATA_ROOT/raw/cocovideo/` the 0 B resume target plus the 2 KB quota and confirmation pages. Nothing was deleted. Watcher log: `$DFD_DATA_ROOT/logs/safari_wait.log`.
- To finish later: resume in Safari until the file reaches exactly 56,292,293,251 B, move it to `$DFD_DATA_ROOT/raw/cocovideo/CoCoVideo-26K.zip`, record its SHA-256, then run Prompt 22 from step 3.

## Licence (read from the signed EULA, not from the archive)
Source: `~/Downloads/CoCoVideo_User_License.pdf` (Xiamen University "End User License Agreement (EULA), CoCoVideo Dataset"; signed by the user 14/10/2026, agreement box checked). It is not copied into the repo because it holds the signer's personal details. Any licence or README inside the zip still has to be checked once the archive is extracted.
- **Training use: permitted.** Clause 1: "strictly for non-commercial academic research and educational purposes only." This is an undergraduate research project. Clause 3 bans developing technology for malicious purposes, such as creating deceptive deepfakes; a detector is not that.
- **Redistribution: prohibited.** Clause 2: may not "host, distribute, or publish the Database" or put it on public servers or repositories. Consequence: videos, frames, pixel caches and embeddings never go in git. The repo `nipunjoisa/dfd-v2` is PRIVATE (checked with `gh repo view`), so a manifest of names, labels and metadata is internal use. Making the repo public would need that manifest reviewed first.
- **Sharing:** clause 6 allows sharing within the immediate team only if each person first agrees to the terms. Copying the cache to the ASUS (same researcher) is fine; a teammate needs their own agreement.
- **Termination:** clause 7: access can be revoked at any time, and then all copies must be deleted (raw, pixels, embeddings).
- **Citation required:** Feng, Chen, Chen, Cai, Ma, Zheng, Lin, Zeng, "CoCoVideo: The High-Quality Commercial-Model-Based Contrastive Benchmark for AI-Generated Video Detection", CVPR 2026 (`feng2026cocovideo`).
- Other clauses: no warranty (4), indemnification (5), corporate-employer clause (8, not applicable), PRC law (9).
- Verdict: our use is permitted. Nothing in the EULA blocks steps 3-7.

## To resume (after the quota resets, up to 24 h per Drive)
```
cd ~/projects/dfd-v2 && nohup caffeinate -i -s nice -n 10 scripts/dl_gdrive.sh \
  1PTBOO5ckPHPf0GX4Gnjc_FLEL6_u2FwW "$DFD_DATA_ROOT/raw/cocovideo/CoCoVideo-26K.zip" 56292293251 &
```
At an earlier measured about 8 MB/s this is roughly 2 h. Drive quota can trip again mid-file; the script then stops with the partial intact and resumes from that byte.

## Steps 3-7
Not started: extraction, check of any in-archive terms files, inventory, metadata-only AUC, r1 pixel master, embedding cache.
