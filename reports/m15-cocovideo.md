# m15 — CoCoVideo-26K download, verification and inventory (Prompt 22)

Machine: MacBook (MPS), terminal B, alongside Prompt 20 in terminal A. AC power, lid open; jobs under `caffeinate -i -s` and `nice -n 10`.

**Status: BLOCKED at step 2 (Google Drive quota). Steps 3-8 not started.**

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

## To resume (after the quota resets, up to 24 h per Drive)
```
cd ~/projects/dfd-v2 && nohup caffeinate -i -s nice -n 10 scripts/dl_gdrive.sh \
  1PTBOO5ckPHPf0GX4Gnjc_FLEL6_u2FwW "$DFD_DATA_ROOT/raw/cocovideo/CoCoVideo-26K.zip" 56292293251 &
```
At an earlier measured about 8 MB/s this is roughly 2 h. Drive quota can trip again mid-file; the script then stops with the partial intact and resumes from that byte.

## Steps 3-7
Not started: extraction, licence and terms (corrections.md: a signed licence was emailed to the authors on 14 Oct; the Drive share is read as their response, but the terms files have not been read), inventory, metadata-only AUC, r1 pixel master, embedding cache.
