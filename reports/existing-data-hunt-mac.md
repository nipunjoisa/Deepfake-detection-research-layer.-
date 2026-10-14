# Existing data hunt (MacBook)

Date: 2026-10-14. Metadata only: file names, sizes, counts. No file was opened for content, copied, hashed or modified.

## Result: nothing found
There is no FaceForensics / FF++, no Celeb-DF, no V1 project material and no folder of `.mp4` (or any other user video) anywhere searched on this Mac. All V1 data found so far is on the ASUS (see `reports/existing-data-hunt-asus.md`).

## Scope and method
- `find` over `~` (excluding `~/Library`, `.git`, `node_modules`, `site-packages`, and this repo), `/Users/Shared` and `/Volumes`: about 3,664 files scanned.
  - Name patterns (case-insensitive): `*faceforensic*`, `*ff++*`, `*ffpp*`, `*ff_pp*`, `*celeb-df*`, `*celebdf*`, `*celeb_df*`, `*deepfake*`, `*dfd*`, `sample dfd`, `original_sequences`, `manipulated_sequences`, `*.h5` (V1 Keras models).
  - Video extensions `.mp4 .avi .mov .mkv .webm`, grouped by folder: **0 files**.
  - The only name hit was `/Users/nipunjoisa/dfd-data`, the empty data root created in this same bootstrap.
- Spotlight (indexing enabled, whole disk including `~/Library`): `mdfind -name` for FaceForensics, Celeb-DF, Deepfake, ffpp gave 0 hits outside this repo. 24 MPEG-4 files exist on the disk, all under `/System/` (Siri UI assets). No other movie files outside `/System`, `/Library` and app bundles.
- The mounted volume `/Volumes/Antigravity IDE` (read-only installer image, 734 MB) has 0 video files.

## Home folder contents (for context)
| Folder | Contents |
|---|---|
| Desktop | 8 KB; `Desktop/Nipun/MAJOR PROJECT` exists and is empty |
| Documents, Movies, Pictures | empty (0 B) |
| Downloads | 772 MB, mostly installers (`Claude.dmg` 385 MB, `Antigravity IDE.dmg` 212 MB, `Antigravity.dmg` 207 MB, `Install Spotify.app`), a few photos, a `.vcf`, and `CoCoVideo_User_License.pdf` (182 KB, 2026-10-14) |

The CoCoVideo license PDF is the only project-related file on the Mac. It is a license document, not data. It was not read.

## Not searched
Unreadable because of macOS privacy protection: `~/.Trash`, `~/Music/Music`, `~/Pictures/Photos Library.photoslibrary`. Spotlight does index the Photos library and found no matching movies, but the Trash was not checked. System locations (`/System`, `/Library`, `/Applications`) were only covered by Spotlight.

## Could not determine
- The Trash contents (blocked by macOS privacy protection). It is unlikely to matter given how fresh the home folder is.
