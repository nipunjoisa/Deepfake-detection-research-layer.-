# Session recovery, 2026-10-24 (read-only audit)

Written 2026-10-24 15:08-15:15 IST. Nothing was deleted, moved, restarted or killed; only this report was written.

## Machine state at audit time
- Boot: Fri 2026-10-23 16:06:37 (uptime 23 h). Every job's last file write is before the boot: the last training write is 15:54:31, so the processes ended at or before the reboot.
- Power: first reading on battery (85 %, discharging), by 15:09:30 on AC (charging). No `caffeinate` process is running (a Handoff assertion only).
- Disk: 397 GiB free on the data volume (57 % used).
- Running processes that matter: **none** of the DFD jobs (no dfd.train, ffmpeg, curl, hf, unar, http.server, caffeinate, watchdog, poller). Unrelated Python processes: `app.py` and a script from ~/Desktop/Nipun/MAJOR PROJECT (Depfake detection v2), 3.3 h old. **Safari (PID 8665) is actively downloading CoCoVideo-26K.zip** (see Prompt 22b).

## Git
- Branch main, up to date with origin/main, HEAD 1bea65e (2026-10-23 15:05:30). Nothing unpushed. No `.git/*.lock` files.
- Modified: `src/dfd/data/manifest.py` (adds nullable `closed_source` field, Prompt 29).
- Untracked: `.DS_Store`, `docs/data_licences/` (df26: LICENSE.md, README.md, SOURCE.txt), `reports/data/m24_table.json`, `reports/data/m24_table.md`, `scripts/df26.py`.
- Reports committed since 2026-10-23 08:00: m21, m22, m23 (all P26), m15-cocovideo (aborted note), session-state.md, plus data files (m21/m22 json/csv, p26_lr_choice.json, lan_transfer_done.txt, lan_transfer_progress.txt, m25_data_check.txt).

## Per job

| Job | Last completed step | Evidence | Resume? | Damage |
|---|---|---|---|---|
| **Prompt 26** (face side) | Steps 0-5 done: m21, m22 (pre-reg 22b1602, hold-out simswap), m23, LR check, Run D, **Run E trained to its end** (step 3200 of 3200). Eval of D and E not run. | Run E `last.pt`/`ckpt_3200.pt`/`best.pt` 15:54:10, step 3200, lr at ~0, final val written (`val_3200.json`, select AUC 0.793: scene 0.907, face 0.678). `train_retries.log` and `p26_chain.log`: "Run E exit 0" 15:54:31; then "eval p26_D_face start" and the process died (`p26_eval_face_p26_D_face.log` is 0 bytes). All 32 checkpoints in `runs/p26_*` and `p24_C_r2_mora/last.pt` load with torch. | Yes. Do **not** retrain. Resume from the chain's eval stage: `eval_face.py --run p26_D_face`, `eval_p24.py --run p26_D_face`, same for `p26_E_joint`, then `eval_face.py --run p24_C_r2_mora` (robust copies). Then finish the m24 table and write m24 report. | None found. Not written: `eval_face.json` / `eval_p24.json` for D and E (only Run C has them); `m24-claim-ab-pilot.md` absent. `reports/data/m24_table.*` is a 12:50 assembler output, untracked, built before Run E finished. |
| **Prompt 22b** (CoCoVideo) | Aborted by the user at step 2 (m15 committed 15:05). Nothing built. | `raw/cocovideo/`: `CoCoVideo-26K.zip` 0 B, `.confirm_page.html` 2,464 B, `CoCoVideo-26K.zip.rejected_reply.html` 2,040 B, `quota_page_2026-10-21T1831.html` 2,040 B (Google Drive quota/reject pages). No extracted, pixel or embedding outputs. `~/Downloads/CoCoVideo-26K.zip` is 1,695 B (2026-10-23 16:01:41, a stub). The old Safari partial (52,787,520,789 B at 93.8 %, `safari_wait.log` last line 15:00:02) is **no longer in ~/Downloads**. A **new** `CoCoVideo-26K.zip.download/` created 2026-10-24 15:07:51 holds a growing file (494 MB at 15:08:59, 717 MB at 15:09:30, ~7 MB/s). Poller not running. | A download was **restarted from zero** today by Safari (Safari is running). At that rate 56.29 GB needs about 2.2 h and needs AC power, lid open and no sleep. Nothing to resume on our side until the file is complete and its size equals 56,292,293,251 B. | Old 93.8 % partial gone (cause not determined by this audit). 1,695 B stub zip in Downloads: not a valid archive. |
| **Prompt 28** (ASUS transfer) | **Complete.** | `lan_package/` 31 GB (33,656,824,870 B, 60,574 files plus `package_sha256.txt`). Commit 62b4f9e: server stopped 14:50:51 after the ASUS committed `reports/data/lan_transfer_done.txt` (exists, content `2026-10-23`); `lan_transfer_progress.txt` (ASUS note) exists; `lan_transfer.txt` (token URL) does not exist in the tree (removed in 62b4f9e). 9f6f539: 60,574 files verified against package_sha256.txt. No http.server running. The ASUS pushed nothing else. | Nothing to resume. m25 steps 1-3 are committed (ASUS side). | None. |
| **Prompt 29** (DF26) | Download and SHA-256 verify done; build started and died. | `raw/df26/` 3.4 GB, 3,830 files (2,420 fake mp4, 271 real mp4, 1,084 frames, metadata, prompts.csv) = `df26_listing.csv` row count; `df26_sha256.csv` has all 3,830 rows (13:49:55). No `.incomplete`/`.part`/zero-byte files. `hf auth whoami` could not be run (no `hf` CLI on PATH); `huggingface_hub.whoami()` succeeded (login is valid, token not printed). Build: `pixels/df26/r1/` has 292 PNGs (157 MB, about 36 videos), newest 13:50:44; `logs/m26_df26_build.log` is 0 bytes; no `df26_inventory.csv` or `df26_r1.parquet`. `reports/m26-df26.md` does not exist. | Yes, from `df26.py build` (cheap: 2,691 videos). Verify step need not be repeated unless the folder is touched. | The 292 PNGs in `pixels/df26/r1` belong to an unfinished, unmanifested build. Do not trust them without rebuilding (rebuild overwrites by content-hash name). `scripts/df26.py`, `docs/data_licences/df26` and the `manifest.py` change are uncommitted. |

## Prompt 26 run directories
| Run | Latest checkpoint (mtime) | Last log line / state | Final evaluation file |
|---|---|---|---|
| p24_C_r2_mora (Run C, 2,000 steps) | ckpt_2000 (10-23 03:03:18) | complete | `eval_p24.json`, `eval_face.json` (10:45:51) |
| p26_lr_3e-4 | ckpt_500 (11:17:35) | stopped at 500 by design | `val_500.json` |
| p26_lr_1e-3 | ckpt_500 (11:49:38) | stopped at 500 by design | `val_500.json` |
| p26_D_face (1,200 steps) | ckpt_1200 (12:49:26) | finished, best step 1200 val AUC 0.711 | none yet (no eval_face/eval_p24 json) |
| p26_E_joint (3,200 steps) | ckpt_3200 (15:54:10) | "Run E exit 0"; last `log.jsonl` step 3200 loss 0.619, lr ~3e-10 | none yet |
| Run C2 | does not exist | | |
`runs/*/log.jsonl` last write precedes the final checkpoint, as normal (it is flushed before validation).

## Risks and checks before resuming
1. **CoCoVideo download in progress in Safari.** Do not start heavy GPU work or let the Mac sleep or go to battery meanwhile; keep AC and lid open. When finished, check the size is exactly 56,292,293,251 B before extracting (the earlier attempt failed at 93.8 %).
2. **Eval chain interrupted at its first step**: `p26_eval_face_p26_D_face.log` is empty; rerun the whole eval for D (no partial `preds/` dir exists for D or E, so there is nothing half-written to clean).
3. **DF26 build**: the 292 PNGs and the empty build log mean an unfinished build; check that `manifests/df26_inventory.csv` and `df26_r1.parquet` are absent before running, so a half-written parquet is not mistaken for a result. Its licence rules (evaluation only, closed-source fakes excluded from any fitting) are in scripts/df26.py.
4. **Uncommitted source changes** (manifest.py, df26.py) could be lost in a repo cleanup; commit them separately when the owner decides.
5. `reports/data/m24_table.*` predates Run E; regenerate after D/E evals, do not publish the old table.
6. `session-state.md` still says Run E is in progress and 22:06 hard stop; update it after the evals.

## Recommended resume order
1. Let Safari finish CoCoVideo on AC (no CPU cost; ~2 h).
2. P26 evals for D, E, and Run C face re-eval (`chain_p26_b.sh` lines from "for run in ..."), then m24 table and report (~1-2 h MPS).
3. DF26 build / r2 / meta / embed (after the evals; MPS conflicts with the eval).
4. CoCoVideo extraction and build (Prompt 22b) once the file is verified.
