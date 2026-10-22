# Session state (MacBook; Prompts 12, 15, 13, 16, docs v4.4, m12, P20, P24 r2)

A new session must read this file first and continue from **Next**.

## Done
- 2026-10-23 04:15 P24 done: recipe r2 (PROPOSED R-2); S-N2 52,000; r2 build 62,884 (3 failures); N2 cache 515 MB; m18 N2 floor table; PRE-REGISTRATION e0d55f5 (primary Mora, no secondary); Run C 2,000 steps: Mora hold-out 0.942 r2 / 0.934 r1 (frozen floor 0.900); balanced subsample r2 0.885 / r1 0.869 (gap closed); test_seen 0.887. reports/m18-n2-floor.md, reports/m19-run-c.md.
- 2026-10-22 02:59 P20 done: reports/m14-baseline.md. Run A (Pika held out) 3,000 steps, Run B (SVD held out) 2,000 steps; Pika hold-out AUC 1.000 (trivial), SVD hold-out 0.549 (below frozen floor 0.645; 0.382 on N2-eval); random-test subsample drops 0.10-0.13 AUC under the N2-eval re-encode; DF40 pairing 0 confirmed by the cosine rule (names strongly supported).
- 2026-10-21 17:21 m12 done: frozen-CLIP cache (170,683 videos, 1.40 GB fp16, 80.6 img/s, 4.71 h); LOGO floor table reports/m12-logo-floor.md: all 8 single-generator hold-outs metadata-degenerate (>= 0.994), only whole-pair hold-outs not; blank frames all real (493 labelled); DF40 pairing BLOCKED (FF++ originals on the ASUS); exclusions (54) written; bench_mps_forward uses build_backbone.
- 2026-10-20 22:23 Prompt 16 done: reports/m11-full-build.md. GenVidBench r1: 156,061 videos built (141,941 labelled + 14,120 6.7m), 54 documented failures (17 zero_byte Pika, 25 too_few_frames, 10 constant_pixels, 2 decode_error), 1.81 h, 89.9 GB pixels; DF40 r1: 14,622 (7,567 full frame + 7,055 face_crop_native eval_only), 0.21 h, 7.06 GB; split_iid in git (0 groups cross splits). Free 468.4 GiB.
- 2026-10-20 15:10 Prompt 13 done: reports/m9-shortcut-anatomy.md. Embedding AUC N0/N1/N2 (i) 0.801/0.786/0.792, (ii) 0.822/0.818/0.810, (iii) 0.927/0.919/0.898 vs metadata 0.999-1.000; as-specified matched subset only 20 videos (7 of 8 generators unmatchable on fps x duration); visible-only match D' 1,080 videos, random AUC 0.923/0.914/0.899. N2 = 2,450 s wall on S1. Step E scratch (s1 extract 5.9 GB + re-encodes 5.4 GB) deleted after verification, 11.27 GiB freed.
- 2026-10-20 13:05 Prompt 15 done: (1) R-1 RATIFIED as recipe r1 / baseline N0 (docs/corrections.md, configs/extraction.yaml); (2) contiguous attention is the default backbone (`dfd.models.build_backbone`, flag `contiguous_attn=False` for stock), 7/7 wrapper tests pass; the ASUS adopts it after its own CUDA tests; (3) 16 orphaned .incomplete partials deleted (14,945,170,746 B, 13.91 GiB freed; list in $DFD_DATA_ROOT/logs/partials_deleted_2026-10-20.txt); the earlier "16.0 GB" figure included a then-active blendface file; all archives untouched; (4) DF40 full-frame facts + open item (sadtalker/wav2lip real side) in corrections.md; (5) reports/m10-long-clips.md (seek decoder not worth building now).
- 2026-10-20 12:50 Step 7: all Prompt 12 steps complete. Downloads 100% (watchdog DONE 12:49:30, 24/24 verified); DF40 probe 20/20 zips (14,622 videos, CRC OK, 0 errors); pytest 26 passed. Final summary given in the session.
- 2026-10-20 12:29 DF40 probe of facedancer, lia, e4s, wav2lip, inswap, fsgan, mobileswap (all CRC OK, 0 probe errors); tables refreshed (18 of 20 zips).
- 13:00 DF40 face-swap sampler test done (m5 updated); DF40 probe tables for 11 zips written into downloads-mac.md.
- 12:57 Step 6 done: reports/m8-audit-s1.md. Metadata-only probe AUC 0.98-1.00 on every split (logreg); single features fps/height/duration AUC >= 0.98; motion proxy at native fps is fps-confounded (pooled AUC 0.653).
- 12:55 Step 5 done: reports/m7-cpu-cost-real.md. Worst case 2,288 frames/s with 6 workers (about 75x the MPS training rate); full pixel-master build projected at about 1.5 h sampling + 0.8 h extraction.
- Note: clock times before 12:42 in this file are from `date`; the two '13:05' entries were wrong and are corrected to 12:42.
- 12:42 (corrected time) Step 3 done: reports/m5-sampler.md (PyAV chosen, identical to ffmpeg on 100 compared videos, PNG 563,632 B/video). Step 4 done: reports/m6-slice-s1.md (2,800/2,800 sampled and verified). Stage 4 archive tests passed; DF40 probe of 6 reenactment zips done (5 are 256x256, sadtalker full-frame).
- 12:40 Step 2 done: reports/m4-genvidbench-inventory.md. 141,995 rows, zero count differences in all 10 folders; 17 Pika members are 0 bytes (= the authors' unreadable list). hd_vg 7z test passed (inner rar 80,030,858,235 B). S1 selection complete: 2,800 rows, all 700 Pair2 fakes paired.
- 12:30 Step 1 done: reports/m3-attn-layout.md. On MPS the training step is unchanged (-1.2% to +1.5%), forward +3 to 7%, activation memory -6 to 8% without checkpointing; equivalence to 1e-5 on CPU, bit-identical on MPS.
- 11:54 Session start. Read CLAUDE.md, docs/corrections.md, docs/data_prep_spec.md, configs/extraction.yaml, reports/genvidbench-labels.md, reports/genvidbench-pairs.md, reports/df40-hf-mirror.md, reports/a2-fp16-diagnosis.md.

## In progress
- Nothing.

## Next
- Awaiting rulings: duration normalisation (the remaining metadata cue under r2); a Pair1 hold-out (none passed the gates); face-side evaluation of Run C.

## Blockers
- 2026-10-21 18:31 CoCoVideo-26K (m15, Prompt 22): Google Drive 'Quota exceeded'; still refused 2026-10-22 08:33-10:37 (5 polls, then the Mac slept lid-closed on battery) and at 20:50. Not bypassed. The 0 B resume target and the quota pages are in $DFD_DATA_ROOT/raw/cocovideo/. EULA read: use permitted (non-commercial research), no redistribution, citation required. Resume command in reports/m15-cocovideo.md.
- m12 item 5 (DF40 pairing): the 124 FF++ originals are on the ASUS; nothing on this Mac to match against.
- RESOLVED 19:49: AC back; guard passed (battery waits logged at 19:31 and 19:42 in $DFD_DATA_ROOT/logs/heavy_guard_waits.log).
- 2026-10-20 19:11: Mac on battery; heavy_guard blocks the dry run (it re-checks every 60 s). Light work done meanwhile: split script + tests.
- RESOLVED 2026-10-20 12:17: the Mac rebooted; on AC, lid open. Between 2026-10-18 13:25 and 2026-10-19 02:25 the watchdog finished wav2lip (attempt 33 after sleep restarts), inswap, fsgan, mobileswap; blendface was then interrupted. The watchdog was not running after the reboot; restarted at 12:27:38 (PID 1506, nohup caffeinate) per the overrides.
- 13:21-15:07 (and possibly ongoing): AC unplugged at about 13:21, lid closed at 13:25 (pmset: 'Clamshell Sleep' on battery). The Mac slept; the watchdog detected gaps of 4,774 s and 1,234 s and restarted wav2lip.zip from zero (attempts 19, 20). Downloads cannot progress while the lid is closed. Needs: AC power and lid open.

## Decisions taken
- D1 (11:54): The watchdog owns the archive download queue, so I do not touch it. The small label and prompt text files for Step 2 (`Pair1_labels.txt`, `Pair2_labels.txt`, `prompt_and_semantic_label/*.txt`, about 15 MB, not in the watchdog queue) are fetched separately with `hf_hub_download` into `$DFD_DATA_ROOT/meta/genvidbench/`. Reading taken: "do not start downloads" in the overrides refers to the archive queue.

- D2 (12:12): MISMATCH with reports/genvidbench-pairs.md, which assumed clips sit directly in the 7z: the 4-volume `hd_vg_130m.7z` holds a single inner `hd_vg_130m.rar` (80.03 GB, LZMA2, 1 block). It will be unpacked to raw/genvidbench/GenVidBench/Pair2/ (it is a raw archive, so it does not count against the 80 GB extract-scratch cap). Unpacking it is the 7z integrity test (CRC 927BBA15).
- D3 (12:15): Manifest naming: real samples get generator_or_method = their real source ("Vript", "HD-VG-130M"); every row carries `real_source` = the real source of its pair (Pair1 Vript, Pair2 HD-VG-130M), so generator and real-source hold-outs can be expressed. sample_id = "gvb:<Pair>/<member path>".
- D4 (12:15): GenVidBench label files carry no train/val/test split, so `split` stays null in the inventory (the spec says non-nullable; MISMATCH logged in m4). Pre-extraction fields (duration, resolution, fps, codec, timestamps, width, height, bitrate) are null until Step 3/4.

- D5 (12:16): S1 fakes: per pair, 700 prompts/indices are drawn and split into 4 disjoint blocks of 175 (one per generator), so no prompt repeats across generators. Pair2 indices come only from groups with all five clips, so every Pair2 fake has its paired real in S1. Seed 20261018.
- D6 (12:20): Clips with fewer than 8 frames get repeated indices under the floor-linspace rule; their timestamps are non-decreasing but not strictly increasing. They are kept and flagged in verification rather than dropped.

- D7 (12:38): Pixel master codec = PNG (8 frames, lossless, length-prefixed); decode backend = PyAV.
- D8 (12:50): the in-zip ffprobe tool is now scripts/probe_df40_zips.py (repo), outputs in $DFD_DATA_ROOT/manifests/df40_probe/.

- D9 (12:46): Step 5 workers 0/2/4/6 only (the overrides' cap of 6 beats Prompt 12's list that includes 8).

- D10 (2026-10-20): long-clip tail for the full set is estimated by scaling the S1 random sample, not by the bytes-duration fit (which underestimates the tail).
- D11 (2026-10-20 13:20): Prompt 13 says "do NOT ratify R-1", but Prompt 15, given later and run first, ratified it as r1/N0. The later ruling stands; it does not affect Prompt 13 (N0 = the r1 pixel master either way).
- D12 (13:50): N2 runs on all 2,800 videos: the 60-video trial extrapolates to about 8,540 re-encode worker-seconds, about 24 min wall with 6 workers, well under the 2 h limit. The S1 raw extract kept from Prompt 12 is used (no re-extraction needed).
- D13 (13:45): Step D as specified (height x aspect x fps x duration bins) keeps only 20 videos (Pika/Vript); reported honestly. A supplementary D' matched on height x aspect only (the fields visible per frame) is reported alongside, clearly labelled.
- D14 (13:40): probes: logistic regression, C chosen by inner 3-fold stratified CV from {1e-3,1e-2,1e-1,1} on AUC; Step C metadata classifiers use logistic regression C=0.1, evaluated on the same leave-one-generator-out folds as B(i) (strict) and on random stratified 5-fold. Seed 0 throughout.
- D15 (19:10): Vript reals are grouped by YouTube source video (scene clips `<YouTubeID>-Scene-NNN` cut from one video stay in the same split), not split randomly per clip as the prompt allows: random assignment would leak near-duplicate scenes of one source video across train/test. Pair1 fakes are grouped by VidProM prompt UUID, Pair2 by pair_id; each pool assigned 80/10/10 by cumulative count, seed 20261020 (+0/+1/+2 per pool).
- D16 (19:10): build chunking: RAR members in archive order, chunks <= 12 GB or 4,000 videos, the next chunk extracted while the current one is sampled (<= 2 chunks in scratch, under the 60 GB cap); zip/tar.gz extracted whole (largest 11.2 GB). Per-video timeout 900 s. The 2,800 S1 videos are re-verified and reused, not rebuilt (r1 frozen).
- D17 (19:55) Step A dry run (200 videos per archive type, 6 workers; $DFD_DATA_ROOT/manifests/full_r1_dryrun.json). Extraction rates: vript 64 videos/s (100 MB/s), hd_vg inner RAR 23 videos/s (144 MB/s), pika 77/s, musev 73/s, ms 83/s, keling zip whole 0.75 s, OpenSora tar.gz whole 3.1 s. Pipeline rates (extract excluded): vript 22.0 videos/s, hd_vg 5.4, pika 42.1, musev 34.8, ms 99.7, keling 26.4, OpenSora 91.7. Extraction is faster than sampling everywhere, so with one chunk prefetched the 6 workers stay busy. PLAN: order Pair1 fakes -> vript -> Pair2 fakes -> hd_vg -> 6.7m -> DF40; RAR chunks <= 12 GB / 4,000 videos (vript ~9.8 GB per 4,000; hd_vg ~2,000 per 12 GB), <= 2 chunks in scratch (<= 24 GB, cap 60 GB). Projection: Pair1 fakes ~18 min, vript ~15, Pair2 fakes ~20, hd_vg ~41 (+ long-clip tail), 6.7m ~4, i.e. ~1.7 h for GenVidBench; DF40 14,622 videos ~10-15 min.
- D18 (19:55) MISMATCH found in the dry run: keling.zip holds 269 videos (263 .mp4 + 6 .mov), not 538. lsar lists every `__MACOSX/._` AppleDouble twin as a same-named resource fork; the Stage 4 count doubled the .mp4 and missed the .mov. 6.7m total = 51 + 269 + 13,800 = 14,120, not the 14,389 in Prompt 16 (which came from my error). The build lister now skips resource forks; downloads-mac.md corrected. No other archive (RARs, DF40 zips, OpenSora tar.gz) has resource forks.
- D19 (21:45): videos with fewer than 8 decoded frames are failures under r1 (too_few_frames, 25): the prompt's verification requires strictly increasing timestamps, which floor-linspace cannot give with < 8 frames. Recorded in failures.csv, not silently dropped.
- D20 (22:05): wav2lip.zip has no top-level folder; unar wrapped it in an extra folder, so all 716 first failed extract_missing. Fixed with `unar -D`, rebuilt with --retry-failures, the 716 resolved failure rows pruned at merge.

- D21 (2026-10-21 17:19): cache and its exclusion list live under $DFD_DATA_ROOT (CLAUDE.md: large data under the data root), read as the meaning of the prompt's data/embeddings and data/manifests; the shard manifest is committed gzipped (2.4 MB vs 10.6 MB JSON).
- D22 (17:21): LOGO probe C fixed at 0.01 (m9 inner-CV choice), class_weight balanced; metadata references are seeded HistGradientBoosting. item 5 mapping file not written (no data), to avoid an empty file reading as a negative result.

- D23 (2026-10-21 18:50): periodic validation = full 3,000-clip clean val subset + the 4 degraded variants on a fixed 500-clip part of it (not all 3,000 x 5: that is ~25 min per evaluation at ~80 img/s and would not fit the 3.5 h budget); total steps set from measured throughput so training + evaluations fit the budget (Run A 3,000 steps, not ~6,000: at 2.5-2.8 s per 8-clip step, 6,000 steps alone exceed 3.5 h).
- D24 (18:44): P20 split files live in splits/p20/ (gzipped; data/ is gitignored); test-split reals belong to both test_seen and the hold-out, so the files carry a `role` column plus `in_test_holdout` and a leak-free `holdout_clean` flag.
- D25 (19:15): final evaluation uses a uint8 fast predictor, caches logits per set, robustness on a fixed balanced 500-video test subsample, open-world on all Sora + Kling + a seeded 2,000 OpenSora; metadata-only AUC per set = 5-fold CV GBT on the set's own metadata.
- D26 (19:06, 19:34): Run A stopped by hand twice and resumed bit-exact: at step ~260 (inside warmup) to re-plan (the first plan, 2,000 steps, used an eval-rate probe distorted by the concurrent N2-eval build), and after ckpt_500 to switch periodic validation to the uint8 fast path (898 s -> 669 s per validation).

- D27 (2026-10-22 20:30): r2 paths: split files in splits/ (gzipped), pixels in $DFD_DATA_ROOT/pixels_n2/ (Prompt 20 copies reused from pixels_n2eval/), manifest manifests/n2.parquet, cache embeddings/clip_vitb16_frozen_n2.
- D28 (2026-10-23 00:54): Run C uses data.recipe=r2 so its fixed degraded val copies (eval_degraded/r2/) do not collide with r1 copies of the same sample ids.

## Download progress (COMPLETE 2026-10-20 12:49:30; watchdog PID 1506 since 2026-10-20 12:27, earlier 2335; log $DFD_DATA_ROOT/logs/dl_watchdog.log)
- 2026-10-20 12:50 ALL STAGES 100%: Stage 3 4/4 + inner RAR, Stage 4 3/3, Stage 5 20/20, all SHA-256 verified and archive-tested. Free 541.5 GiB.
- 2026-10-20 12:29 Stage 5: 18 of 20 verified; blendface downloading (restarted from zero), simswap queued (about 19.5 GB left). On AC, lid open. Free 559 GiB.
- 15:07 Stage 5: 14 of 20 verified (+ facedancer, lia, e4s); wav2lip restarting after sleep; remaining wav2lip, inswap, fsgan, mobileswap, blendface, simswap (about 33.3 GB). On BATTERY. Free 576 GiB.
- 13:00 Stage 5: 11 of 20 verified (mraa, facevid2vid, sadtalker, fomm, oneshot, tpsm, mcnet, hyperreenact, dagan, pirender, faceswap); facedancer downloading; 9 remaining (about 37.9 GB, roughly 1.3 h at about 8 MB/s). Stages 3-4 100% verified. Free 580 GiB.
- 12:42 (corrected time) Stage 3 complete and verified (7z test + lsar 13,416). Stage 4 complete and verified (51 / 538 / 13,800 videos). Stage 5: 7 of 20 done (mraa, facevid2vid, sadtalker, fomm, oneshot, tpsm, mcnet), downloading in ascending size. Free about 590 GiB.
- 12:14 Stage 3 .004 SHA-256 verified by watchdog (yes). Stage 4: Sora verified (yes), keling downloading. Stage 5: 0/20. Free 675 GiB.
- 12:08 Stage 3: .004 complete (15,594,648,596 B); 7z/inner-rar test pending. Stage 4 starting via watchdog.
- 11:52 Stage 3: .001-.003 verified, .004 downloading (watchdog adopted pid 2042). Stage 4: 0/3. Stage 5: 0/20. Free 682 GiB. On AC.
