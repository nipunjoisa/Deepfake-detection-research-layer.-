# Session state (MacBook, Prompt 12 + overrides)

A new session must read this file first and continue from **Next**.

## Done
- 12:40 Step 2 done: reports/m4-genvidbench-inventory.md. 141,995 rows, zero count differences in all 10 folders; 17 Pika members are 0 bytes (= the authors' unreadable list). hd_vg 7z test passed (inner rar 80,030,858,235 B). S1 selection complete: 2,800 rows, all 700 Pair2 fakes paired.
- 12:30 Step 1 done: reports/m3-attn-layout.md. On MPS the training step is unchanged (-1.2% to +1.5%), forward +3 to 7%, activation memory -6 to 8% without checkpointing; equivalence to 1e-5 on CPU, bit-identical on MPS.
- 11:54 Session start. Read CLAUDE.md, docs/corrections.md, docs/data_prep_spec.md, configs/extraction.yaml, reports/genvidbench-labels.md, reports/genvidbench-pairs.md, reports/df40-hf-mirror.md, reports/a2-fp16-diagnosis.md.

## In progress
- hd_vg inner rar CRC test (lsar -t) running since 12:28; log $DFD_DATA_ROOT/logs/hdvg_rar_test.log.

## Next
- When the hd_vg lsar test ends: append the result to downloads-mac.md. Then S1 extraction (scripts/build_s1.py extract), the sampler on S1, verify, contact sheet, m5 and m6.
- Step 1, then Step 2 (inventory, already-verified archives first), Step 3 (sampler), Step 4 (S1 slice), Steps 5-6.
- hd_vg .004 is expected around 12:10 IST: run the 7z test and member count across all 4 volumes (expect 13,416 videos), then append to reports/downloads-mac.md.

- Step 3: sampler written (src/dfd/data/sampler.py, PyAV + ffmpeg backends, identical pixels on the first clip), 9/9 unit tests pass; 30 ms videos extracted (scratch/extract/ms30) for the timing run after the benchmark. Recipe note R-1 PROPOSED in docs/corrections.md.
- Step 4: scripts/select_s1.py (Pair1 part selected: 700 Vript + 4x175, 700 distinct prompts, reproducible) and scripts/build_s1.py written.

## Blockers
- None yet.

## Decisions taken
- D1 (11:54): The watchdog owns the archive download queue, so I do not touch it. The small label and prompt text files for Step 2 (`Pair1_labels.txt`, `Pair2_labels.txt`, `prompt_and_semantic_label/*.txt`, about 15 MB, not in the watchdog queue) are fetched separately with `hf_hub_download` into `$DFD_DATA_ROOT/meta/genvidbench/`. Reading taken: "do not start downloads" in the overrides refers to the archive queue.

- D2 (12:12): MISMATCH with reports/genvidbench-pairs.md, which assumed clips sit directly in the 7z: the 4-volume `hd_vg_130m.7z` holds a single inner `hd_vg_130m.rar` (80.03 GB, LZMA2, 1 block). It will be unpacked to raw/genvidbench/GenVidBench/Pair2/ (it is a raw archive, so it does not count against the 80 GB extract-scratch cap). Unpacking it is the 7z integrity test (CRC 927BBA15).
- D3 (12:15): Manifest naming: real samples get generator_or_method = their real source ("Vript", "HD-VG-130M"); every row carries `real_source` = the real source of its pair (Pair1 Vript, Pair2 HD-VG-130M), so generator and real-source hold-outs can be expressed. sample_id = "gvb:<Pair>/<member path>".
- D4 (12:15): GenVidBench label files carry no train/val/test split, so `split` stays null in the inventory (the spec says non-nullable; MISMATCH logged in m4). Pre-extraction fields (duration, resolution, fps, codec, timestamps, width, height, bitrate) are null until Step 3/4.

- D5 (12:16): S1 fakes: per pair, 700 prompts/indices are drawn and split into 4 disjoint blocks of 175 (one per generator), so no prompt repeats across generators. Pair2 indices come only from groups with all five clips, so every Pair2 fake has its paired real in S1. Seed 20261018.
- D6 (12:20): Clips with fewer than 8 frames get repeated indices under the floor-linspace rule; their timestamps are non-decreasing but not strictly increasing. They are kept and flagged in verification rather than dropped.

## Download progress (watchdog PID 2335, log $DFD_DATA_ROOT/logs/dl_watchdog.log)
- 12:14 Stage 3 .004 SHA-256 verified by watchdog (yes). Stage 4: Sora verified (yes), keling downloading. Stage 5: 0/20. Free 675 GiB.
- 12:08 Stage 3: .004 complete (15,594,648,596 B); 7z/inner-rar test pending. Stage 4 starting via watchdog.
- 11:52 Stage 3: .001-.003 verified, .004 downloading (watchdog adopted pid 2042). Stage 4: 0/3. Stage 5: 0/20. Free 682 GiB. On AC.
