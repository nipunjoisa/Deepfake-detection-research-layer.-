# m37 — Encoder provenance, results pack, Layer 1 usage guide

Machine: ASUS (GTX 1660 Ti, fp32), 2026-10-25. Nothing here is a new research result: it is tooling and documentation. No video, frame, cache or embedding is in git (the pack holds numbers read from `reports/data/` and 5 PNG figures of those numbers).

## 1. Encoder provenance (step 1)
**Recorded now in every output** (`dfd.utils.provenance`): the ffmpeg build string, the libavcodec version, the **libx264 core/revision** (read from the SEI string of a 1-frame test encode, because `ffmpeg -version` does not give it), PyAV, torch, open_clip, numpy, Python and the platform. On this machine: ffmpeg 7.1.1-essentials_build-www.gyan.dev, libavcodec 61.19.101, **libx264 core 164 r3204 373697b**, av 18.1.0, torch 2.6.0+cu124, open_clip 3.3.0, numpy 2.4.6, Python 3.11.5.
| Output | Where it is stored |
|---|---|
| `python -m dfd.infer` JSON | top-level `provenance` (schema bumped to `layer1.infer/2`; `validate_document` rejects a document without it) |
| calibration sidecar (`dfd.export.fit`) | `provenance` key |
| freeze manifest (`scripts/freeze_layer1.py`) | `provenance` key, and a line "Encoder provenance of this freeze" in the model card |

**New equivalence criteria** (`dfd.infer.equiv`, replacing the 40 dB PSNR gate of m34): across encoder builds, embedding **cosine >= 0.995 and |logit shift| <= 0.05**; PSNR is still reported (`psnr_db`) but is not a gate; when the pixel master was built on the same machine (same build) the pixels must be **bitwise equal**. Measured (m34, kept here as the reference): the 5 FF++ originals against the Mac's masters give PSNR 38.1-42.1 dB, cosine at least 0.998, logit shift at most 0.027, same decision, so the gate passes with a margin; the same-machine check passes bit for bit (PSNR infinite) on 3 synthetic videos built by an independent code path (ffmpeg + `sample_video` + PNG round trip, as `scripts/build_n2.py`).
**Model card:** the limitation "Different encoder builds shift scores slightly (measured: embedding cosine at least 0.998, logit shift at most 0.027 ...)" is added and tested.

Tests added or changed: `tests/test_provenance.py` (3: fields, libx264 read from the encoder, schema requires it), `tests/test_infer.py` (now 12: cross-build gate on the 5 FF++ videos incl. the frame-index match, bitwise same-machine, gate logic incl. "PSNR is not a gate", CLI document carries provenance), `tests/test_fit.py` (9: sidecar provenance), `tests/test_freeze.py` (4: manifest provenance, card limitation and provenance line).

## 2. Results pack (step 2): `python scripts/make_results_pack.py` -> `reports/pack/`
Reads only result files already in `reports/data/` (found by glob, models/sets/seeds read from the files); rerunning with the same files gives identical output (checked), and new files of the known families are picked up.
**Outputs:** `tables.md` (54 per-set tables: models x set, AUC [95% CI], the frozen probe of each pool and the metadata-only AUC next to each; r2 and r1 pixels), `tables_peft.md` (per variant and seed, mean and range), `tables_paired.md` (paired AUC differences, m30/m31), `tables_floors.md`, `results_long.csv` (495 numbers with their source), `SOURCES.md`, `README.md`, and the figures:
1. `fig1_auc_by_set.png`: AUC with 95% CI per set for Runs C, C2, D, E, F (12 panels: GenVidBench test_seen / Mora hold-out / balanced, face test_seen / simswap hold-out / secondary, CoCoVideo test / Jimeng / Vivago, DF26 open and closed pooled, Mora on original files), dashed line = metadata-only AUC, dotted tick = the frozen probe of the model's own pool, thin line = chance.
2. `fig2_zero_shot_heatmap.png`: models by datasets and generators (CoCoVideo x3, DF26 open x6, DF26 closed x4), AUC printed in each cell, bold below chance, grayscale only.
3. `fig3_calibration.png`: false-positive rate on reals per set at one threshold, and ECE per set (Runs C2, E, F).
4. `fig4_format_shortcut.png`: original files vs re-encoded AUC on the same balanced 3,000 videos for Runs A, B, C.
5. `fig5_peft.png`: PEFT ablation, one point per seed, bar = mean over seeds.
Design: white background, black/grey only, marker shapes instead of colour, labelled axes, titles wrapped to fit, 200 dpi.

**Which file feeds what** (`reports/pack/SOURCES.md` has the same list, generated): `m24_table.json` -> scene and face sets x Runs C, C2, D, E and their probes; `m31_tables.md` (parsed cells) and `m31_paired.json` -> Run F on those sets; `m28_xdata.json`, `m31_xdata.json` -> CoCoVideo and DF26 sets (r2, r1), probes, metadata-only AUC; `m14_eval_run{A,B}_*.json`, `m19_eval_runC_r2_mora.json` -> format-shortcut figure; `m31_calibration.json` -> calibration figure; `m12_logo_floor.csv`, `m18_n2_floor.csv`, `m22_face_floor.csv`, `m27_floor.csv` -> floors; `m30_paired.json`, `m31_paired.json` -> paired table; `m25_eval_*.json`, `m29_summary.json` -> PEFT; `m21_frozen_baselines.json` -> cross-check of the frozen scene probe against `m24_table.json` (5 sets, max AUC difference 0.0002).
**Used: 22 files. Missing or unreadable: none.** Present but not used (with the reason in SOURCES.md): the per-run raw evaluations `eval_p24_*`, `eval_face_*`, `eval_scene_probe_*`, `eval_face_probe_*` (aggregated in the used `m24_table.json` / `m28_xdata.json`; per-method face sets are therefore not tabulated), `m27_floor.json` (same as the CSV), pre-registration JSONs, rendered `.md` tables, and the ASUS harness records (m16, m20, m25 speed/paired).
**Requested reports without a result file feeding the pack:** m23 (`m23-claim-b-scene-to-face.md`: no `m23_*` data file, its numbers are in the report text), m32 (`m32-peft-selection.md`: stopped early, no result file), m33 (no `m33-*.md` in the repo). m21 is used only as a cross-check, m26 (DF26 inventory) enters through m28/m31.
**Gaps and approximations, stated in the pack:**
* Run F's scene and face CIs come from the cells of `m31_tables.md` (two decimals); for the other sets it has an AUC without CI (from `m31_paired.json`), shown as such.
* **The pooled-threshold false-positive rate is not available**: the result files hold no per-video scores, only rates at the three per-dataset thresholds; fig3 therefore shows the rate at the scene-validation threshold (the one a single deployed threshold would be set from) and says so.
* Runs A and B (r1-trained, other hold-outs) appear only in the format-shortcut figure.
* The per-seed three-seed table of `reports/m35-layer1-final-results.md` does not exist yet: the hook (any `m25_eval_<run>.json` whose run ends in `_s<k>`, or `m35*.json` with `variant`, `seed`, `run`, `best`, `sets`) is tested with synthetic files (`tests/test_results_pack.py`, 4 tests) and picks the seeds up, grouping by run name without the `mNN_` prefix and the seed suffix. Today only LayerNorm-only has two seeds.

## 3. Usage guide (step 3): `docs/LAYER1_USAGE.md`
Commands (one video, a folder, calibration fit, freeze, reproducibility check, results pack), the output contract field by field with an example JSON, requirements and time per video, the input recipe, the provenance and equivalence rules, and the limitations list from the model card. Measured for it: GPU memory 416 MiB peak (464 MiB reserved) for inference; time per video 1.8 s mean on the GTX 1660 Ti (1.4 s of it the CPU re-encode), 6-8 s on CPU; peak process RAM was **not measured** (the attempt returned 0), so the guide does not state it; MPS not run on this machine.

## 4. Whole suite and reproducibility check (step 4)
Run on commit `9e2e211` in a fresh clone with a fresh venv (`python scripts/freeze_layer1.py repro-check`, `reports/data/repro_check.json`): **PASS on every stage**.
| Stage | Result | Seconds |
|---|---|---|
| clone | HEAD 9e2e211 | 2 |
| fresh venv (dfd imported from the clone) | pass | 22 |
| `pytest` (whole suite) | **143 passed, 0 failed** | 1,430 |
| 100-step smoke training | 100 steps, loss 0.699 (first 5) -> 0.672 (last 20) | 243 |
| `dfd.export.fit` on that checkpoint | sidecar written (with provenance) | 29 |
| `dfd.infer` on 3 videos | 3 / 3 ok, document valid | 19 |
Test counts of the files touched here: provenance 3, infer 12, fit 9, freeze 4, results pack 4. `--deps reuse` was used (packages shared with this environment); the full dependency install (`--deps install`) was not run (it would pull torch).

## 5. Known gaps and things to know
* The cross-build gate was measured against one other build (the Mac's masters, 5 videos). If the Mac's ffmpeg/x264 string is not recorded, a master cannot be classed as "same build" automatically: the pixel masters carry no encoder string, so only masters built from now on with the provenance record can be certified as same-build. The model card says how to pin the build.
* The sidecars so far come from harness data; the real temperature, threshold and unseen-content statistics must be fitted on the Mac's multi-dataset validation pool.
* The pack's figures and tables are PRELIMINARY like their sources (single seed, CIs cover test-sample noise only); `README.md` in the pack spells out how not to over-read them (metadata-only AUCs near 1.0 on most GenVidBench and DF26 sets).
* One slip found and fixed on the way: several scripted edits first wrote literal `\n` into Python files; the test suite caught every one before commit.
