# Sources of the results pack (generated)

Data directory scanned: `C:\Users\nipun\Desktop\Nipun\projects\MAJOR PROJECT\reports\data`.

## Used (file -> what it feeds)

| file | feeds |
|---|---|
| m12_logo_floor.csv | floors table |
| m14_eval_runA_pika.json | format-shortcut figure (original vs re-encoded AUC, balanced 3,000) |
| m14_eval_runB_svd.json | format-shortcut figure (original vs re-encoded AUC, balanced 3,000) |
| m18_n2_floor.csv | floors table |
| m19_eval_runC_r2_mora.json | format-shortcut figure (original vs re-encoded AUC, balanced 3,000) |
| m21_frozen_baselines.json | cross-check of the frozen scene probe against m24_table.json; cross-check of the frozen scene probe vs m24_table.json: 5 sets, max |AUC difference| = 0.0002 |
| m22_face_floor.csv | floors table |
| m24_table.json | scene/face sets x Runs C, C2, D, E (+probes, metadata AUC) |
| m25_eval_m25_devfd.json | PEFT table, per-seed rows |
| m25_eval_m25_effort.json | PEFT table, per-seed rows |
| m25_eval_m25_ln.json | PEFT table, per-seed rows |
| m25_eval_m29_devfd_matched.json | PEFT table, per-seed rows |
| m25_eval_m29_effort_lr1e-3.json | PEFT table, per-seed rows |
| m25_eval_m29_ln_s1.json | PEFT table, per-seed rows |
| m27_floor.csv | floors table |
| m28_xdata.json | CoCoVideo and DF26 sets x models and probes (r2, r1) |
| m29_summary.json | PEFT table: trainable parameters and slow-mode shares |
| m30_paired.json | paired-difference table |
| m31_calibration.json | calibration figure (ECE, FPR on reals per set) |
| m31_paired.json | Run F AUC on every scene/face/coco/df26 pooled set (no CI); paired-difference table |
| m31_tables.md | Run F CIs on GenVidBench and face sets (parsed markdown cells) |
| m31_xdata.json | CoCoVideo and DF26 sets x models and probes (r2, r1) |

## Missing or unreadable

* none

## Result files present but not used by the pack (with the reason)

* `eval_face_p26_C2_scene_lr1e-3.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_p26_D_face.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_p26_E_joint.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_probe_face.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_probe_joint.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_probe_joint3.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_face_probe_scene.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_p24_p26_C2_scene_lr1e-3.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_p24_p26_D_face.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_p24_p26_E_joint.json`: per-run raw evaluation; its numbers are aggregated in m24_table.json / m28_xdata.json, which the pack uses (per-method face sets are not tabulated)
* `eval_scene_probe_face.json`: per-pool frozen-probe raw evaluation; aggregated in m24_table.json / m28_xdata.json
* `eval_scene_probe_joint.json`: per-pool frozen-probe raw evaluation; aggregated in m24_table.json / m28_xdata.json
* `eval_scene_probe_joint3.json`: per-pool frozen-probe raw evaluation; aggregated in m24_table.json / m28_xdata.json
* `eval_scene_probe_scene.json`: per-pool frozen-probe raw evaluation; aggregated in m24_table.json / m28_xdata.json
* `m16_conditions.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m16_endurance.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m16_transitions.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m18_prereg.json`: pre-registration record (no results)
* `m20_export_smoke.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m20_smoke.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m22_prereg.json`: pre-registration record (no results)
* `m24_table.md`: rendered markdown of JSON that is used
* `m25_paired.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m25_speed.json`: ASUS GPU / PEFT harness record outside the requested reports
* `m27_floor.json`: same content as m27_floor.csv (used)
* `m27_prereg.json`: pre-registration record (no results)
* `m28_tables.md`: rendered markdown of JSON that is used
* `m30_paired.md`: rendered markdown of JSON that is used
* `m30_veo_metadata.json`: metadata check for one generator (no AUC table)
* `m31_paired.md`: rendered markdown of JSON that is used
* `p26_lr_choice.json`: learning-rate choice record

## Coverage of the requested reports (m19, m21-m24, m27-m33)

* m19: used m19_eval_runC_r2_mora.json
* m21: used m21_frozen_baselines.json
* m22: used m22_face_floor.csv
* **m23** (`m23-claim-b-scene-to-face.md`): no result file `m23_*` in `reports/data/`, so it feeds no table (its numbers are in the report text only)
* m24: used m24_table.json
* m27: used m27_floor.csv
* m28: used m28_xdata.json
* m29: used m29_summary.json
* m30: used m30_paired.json
* m31: used m31_calibration.json, m31_paired.json, m31_tables.md, m31_xdata.json
* **m32** (`m32-peft-selection.md`): no result file `m32_*` in `reports/data/`, so it feeds no table (its numbers are in the report text only)
* **m33**: no report `m33-*.md` in the repo (nothing to feed from)
