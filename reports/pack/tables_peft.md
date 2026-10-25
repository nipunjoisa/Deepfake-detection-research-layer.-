# PEFT ablation on the ASUS (generated; PRELIMINARY; ASUS-only numbers, not comparable with the Mac's tables)

Variant = run name without the `mNN_` prefix and the `_s<k>` suffix. One row per run; AUC with the 95% CI over test videos; mean and range over the seeds that exist.

| variant | seed | run | trainable | val AUC | test_seen 3,000 | Mora hold-out 5,341 | balanced 3,000 |
|---|---|---|---|---|---|---|---|
| devfd | 0 | m25_devfd | 1475073 | 0.8979 | 0.898 [0.886, 0.909] | 0.956 [0.950, 0.961] | 0.892 [0.880, 0.903] |
| effort | 0 | m25_effort | 74289 | 0.8277 | 0.848 [0.834, 0.862] | 0.905 [0.895, 0.913] | 0.839 [0.825, 0.854] |
| ln | 0 | m25_ln | 40449 | 0.8478 | 0.865 [0.852, 0.879] | 0.928 [0.920, 0.935] | 0.858 [0.844, 0.871] |
| ln | 1 | m29_ln_s1 | 40449 | 0.8424 | 0.863 [0.849, 0.876] | 0.930 [0.922, 0.936] | 0.855 [0.842, 0.869] |
| devfd_matched | 0 | m29_devfd_matched | 77313 | 0.8748 | 0.881 [0.869, 0.893] | 0.932 [0.924, 0.939] | 0.875 [0.862, 0.887] |
| effort_lr1e-3 | 0 | m29_effort_lr1e-3 | 74289 | 0.8760 | 0.886 [0.874, 0.897] | 0.945 [0.938, 0.951] | 0.881 [0.868, 0.893] |

## Mean and range across seeds

| variant | seeds | val AUC mean (range) | test_seen 3,000 mean (range) | Mora hold-out 5,341 mean (range) | balanced 3,000 mean (range) |
|---|---|---|---|---|---|
| devfd | 0 | 0.8979 (0.8979-0.8979) | 0.898 (0.898-0.898) | 0.956 (0.956-0.956) | 0.892 (0.892-0.892) |
| effort | 0 | 0.8277 (0.8277-0.8277) | 0.848 (0.848-0.848) | 0.905 (0.905-0.905) | 0.839 (0.839-0.839) |
| ln | 0,1 | 0.8451 (0.8424-0.8478) | 0.864 (0.863-0.865) | 0.929 (0.928-0.930) | 0.856 (0.855-0.858) |
| devfd_matched | 0 | 0.8748 (0.8748-0.8748) | 0.881 (0.881-0.881) | 0.932 (0.932-0.932) | 0.875 (0.875-0.875) |
| effort_lr1e-3 | 0 | 0.8760 (0.8760-0.8760) | 0.886 (0.886-0.886) | 0.945 (0.945-0.945) | 0.881 (0.881-0.881) |