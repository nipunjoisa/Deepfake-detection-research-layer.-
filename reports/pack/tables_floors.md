# Frozen-CLIP floors (generated; leave-one-generator-out and random-split floors from the m12, m18, m22, m27 reports)

## m12: frozen CLIP, GenVidBench leave-one-generator-out (r1)

| row | held_out | test_reals | n_train | n_test | n_test_fake | n_test_real | clip_auc | clip_bal_acc | metadata_auc |
|---|---|---|---|---|---|---|---|---|---|
| (a) random split | - | both pairs | 113545 | 14215 | 10847 | 3368 | 0.956 | 0.892 | 1.000 |
| (b) LOGO ModelScope | ModelScope | same pair (Pair1) | 102747 | 3378 | 1351 | 2027 | 0.899 | 0.799 | 1.000 |
| (b) LOGO ModelScope | ModelScope | other pair (Pair2) | 102747 | 2692 | 1351 | 1341 | 0.850 | 0.766 | 1.000 |
| (b) LOGO Pika | Pika | same pair (Pair1) | 102756 | 3375 | 1348 | 2027 | 0.997 | 0.954 | 0.994 |
| (b) LOGO Pika | Pika | other pair (Pair2) | 102756 | 2689 | 1348 | 1341 | 0.993 | 0.919 | 1.000 |
| (b) LOGO Text2Video-Zero | Text2Video-Zero | same pair (Pair1) | 102747 | 3378 | 1351 | 2027 | 0.965 | 0.902 | 1.000 |
| (b) LOGO Text2Video-Zero | Text2Video-Zero | other pair (Pair2) | 102747 | 2692 | 1351 | 1341 | 0.941 | 0.866 | 1.000 |
| (b) LOGO VideoCrafter2 | VideoCrafter2 | same pair (Pair1) | 102745 | 3378 | 1351 | 2027 | 0.990 | 0.943 | 1.000 |
| (b) LOGO VideoCrafter2 | VideoCrafter2 | other pair (Pair2) | 102745 | 2692 | 1351 | 1341 | 0.982 | 0.905 | 1.000 |
| (b) LOGO CogVideo | CogVideo | same pair (Pair2) | 102469 | 2731 | 1390 | 1341 | 0.833 | 0.740 | 1.000 |
| (b) LOGO CogVideo | CogVideo | other pair (Pair1) | 102469 | 3417 | 1390 | 2027 | 0.895 | 0.784 | 1.000 |
| (b) LOGO Mora | Mora | same pair (Pair2) | 102469 | 2731 | 1390 | 1341 | 0.962 | 0.894 | 1.000 |
| (b) LOGO Mora | Mora | other pair (Pair1) | 102469 | 3417 | 1390 | 2027 | 0.979 | 0.928 | 1.000 |
| (b) LOGO MuseV | MuseV | same pair (Pair2) | 102843 | 2674 | 1333 | 1341 | 0.682 | 0.621 | 1.000 |
| (b) LOGO MuseV | MuseV | other pair (Pair1) | 102843 | 3360 | 1333 | 2027 | 0.709 | 0.628 | 1.000 |
| (b) LOGO SVD | SVD | same pair (Pair2) | 102843 | 2674 | 1333 | 1341 | 0.645 | 0.567 | 1.000 |
| (b) LOGO SVD | SVD | other pair (Pair1) | 102843 | 3360 | 1333 | 2027 | 0.724 | 0.591 | 1.000 |
| (c) train Pair1 -> test Pair2 | Pair2 | Pair2 | 59260 | 6787 | 5446 | 1341 | 0.788 | 0.691 | 0.947 |
| (c) train Pair2 -> test Pair1 | Pair1 | Pair1 | 54285 | 7428 | 5401 | 2027 | 0.892 | 0.827 | 0.961 |

## m18: frozen CLIP, S-N2 floor (r2)

| row | held_out | test_reals | n_train | n_test_fake | n_test_real | clip_auc | clip_bal_acc | meta_auc_n2 | meta_bal_acc_n2 |
|---|---|---|---|---|---|---|---|---|---|
| (a) random split | - | both pairs | 39309 | 4115 | 3367 | 0.908 | 0.835 | 1.000 | 0.994 |
| (b) LOGO ModelScope | ModelScope | same pair (Pair1) | 36208 | 514 | 2026 | 0.957 | 0.869 | 1.000 | 0.991 |
| (b) LOGO ModelScope | ModelScope | other pair (Pair2) | 36208 | 514 | 1341 | 0.968 | 0.899 | 1.000 | 1.000 |
| (b) LOGO Pika | Pika | same pair (Pair1) | 36194 | 509 | 2026 | 0.956 | 0.874 | 0.972 | 0.516 |
| (b) LOGO Pika | Pika | other pair (Pair2) | 36194 | 509 | 1341 | 0.968 | 0.904 | 0.988 | 0.523 |
| (b) LOGO Text2Video-Zero | Text2Video-Zero | same pair (Pair1) | 36206 | 511 | 2026 | 0.982 | 0.883 | 1.000 | 0.990 |
| (b) LOGO Text2Video-Zero | Text2Video-Zero | other pair (Pair2) | 36206 | 511 | 1341 | 0.987 | 0.913 | 1.000 | 1.000 |
| (b) LOGO VideoCrafter2 | VideoCrafter2 | same pair (Pair1) | 36206 | 519 | 2026 | 0.967 | 0.873 | 0.992 | 0.961 |
| (b) LOGO VideoCrafter2 | VideoCrafter2 | other pair (Pair2) | 36206 | 519 | 1341 | 0.976 | 0.903 | 0.999 | 0.970 |
| (b) LOGO CogVideo | CogVideo | same pair (Pair2) | 36207 | 531 | 1341 | 0.982 | 0.911 | 0.498 | 0.500 |
| (b) LOGO CogVideo | CogVideo | other pair (Pair1) | 36207 | 531 | 2026 | 0.974 | 0.883 | 0.479 | 0.492 |
| (b) LOGO Mora | Mora | same pair (Pair2) | 36220 | 529 | 1341 | 0.900 | 0.832 | 0.581 | 0.500 |
| (b) LOGO Mora | Mora | other pair (Pair1) | 36220 | 529 | 2026 | 0.874 | 0.799 | 0.543 | 0.497 |
| (b) LOGO MuseV | MuseV | same pair (Pair2) | 36210 | 509 | 1341 | 0.619 | 0.570 | 0.999 | 0.996 |
| (b) LOGO MuseV | MuseV | other pair (Pair1) | 36210 | 509 | 2026 | 0.580 | 0.545 | 0.998 | 0.986 |
| (b) LOGO SVD | SVD | same pair (Pair2) | 36210 | 493 | 1341 | 0.601 | 0.560 | 0.999 | 0.872 |
| (b) LOGO SVD | SVD | other pair (Pair1) | 36210 | 493 | 2026 | 0.581 | 0.545 | 0.989 | 0.863 |
| (c) train Pair1 -> test Pair2 | Pair2 | Pair2 | 21094 | 2062 | 1341 | 0.770 | 0.701 | 0.860 | 0.503 |
| (c) train Pair2 -> test Pair1 | Pair1 | Pair1 | 18215 | 2053 | 2026 | 0.909 | 0.761 | 0.993 | 0.980 |

## m22: frozen CLIP, face-side floor

| row | held_out | definition | n_train | n_test_fake | n_test_real | clip_auc | meta_auc_n2 |
|---|---|---|---|---|---|---|---|
| random split | - | val+test roles | 7763.000 | 494 | 280 | 0.705 | 0.503 |
| LOMO blendface | blendface | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO blendface | blendface | exploratory (all-role fakes) | 7051.000 | 712 | 280 | 0.840 | 0.513 |
| LOMO e4s | e4s | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO e4s | e4s | exploratory (all-role fakes) | 7073.000 | 690 | 280 | 0.798 | 0.485 |
| LOMO facedancer | facedancer | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO facedancer | facedancer | exploratory (all-role fakes) | 7049.000 | 714 | 280 | 0.688 | 0.392 |
| LOMO faceswap | faceswap | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO faceswap | faceswap | exploratory (all-role fakes) | 7043.000 | 720 | 280 | 0.639 | 0.456 |
| LOMO fsgan | fsgan | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO fsgan | fsgan | exploratory (all-role fakes) | 7077.000 | 686 | 280 | 0.770 | 0.440 |
| LOMO inswap | inswap | prompt (val/test-role fakes) | 7099.000 | 219 | 280 | 0.553 | 0.515 |
| LOMO inswap | inswap | exploratory (all-role fakes) | 7099.000 | 883 | 280 | 0.571 | 0.484 |
| LOMO mobileswap | mobileswap | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO mobileswap | mobileswap | exploratory (all-role fakes) | 7044.000 | 719 | 280 | 0.692 | 0.385 |
| LOMO simswap | simswap | prompt (val/test-role fakes) | 7049.000 | 275 | 280 | 0.774 | 0.522 |
| LOMO simswap | simswap | exploratory (all-role fakes) | 7049.000 | 989 | 280 | 0.794 | 0.536 |
| LOMO sadtalker | sadtalker | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO sadtalker | sadtalker | exploratory (all-role fakes) | 7055.000 | 708 | 280 | 0.565 | 0.989 |
| LOMO wav2lip | wav2lip | prompt (val/test-role fakes) |  | 0 | 280 |  |  |
| LOMO wav2lip | wav2lip | exploratory (all-role fakes) | 7047.000 | 716 | 280 | 0.678 | 0.875 |
| LOMO audio-driven family | sadtalker+wav2lip | exploratory (all-role fakes) | 6339.000 | 1424 | 280 | 0.629 | 0.324 |

## m27: frozen CLIP, CoCoVideo / cross-dataset floor

| row | held_out | n_test_fake | n_test_real | clip_auc | clip_auc_lo | clip_auc_hi | meta_auc_n2 | meta_within_cv_n2 |
|---|---|---|---|---|---|---|---|---|
| (a) cross-dataset S-N2 scene pool -> CoCoVideo test | - | 1303 | 1268 | 0.583 | 0.561 | 0.607 | 0.501 |  |
| (a) per generator, CoCoVideo test | hailuo | 88 | 82 | 0.620 | 0.535 | 0.705 |  | 0.993 |
| (a) per generator, CoCoVideo test | jimeng | 101 | 99 | 0.553 | 0.476 | 0.628 |  | 0.530 |
| (a) per generator, CoCoVideo test | kling | 90 | 90 | 0.519 | 0.432 | 0.604 |  | 1.000 |
| (a) per generator, CoCoVideo test | luma | 98 | 93 | 0.633 | 0.547 | 0.705 |  | 0.993 |
| (a) per generator, CoCoVideo test | midjourney | 118 | 118 | 0.620 | 0.545 | 0.687 |  | 0.996 |
| (a) per generator, CoCoVideo test | pika | 95 | 95 | 0.671 | 0.596 | 0.747 |  | 1.000 |
| (a) per generator, CoCoVideo test | pixverse | 97 | 95 | 0.592 | 0.515 | 0.668 |  | 1.0 |
| (a) per generator, CoCoVideo test | runway | 97 | 77 | 0.591 | 0.506 | 0.671 |  | 0.993 |
| (a) per generator, CoCoVideo test | seedance | 115 | 110 | 0.671 | 0.604 | 0.739 |  | 0.995 |
| (a) per generator, CoCoVideo test | sora | 101 | 107 | 0.601 | 0.526 | 0.676 |  | 0.997 |
| (a) per generator, CoCoVideo test | veo | 85 | 85 | 0.602 | 0.510 | 0.684 |  | 1.000 |
| (a) per generator, CoCoVideo test | vidu | 115 | 114 | 0.480 | 0.408 | 0.554 |  | 1.0 |
| (a) per generator, CoCoVideo test | vivago | 103 | 103 | 0.523 | 0.439 | 0.599 |  | 0.995 |
| (b) random grouped split inside CoCoVideo | - | 1303 | 1268 | 0.804 | 0.786 | 0.821 | 0.967 |  |
| (c) LOGO | hailuo | 1000 | 967 | 0.854 | 0.838 | 0.871 | 0.972 | 0.993 |
| (c) LOGO | jimeng | 1000 | 975 | 0.719 | 0.696 | 0.742 | 0.488 | 0.530 |
| (c) LOGO | kling | 1000 | 1000 | 0.514 | 0.490 | 0.539 | 0.997 | 1.000 |
| (c) LOGO | luma | 1000 | 959 | 0.854 | 0.838 | 0.871 | 0.985 | 0.993 |
| (c) LOGO | midjourney | 1000 | 1000 | 0.833 | 0.815 | 0.852 | 0.986 | 0.996 |
| (c) LOGO | pika | 1000 | 1000 | 0.791 | 0.773 | 0.810 | 1.000 | 1.000 |
| (c) LOGO | pixverse | 1000 | 957 | 0.863 | 0.847 | 0.878 | 0.979 | 1.0 |
| (c) LOGO | runway | 1000 | 827 | 0.812 | 0.793 | 0.832 | 0.984 | 0.993 |
| (c) LOGO | seedance | 1000 | 970 | 0.907 | 0.895 | 0.920 | 0.982 | 0.995 |
| (c) LOGO | sora | 971 | 1000 | 0.806 | 0.787 | 0.824 | 0.979 | 0.997 |
| (c) LOGO | veo | 1000 | 995 | 0.931 | 0.921 | 0.942 | 0.985 | 1.000 |
| (c) LOGO | vidu | 1000 | 990 | 0.533 | 0.507 | 0.558 | 0.0 | 1.0 |
| (c) LOGO | vivago | 1000 | 1000 | 0.656 | 0.633 | 0.680 | 0.876 | 0.995 |
