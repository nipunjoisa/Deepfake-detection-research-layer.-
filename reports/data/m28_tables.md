### CoCoVideo-26K

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| CoCoVideo test split | 0.522 [0.50, 0.54] | 0.539 [0.52, 0.56] | 0.609 [0.59, 0.63] | 0.529 [0.51, 0.55] | 0.583 / 0.577 / 0.585 | 0.952 | 1303 / 1268 |
| primary hold-out Jimeng | 0.561 [0.53, 0.59] | 0.590 [0.57, 0.61] | 0.586 [0.56, 0.61] | 0.566 [0.54, 0.59] | 0.556 / 0.533 / 0.563 | 0.530 | 1000 / 975 |
| exploratory hold-out Vivago | 0.527 [0.50, 0.55] | 0.565 [0.54, 0.59] | 0.552 [0.53, 0.58] | 0.556 [0.53, 0.58] | 0.540 / 0.548 / 0.545 | 0.995 | 1000 / 1000 |

Detection at the model's own 95%-real-TPR threshold (r2): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| CoCoVideo test split | 0.42 / 0.39 | 0.52 / 0.46 | 0.06 / 0.04 | 0.54 / 0.51 |
| primary hold-out Jimeng | 0.69 / 0.59 | 0.82 / 0.70 | 0.05 / 0.04 | 0.82 / 0.77 |
| exploratory hold-out Vivago | 0.03 / 0.03 | 0.05 / 0.04 | 0.06 / 0.04 | 0.05 / 0.04 |

Duration-stratified AUC (r2; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| CoCoVideo test split | 0.509 [0.49, 0.53] (1 bins) | 0.525 [0.50, 0.55] (1 bins) | 0.602 [0.58, 0.62] (1 bins) | 0.514 [0.49, 0.54] (1 bins) | 0.576 [0.55, 0.60] (1 bins) |
| primary hold-out Jimeng | 0.562 [0.54, 0.59] (1 bins) | 0.591 [0.57, 0.62] (1 bins) | 0.587 [0.56, 0.61] (1 bins) | 0.567 [0.54, 0.59] (1 bins) | 0.557 [0.53, 0.58] (1 bins) |
| exploratory hold-out Vivago | 0.527 [0.50, 0.55] (1 bins) | 0.565 [0.54, 0.59] (1 bins) | 0.552 [0.53, 0.58] (1 bins) | 0.556 [0.53, 0.58] (1 bins) | 0.540 [0.52, 0.57] (1 bins) |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| CoCoVideo test split | 0.547 [0.53, 0.57] | 0.592 [0.57, 0.61] | 0.621 [0.60, 0.64] | 0.590 [0.57, 0.61] | 0.641 / 0.574 / 0.638 | 0.998 | 1303 / 1268 |
| primary hold-out Jimeng | 0.579 [0.55, 0.60] | 0.617 [0.59, 0.64] | 0.595 [0.57, 0.62] | 0.609 [0.59, 0.63] | 0.604 / 0.533 / 0.605 | 0.998 | 1000 / 975 |
| exploratory hold-out Vivago | 0.509 [0.48, 0.54] | 0.497 [0.47, 0.52] | 0.522 [0.50, 0.55] | 0.514 [0.49, 0.54] | 0.544 / 0.523 / 0.546 | 1.000 | 1000 / 1000 |

Detection at the model's own 95%-real-TPR threshold (r1): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| CoCoVideo test split | 0.40 / 0.33 | 0.35 / 0.19 | 0.10 / 0.07 | 0.44 / 0.30 |
| primary hold-out Jimeng | 0.67 / 0.56 | 0.58 / 0.42 | 0.18 / 0.14 | 0.54 / 0.39 |
| exploratory hold-out Vivago | 0.02 / 0.02 | 0.01 / 0.01 | 0.06 / 0.06 | 0.06 / 0.05 |

Duration-stratified AUC (r1; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| CoCoVideo test split | 0.535 [0.51, 0.56] (1 bins) | 0.578 [0.55, 0.60] (1 bins) | 0.612 [0.59, 0.63] (1 bins) | 0.578 [0.55, 0.60] (1 bins) | 0.633 [0.61, 0.66] (1 bins) |
| primary hold-out Jimeng | 0.580 [0.55, 0.61] (1 bins) | 0.617 [0.59, 0.64] (1 bins) | 0.595 [0.57, 0.62] (1 bins) | 0.610 [0.59, 0.63] (1 bins) | 0.605 [0.58, 0.63] (1 bins) |
| exploratory hold-out Vivago | 0.509 [0.48, 0.54] (1 bins) | 0.497 [0.47, 0.52] (1 bins) | 0.522 [0.50, 0.55] (1 bins) | 0.514 [0.49, 0.54] (1 bins) | 0.544 [0.52, 0.57] (1 bins) |

### DF26 open-weight generators (each vs the 271 DF26 reals)

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.462 [0.41, 0.51] | 0.507 [0.45, 0.55] | 0.417 [0.37, 0.47] | 0.442 [0.39, 0.49] | 0.445 / 0.445 / 0.475 | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.607 [0.56, 0.66] | 0.739 [0.70, 0.78] | 0.581 [0.53, 0.63] | 0.772 [0.74, 0.81] | 0.576 / 0.610 / 0.631 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.501 [0.45, 0.55] | 0.534 [0.49, 0.58] | 0.533 [0.49, 0.58] | 0.528 [0.48, 0.58] | 0.531 / 0.529 / 0.539 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.464 [0.41, 0.51] | 0.394 [0.35, 0.44] | 0.418 [0.38, 0.47] | 0.386 [0.34, 0.43] | 0.456 / 0.400 / 0.498 | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.501 [0.45, 0.55] | 0.583 [0.53, 0.63] | 0.610 [0.56, 0.66] | 0.570 [0.52, 0.62] | 0.521 / 0.587 / 0.567 | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.602 [0.55, 0.65] | 0.619 [0.57, 0.66] | 0.600 [0.56, 0.65] | 0.649 [0.60, 0.70] | 0.487 / 0.522 / 0.578 | 1.000 | 271 / 271 |
| all 6 pooled | 0.523 [0.49, 0.56] | 0.563 [0.53, 0.60] | 0.527 [0.49, 0.56] | 0.558 [0.52, 0.60] | 0.502 / 0.516 / 0.548 | 1.000 | 1626 / 271 |

Detection at the model's own 95%-real-TPR threshold (r2): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.01 / 0.00 | 0.01 / 0.00 | 0.03 / 0.05 | 0.04 / 0.11 |
| HunyuanVideo_1.5_14b_t2v | 0.07 / 0.00 | 0.17 / 0.00 | 0.11 / 0.05 | 0.29 / 0.11 |
| LTX_2.3_distilled_i2v | 0.01 / 0.00 | 0.00 / 0.00 | 0.06 / 0.05 | 0.12 / 0.11 |
| LTX_2.3_distilled_t2v | 0.00 / 0.00 | 0.00 / 0.00 | 0.01 / 0.05 | 0.00 / 0.11 |
| Wan_2.2_14b_i2v | 0.01 / 0.00 | 0.00 / 0.00 | 0.13 / 0.05 | 0.14 / 0.11 |
| Wan_2.2_14b_t2v | 0.05 / 0.00 | 0.04 / 0.00 | 0.11 / 0.05 | 0.19 / 0.11 |
| all 6 pooled | 0.03 / 0.00 | 0.04 / 0.00 | 0.08 / 0.05 | 0.13 / 0.11 |

Duration-stratified AUC (r2; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.462 [0.41, 0.51] (1 bins) | 0.507 [0.45, 0.55] (1 bins) | 0.417 [0.37, 0.47] (1 bins) | 0.442 [0.39, 0.49] (1 bins) | 0.445 [0.39, 0.49] (1 bins) |
| HunyuanVideo_1.5_14b_t2v | 0.607 [0.56, 0.66] (1 bins) | 0.739 [0.70, 0.78] (1 bins) | 0.581 [0.53, 0.63] (1 bins) | 0.772 [0.74, 0.81] (1 bins) | 0.576 [0.53, 0.62] (1 bins) |
| LTX_2.3_distilled_i2v | 0.501 [0.45, 0.55] (1 bins) | 0.534 [0.49, 0.58] (1 bins) | 0.533 [0.49, 0.58] (1 bins) | 0.528 [0.48, 0.58] (1 bins) | 0.531 [0.48, 0.58] (1 bins) |
| LTX_2.3_distilled_t2v | 0.464 [0.41, 0.51] (1 bins) | 0.394 [0.35, 0.44] (1 bins) | 0.418 [0.38, 0.47] (1 bins) | 0.386 [0.34, 0.43] (1 bins) | 0.456 [0.41, 0.51] (1 bins) |
| Wan_2.2_14b_i2v | 0.501 [0.45, 0.55] (1 bins) | 0.583 [0.53, 0.63] (1 bins) | 0.610 [0.56, 0.66] (1 bins) | 0.570 [0.52, 0.62] (1 bins) | 0.521 [0.47, 0.57] (1 bins) |
| Wan_2.2_14b_t2v | 0.602 [0.55, 0.65] (1 bins) | 0.619 [0.57, 0.66] (1 bins) | 0.600 [0.56, 0.65] (1 bins) | 0.649 [0.60, 0.70] (1 bins) | 0.487 [0.43, 0.53] (1 bins) |
| all 6 pooled | 0.523 [0.49, 0.56] (1 bins) | 0.563 [0.53, 0.60] (1 bins) | 0.527 [0.49, 0.56] (1 bins) | 0.558 [0.52, 0.60] (1 bins) | 0.502 [0.46, 0.54] (1 bins) |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.431 [0.38, 0.48] | 0.444 [0.39, 0.49] | 0.416 [0.37, 0.47] | 0.448 [0.40, 0.50] | 0.441 / 0.441 / 0.466 | 1.000 | 271 / 271 |
| HunyuanVideo_1.5_14b_t2v | 0.557 [0.51, 0.61] | 0.610 [0.56, 0.66] | 0.604 [0.55, 0.65] | 0.781 [0.74, 0.82] | 0.576 / 0.609 / 0.619 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_i2v | 0.480 [0.43, 0.53] | 0.482 [0.43, 0.53] | 0.529 [0.48, 0.58] | 0.523 [0.47, 0.57] | 0.541 / 0.502 / 0.545 | 1.000 | 271 / 271 |
| LTX_2.3_distilled_t2v | 0.406 [0.36, 0.45] | 0.304 [0.26, 0.35] | 0.399 [0.35, 0.45] | 0.368 [0.32, 0.41] | 0.360 / 0.327 / 0.393 | 1.000 | 271 / 271 |
| Wan_2.2_14b_i2v | 0.500 [0.45, 0.55] | 0.570 [0.52, 0.62] | 0.688 [0.65, 0.73] | 0.606 [0.56, 0.65] | 0.572 / 0.615 / 0.613 | 1.000 | 271 / 271 |
| Wan_2.2_14b_t2v | 0.627 [0.58, 0.67] | 0.559 [0.51, 0.61] | 0.583 [0.54, 0.63] | 0.639 [0.59, 0.69] | 0.465 / 0.477 / 0.549 | 1.000 | 271 / 271 |
| all 6 pooled | 0.500 [0.46, 0.54] | 0.495 [0.46, 0.53] | 0.537 [0.50, 0.57] | 0.561 [0.53, 0.60] | 0.493 / 0.495 / 0.531 | 1.000 | 1626 / 271 |

Detection at the model's own 95%-real-TPR threshold (r1): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.00 / 0.00 | 0.00 / 0.00 | 0.03 / 0.03 | 0.05 / 0.11 |
| HunyuanVideo_1.5_14b_t2v | 0.04 / 0.00 | 0.04 / 0.00 | 0.13 / 0.03 | 0.33 / 0.11 |
| LTX_2.3_distilled_i2v | 0.00 / 0.00 | 0.00 / 0.00 | 0.05 / 0.03 | 0.12 / 0.11 |
| LTX_2.3_distilled_t2v | 0.00 / 0.00 | 0.00 / 0.00 | 0.01 / 0.03 | 0.00 / 0.11 |
| Wan_2.2_14b_i2v | 0.00 / 0.00 | 0.00 / 0.00 | 0.16 / 0.03 | 0.17 / 0.11 |
| Wan_2.2_14b_t2v | 0.03 / 0.00 | 0.01 / 0.00 | 0.10 / 0.03 | 0.16 / 0.11 |
| all 6 pooled | 0.01 / 0.00 | 0.01 / 0.00 | 0.08 / 0.03 | 0.14 / 0.11 |

Duration-stratified AUC (r1; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| HunyuanVideo_1.5_14b_i2v | 0.431 [0.38, 0.48] (1 bins) | 0.444 [0.39, 0.49] (1 bins) | 0.416 [0.37, 0.47] (1 bins) | 0.448 [0.40, 0.50] (1 bins) | 0.441 [0.39, 0.49] (1 bins) |
| HunyuanVideo_1.5_14b_t2v | 0.557 [0.51, 0.61] (1 bins) | 0.610 [0.56, 0.66] (1 bins) | 0.604 [0.55, 0.65] (1 bins) | 0.781 [0.74, 0.82] (1 bins) | 0.576 [0.53, 0.62] (1 bins) |
| LTX_2.3_distilled_i2v | 0.480 [0.43, 0.53] (1 bins) | 0.482 [0.43, 0.53] (1 bins) | 0.529 [0.48, 0.58] (1 bins) | 0.523 [0.47, 0.57] (1 bins) | 0.541 [0.49, 0.59] (1 bins) |
| LTX_2.3_distilled_t2v | 0.406 [0.36, 0.45] (1 bins) | 0.304 [0.26, 0.35] (1 bins) | 0.399 [0.35, 0.45] (1 bins) | 0.368 [0.32, 0.41] (1 bins) | 0.360 [0.31, 0.41] (1 bins) |
| Wan_2.2_14b_i2v | 0.500 [0.45, 0.55] (1 bins) | 0.570 [0.52, 0.62] (1 bins) | 0.688 [0.65, 0.73] (1 bins) | 0.606 [0.56, 0.65] (1 bins) | 0.572 [0.52, 0.62] (1 bins) |
| Wan_2.2_14b_t2v | 0.627 [0.58, 0.67] (1 bins) | 0.559 [0.51, 0.61] (1 bins) | 0.583 [0.54, 0.63] (1 bins) | 0.639 [0.59, 0.69] (1 bins) | 0.465 [0.42, 0.51] (1 bins) |
| all 6 pooled | 0.500 [0.46, 0.54] (1 bins) | 0.495 [0.46, 0.53] (1 bins) | 0.537 [0.50, 0.57] (1 bins) | 0.561 [0.53, 0.60] (1 bins) | 0.493 [0.45, 0.53] (1 bins) |

### DF26 closed-source generators (evaluation only)

**r2 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| Grok_Imagine | 0.858 [0.82, 0.89] | 0.720 [0.67, 0.77] | 0.401 [0.35, 0.46] | 0.519 [0.47, 0.57] | 0.321 / 0.280 / 0.316 | 1.000 | 199 / 271 |
| Kling_3.0 | 0.689 [0.64, 0.74] | 0.665 [0.61, 0.71] | 0.369 [0.32, 0.42] | 0.476 [0.42, 0.53] | 0.353 / 0.254 / 0.310 | 1.000 | 198 / 271 |
| Veo_3.1 | 0.718 [0.67, 0.76] | 0.702 [0.65, 0.75] | 0.370 [0.32, 0.42] | 0.555 [0.50, 0.61] | 0.351 / 0.234 / 0.374 | 0.984 | 200 / 271 |
| Wan_2.6 | 0.622 [0.57, 0.67] | 0.637 [0.58, 0.69] | 0.532 [0.48, 0.58] | 0.581 [0.53, 0.63] | 0.533 / 0.331 / 0.574 | 0.785 | 197 / 271 |
| all 4 pooled | 0.722 [0.69, 0.75] | 0.681 [0.65, 0.71] | 0.418 [0.38, 0.46] | 0.533 [0.49, 0.57] | 0.389 / 0.275 / 0.393 | 0.936 | 794 / 271 |

Detection at the model's own 95%-real-TPR threshold (r2): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| Grok_Imagine | 0.24 / 0.00 | 0.10 / 0.00 | 0.03 / 0.05 | 0.08 / 0.11 |
| Kling_3.0 | 0.05 / 0.00 | 0.06 / 0.00 | 0.02 / 0.05 | 0.07 / 0.11 |
| Veo_3.1 | 0.09 / 0.00 | 0.09 / 0.00 | 0.00 / 0.05 | 0.08 / 0.11 |
| Wan_2.6 | 0.04 / 0.00 | 0.04 / 0.00 | 0.05 / 0.05 | 0.14 / 0.11 |
| all 4 pooled | 0.10 / 0.00 | 0.07 / 0.00 | 0.02 / 0.05 | 0.09 / 0.11 |

Duration-stratified AUC (r2; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| Grok_Imagine | – | – | – | – | – |
| Kling_3.0 | – | – | – | – | – |
| Veo_3.1 | – | – | – | – | – |
| Wan_2.6 | – | – | – | – | – |
| all 4 pooled | 0.724 [0.69, 0.76] (1 bins) | 0.674 [0.64, 0.71] (1 bins) | 0.434 [0.39, 0.48] (1 bins) | 0.527 [0.49, 0.57] (1 bins) | 0.403 [0.36, 0.44] (1 bins) |

**r1 pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene / face / joint | metadata-only | n fake / real |
|---|---|---|---|---|---|---|---|
| Grok_Imagine | 0.846 [0.81, 0.88] | 0.518 [0.46, 0.57] | 0.370 [0.32, 0.42] | 0.510 [0.46, 0.56] | 0.267 / 0.296 / 0.277 | 1.000 | 199 / 271 |
| Kling_3.0 | 0.586 [0.53, 0.64] | 0.436 [0.38, 0.49] | 0.307 [0.26, 0.36] | 0.412 [0.36, 0.46] | 0.209 / 0.258 / 0.180 | 1.000 | 198 / 271 |
| Veo_3.1 | 0.660 [0.61, 0.71] | 0.530 [0.48, 0.58] | 0.292 [0.24, 0.34] | 0.530 [0.48, 0.58] | 0.272 / 0.218 / 0.307 | 0.993 | 200 / 271 |
| Wan_2.6 | 0.588 [0.53, 0.63] | 0.526 [0.47, 0.58] | 0.496 [0.44, 0.55] | 0.558 [0.51, 0.61] | 0.500 / 0.349 / 0.549 | 0.877 | 197 / 271 |
| all 4 pooled | 0.670 [0.64, 0.70] | 0.503 [0.46, 0.54] | 0.366 [0.33, 0.40] | 0.502 [0.46, 0.54] | 0.312 / 0.280 / 0.328 | 0.969 | 794 / 271 |

Detection at the model's own 95%-real-TPR threshold (r1): fake detection rate / real FPR (threshold: Run C 0.49, Run C2 0.42, Run D 0.27, Run E 0.40)

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) |
|---|---|---|---|---|
| Grok_Imagine | 0.17 / 0.00 | 0.02 / 0.00 | 0.03 / 0.03 | 0.10 / 0.11 |
| Kling_3.0 | 0.04 / 0.00 | 0.01 / 0.00 | 0.01 / 0.03 | 0.04 / 0.11 |
| Veo_3.1 | 0.07 / 0.00 | 0.01 / 0.00 | 0.00 / 0.03 | 0.09 / 0.11 |
| Wan_2.6 | 0.01 / 0.00 | 0.01 / 0.00 | 0.06 / 0.03 | 0.15 / 0.11 |
| all 4 pooled | 0.07 / 0.00 | 0.01 / 0.00 | 0.02 / 0.03 | 0.09 / 0.11 |

Duration-stratified AUC (r1; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): 

| set | Run C (scene) | Run C2 (scene, lr 1e-3) | Run D (face) | Run E (joint) | probe scene |
|---|---|---|---|---|---|
| Grok_Imagine | – | – | – | – | – |
| Kling_3.0 | – | – | – | – | – |
| Veo_3.1 | – | – | – | – | – |
| Wan_2.6 | – | – | – | – | – |
| all 4 pooled | 0.674 [0.64, 0.71] (1 bins) | 0.494 [0.45, 0.53] (1 bins) | 0.390 [0.35, 0.43] (1 bins) | 0.495 [0.46, 0.53] (1 bins) | 0.326 [0.29, 0.36] (1 bins) |
