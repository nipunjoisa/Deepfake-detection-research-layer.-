# m34: Layer 1 final configuration (Prompt 38 step 1) — decided before any seed run

**Decision: Effort/SVD (Run G).** Config: `configs/layer1_final.yaml` (identical to `configs/train/p33_runG.yaml` apart from the name and a pinned validation seed).

## Rule applied
Compare the best-checkpoint mean validation AUC (mean of the three seen-distribution validation AUCs: GenVidBench 800, CoCoVideo 800, face 241 clips) of the two seed-0 runs; choose the higher; if they differ by less than 0.005, choose LayerNorm-only (fewer parameters).

| run | PEFT | trainable | best step | GenVidBench | CoCoVideo | face | **mean validation AUC** |
|---|---|---|---|---|---|---|---|
| Run F (`runs/p32_F_joint3/best.json`) | LayerNorm-only, lr 1e-3 | 40,449 | 6000 | 0.9288 | 0.8188 | 0.6998 | **0.8158** |
| Run G (`runs/p33_G_effort/best.json`) | Effort/SVD (rank 767 + 1), lr 1e-3 | 74,289 | 6000 | 0.9342 | 0.8685 | 0.7603 | **0.8543** |

Difference 0.0385, above the 0.005 tie width, so there is no tie: **Effort/SVD is chosen**. Everything else in the configuration (data mix 3 GenVidBench + 3 CoCoVideo + 2 face clips per step, Mora, Jimeng and simswap held out, live degradation p = 0.5, cosine schedule with 300 warm-up steps, 6,000 steps, AdamW weight decay 0.01, lr 1e-3 for the adapted parameters and the head, validation every 1,000 steps, checkpoint every 250, auto-resume up to 3 times) is the Run F / Run G protocol.

## What this simplifies, and what played no part
- This **simplifies the pre-registered rule** (m32, commit 43b6709: highest mean validation AUC across seeds at each method's best learning rate, ties to fewest parameters) because of the deadline: the choice uses one seed per method and one learning rate (1e-3), not a seed mean at each method's best learning rate, and the m32 runs never completed.
- **The test, hold-out and DF26 sets played no part in the choice.** The decision uses only the two best.json validation numbers above, by the rule written down before this commit. For transparency: the held-out results of Run F and Run G already existed in m33 and are not used here; they point both ways (Effort is better on the held-out CoCoVideo generator Jimeng and the face hold-out, LayerNorm-only is better on the held-out GenVidBench generator Mora and on closed-source DF26). Two more seeds of the chosen configuration will show how much of those gaps is seed variation.

## Next
Seeds 1 and 2 of this configuration (one after the other), each evaluated on the core sets; validation subsets pinned to the seed-0 draw (`eval.val_seed: 0`).
