# m32 — PEFT selection for Phase 3: LayerNorm-only vs Effort/SVD vs DevFD at their own learning rates (PRELIMINARY)

**Status: STOPPED EARLY by the user on 2026-10-25 15:30 (Prompt 36 interrupted). The rule in section 0 was committed (43b6709) before any run; it has NOT been applied: only one run finished training and nothing was evaluated, so the rule cannot decide anything yet.**

## 0. Pre-registered selection rule (written 2026-10-25, before step 1 runs)
**The Phase 3 method is the variant with the highest mean validation AUC across its completed seeds, each variant taken at its own best learning rate; ties go to the fewest trainable parameters.**

Operational details fixed now so the outcome cannot be steered afterwards:
1. *Validation AUC* = the best-checkpoint clean AUC on the fixed 1,000-clip seen-distribution validation subset (the same subset in every run; seeds >= 1 use `eval.val_seed=0`), as logged by the trainer (`best.json`), 1,000 steps x 4 clips, batch 4, fp32.
2. *Own best learning rate*: for each variant the lr with the higher validation AUC at seed 0 among the values tried: LayerNorm-only {1e-4 (m25), 1e-3 (this report)}, Effort {1e-4 (m25), 1e-3 (m29)}, DevFD {1e-4 (m25), 3e-4 (this report)}. DevFD 1e-3 is not tried (it did not learn in the m20 smoke test). If the two seed-0 values differ by less than the tie width below, the lower lr is not preferred; the higher validation AUC still decides, however small the difference.
3. *Mean across seeds* = arithmetic mean of the validation AUC over the seeds completed for that variant at its chosen lr (seed 0 plus seed 1 where it was run). If the variants have different numbers of completed seeds, the rule is applied to the means as they are and the report says so plainly; if that makes the outcome depend on the unequal seed counts (i.e. the ordering of the means could flip within the observed seed-to-seed spread of the completed seeds), the report says **the rule cannot yet decide**.
4. *Tie*: two variants are tied if their mean validation AUCs differ by **less than 0.005** (about the largest seed-to-seed validation difference seen so far, LayerNorm-only 0.848 vs 0.842 in m29; this width is my operationalisation of "tie", chosen before the new runs). A tie goes to the variant with fewer trainable parameters (LayerNorm-only 40,449 < Effort 74,289 < DevFD 1,475,073).
5. The three evaluation sets (test_seen 3,000, Mora hold-out 5,341, balanced 3,000) are **reported only and never used to choose**; neither is training loss nor speed.
6. Budget: 8 hours from the first m32 run; a run is only started if at least 2 hours remain. The order is fixed: (1) LayerNorm-only lr 1e-3 seed 0; (2) DevFD lr 3e-4 seed 0; (3) LayerNorm-only lr 1e-3 seed 1; (4) Effort lr 1e-3 seed 1; (5) DevFD at its chosen lr seed 1. Runs that do not fit are not run.

## 1-4. Results, selection outcome, slow-mode shares, caveats
Completed before the stop (training only; the evaluation was killed, no evaluation file exists):

| Run | Variant, lr, seed | Trainable | Validation AUC at steps 250 / 500 / 750 / 1000 (best = step 1000) | Steps / compute time in GPU slow mode | Training wall |
|---|---|---|---|---|---|
| m32_ln_lr1e-3 | LayerNorm-only, lr 1e-3, seed 0 | 40,449 | 0.8444 / 0.8769 / 0.8859 / **0.8874** | 1000 0.455 0.76 23.2 74.5 | |

(Last line of the numbers above: steps, share of steps in slow mode, share of compute time in slow mode, median img/s, training minutes. Times are not comparable between runs.) For reference, the earlier seed-0 validation AUCs at 1,000 steps: LayerNorm-only lr 1e-4 0.8478 (seed 1: 0.8424), Effort lr 1e-4 0.8277, Effort lr 1e-3 0.8760, DevFD lr 1e-4 0.8979, DevFD matched 0.8748.

Not run: DevFD lr 3e-4 (seed 0), LayerNorm-only lr 1e-3 seed 1, Effort lr 1e-3 seed 1, DevFD seed 1. No run was started after the stop. Nothing else in this skeleton is a result; all PRELIMINARY.
