# m39: adoption ruling for the 12,000-step run (Prompt 39 step 1)

Rule, applied as given and not altered: adopt the long run iff (a) its mean validation AUC exceeds the 6k three-seed mean by more than 0.01, and (b) it is not more than 0.02 worse than the 6k mean on each of the Mora, Jimeng and simswap hold-outs.

**Provenance of the rule.** The rule reached me in the Prompt 39 text, after the 12k results (m36) existed. A search of the repo (reports, configs, docs, commit history up to `5544df1`) finds no earlier record of it, so I cannot confirm from the repo that it was committed before the run. It is applied here as the user stated it; the numbers below would not change the outcome under any of the readings I checked (see "Readings of (b)").

Sources: `runs/p36_long_s0/best.json` (checkpoint step 10000), `runs/p33_G_effort`, `p34_L1_s1`, `p34_L1_s2` `best.json`, `reports/data/m35_agg.json`, `runs/p36_long_s0/eval_core.json`, `reports/data/m36_xdata.json`. Exact values, all r2 unless stated.

| condition | 12k (step 10000, 1 seed) | 6k three-seed mean (seeds 0 / 1 / 2) | difference | requirement | result |
|---|---|---|---|---|---|
| (a) mean validation AUC (best checkpoint; mean of the 3 domain AUCs) | 0.87998 | 0.84732 (0.85431 / 0.84700 / 0.84064) | **+0.03267** | > +0.010 | **PASS** |
| (b1) Mora hold-out AUC, r2 | **0.93069** [0.924, 0.937] | 0.92778 (0.90727 / 0.92884 / 0.94723) | **+0.00291** | ≥ −0.020 | **PASS** |
| (b2) Jimeng hold-out AUC, r2 | 0.84448 | 0.81615 (0.81373 / 0.82514 / 0.80959) | +0.02832 | ≥ −0.020 | **PASS** |
| (b3) simswap hold-out AUC, r2 | 0.85365 | 0.81841 (0.82130 / 0.81547 / 0.81847) | +0.03524 | ≥ −0.020 | **PASS** |

**Mora hold-out, r2, step-10000 checkpoint: 0.9307. 6k three-seed Mora mean: 0.9278. delta = +0.0029.**

## Readings of (b)
The rule does not say which pixel recipe. The other recipe also passes: Mora r1 0.82250 vs 6k mean 0.83779 (−0.01529, PASS, the closest to the limit); Jimeng r1 0.82612 vs 0.81880 (+0.00732, PASS). Against the worst 6k seed instead of the mean, Mora r2 is +0.0234 and r1 +0.0429. The Mora delta is far inside the 6k seed spread (0.907 to 0.947), so it says "not worse", not "better".

## Ruling
**All four conditions pass: adopt the 12k run** (best checkpoint, step 10000). Consequences carried out in m40: calibration and unseen-content fit redone on this checkpoint with the 6k fit's validation sets and settings, 800-video `dfd.infer` comparison redone, freeze and tag `layer1-v1`.

What the ruling does not say: the 12k result is one seed. Condition (a) compares one 12k number with a three-seed mean; the 6k seed spread of validation AUC is 0.0137 (0.8406 to 0.8543), so a +0.033 gap is more than twice that spread but the 12k seed variation is unknown. Closed-source DF26 stays near chance and Jimeng-real false positives are higher (m36).
