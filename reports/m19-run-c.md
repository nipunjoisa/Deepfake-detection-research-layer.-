# M19: Run C, the first r2 baseline (LayerNorm-only CLIP ViT-B/16 on N2 re-encoded S-N2, Mora held out)

Date: 2026-10-23. Machine: MacBook (Apple M5, MPS, fp32), AC power, lid open, `caffeinate -i -s`. **Every number is PRELIMINARY: single seed (0), GenVidBench only, no face data.** Pre-registration of the hold-out: commit **`e0d55f5`** (reports/m18-n2-floor.md section 5), made before any r2 training. Run data (not in git): `$DFD_DATA_ROOT/runs/p24_C_r2_mora/`; evaluation JSON copied to `reports/data/m19_eval_runC_r2_mora.json`.

## 1. Setup
- Same configuration as Runs A and B (`configs/train/p20_holdout.yaml`): LayerNorm-only PEFT + linear head (40,449 trainable), fp32, MPS, 8 clips (64 images) per step, AdamW (LayerNorm 1e-4, head 1e-3, weight decay 0.01), 300 warmup steps then cosine to 0, live degradation p = 0.5, 4 real + 4 fake per batch with fakes uniform over the training generators, seed 0, fixed seen-val subset of 3,000 clips every 500 steps (degraded variants on a fixed 500-clip part), best checkpoint by clean seen-val AUC only; the hold-out was never used for selection.
- Data: `manifests/n2.parquet` (recipe r2), split `splits/holdout_r2_primary.csv.gz`: trained on the S-N2 train role minus every Mora video: **36,145 clips** (36,221 train-role rows minus 75 videos that have a constant frame after the re-encode, removed by the trainer's blank filter; the 238 r1 blank-frame videos were already `excluded_blank`). 7 training generators (ModelScope, Pika, Text2Video-Zero, VideoCrafter2, CogVideo, MuseV, SVD) + Vript and HD-VG reals. `data.recipe = r2`, so the fixed degraded copies are made from r2 pixels (`eval_degraded/r2/`).
- **Steps:** planned from the measured throughput: first 100 steps median 2.47 s per step (25.95 img/s); budget 8,700 s with about 665 s per validation -> **2,000 steps** (4 validations; projected 7,652 s). Wall time 00:55 to 03:03 (**2 h 08 min**), one attempt, no retries. Median step 2.44 s (26.2 img/s); every batch had exactly 4 fakes. Evaluation: 03:04 to 04:13 (1 h 09 min, 70 to 78 img/s on the large sets).

## 2. Curves
| step | val AUC clean (n = 3,000) | jpeg / blur / noise / resize (n = 500) | metadata-only reference (val) |
|---|---|---|---|
| 500 | 0.856 | 0.860 / 0.851 / 0.852 / 0.857 | 1.000 |
| 1,000 | 0.876 | 0.870 / 0.866 / 0.871 / 0.876 | 1.000 |
| 1,500 | 0.882 | 0.872 / 0.872 / 0.874 / 0.882 | 1.000 |
| 2,000 | **0.883** (best) | 0.873 / 0.873 / 0.874 / 0.884 | 1.000 |
Training loss (250-step means): 0.649, 0.522, 0.460, 0.427, 0.426, 0.425, 0.444, 0.409. Higher than the r1 runs at the same stage (Run B: 0.272 at steps 1,751 to 2,000), i.e. the r2 training task is harder.

## 3. Evaluation (best checkpoint, step 2,000)
AUC and balanced accuracy (logit 0) with bootstrap 95% CIs (1,000 resamples, seed 0); metadata-only = 5-fold CV gradient-boosted trees on each set's own file metadata (r2 sets: the re-encoded files' width, height, duration, bitrate; fps and codec constant).

| set | pixels | n (fake / real) | AUC [95% CI] | bal. acc. | metadata-only AUC |
|---|---|---|---|---|---|
| (a) test_seen (S-N2, Mora excluded) | r2 | 3,586 / 3,367 | 0.887 [0.879, 0.894] | 0.827 | 1.000 |
| (b) **hold-out: 4,000 Mora + 1,341 test HD-VG** | **r2** | 4,000 / 1,341 | **0.942** [0.936, 0.948] | 0.868 | 0.998 |
| (b) hold-out, leak-free subset | r2 | 529 / 1,341 | 0.944 [0.932, 0.955] | 0.874 | 0.998 |
| (b) **same videos** | **r1 (original files)** | 4,000 / 1,341 | **0.934** [0.927, 0.941] | 0.850 | 1.000 |
| (b) same, leak-free subset | r1 | 529 / 1,341 | 0.935 [0.922, 0.947] | 0.859 | 1.000 |
| (c) balanced random-test subsample (Prompt 20's 3,000) | r2 | 1,500 / 1,499 | 0.885 [0.873, 0.898] | 0.828 | 0.999 |
| (c) same videos | r1 | 1,500 / 1,499 | 0.869 [0.856, 0.883] | 0.823 | 1.000 |
| (g) frozen N2 floor, LOGO Mora vs same-pair reals (m18) | r2 | 529 / 1,341 | 0.900 | 0.832 | 0.581 (trained without Mora) |

Run A / Run B on the same balanced subsample (r1-trained, m14): r1 0.976 / 0.939, re-encoded 0.841 / 0.843.

(d) **Open world** (threshold = 95% real TPR on the fixed seen-val subset, r2 pixels; achieved 0.950): false-positive rate on test-split Vript reals 6.3% (r2 and r1 alike).
| generator (n) | r2: detection rate | r2: AUC vs test Vript | r1: detection rate | r1: AUC vs test Vript |
|---|---|---|---|---|
| Sora (51) | 0.804 | 0.944 | 0.745 | 0.926 |
| Kling (269) | 0.628 | 0.899 | 0.576 | 0.891 |
| OpenSora (2,000 of 13,800) | 0.902 | 0.975 | 0.890 | 0.974 |

(e) **Robustness** (fixed r2 degraded copies of a fixed balanced 500-video test_seen subsample): clean 0.863 [0.829, 0.896]; jpeg 0.830 [0.790, 0.867]; blur 0.835 [0.798, 0.871]; noise 0.831 [0.792, 0.868]; resize 0.843 [0.807, 0.879]. Drops of 0.02 to 0.03, against 0.05 to 0.12 for Run A on its r1 copies.

## 4. Answers
(i) **Does N2 training remove the original-versus-re-encoded gap? Yes, on this subsample.** Run C scores 0.885 on the re-encoded and 0.869 on the original copies of the same balanced 3,000 videos (gap -0.016, i.e. slightly better on r2, CIs overlapping). Run A lost 0.135 (0.976 -> 0.841) and Run B 0.096. But the gap closes by lowering the original-file score, not by raising the re-encoded one: Run C's 0.869 on originals is far below Run A's 0.976, while on re-encoded copies Run C (0.885) beats Runs A/B (0.841 / 0.843) by about 0.04. The format cues r1 training exploited are gone; what remains is a weaker, format-neutral signal.

(ii) **Does the Mora hold-out differ between N2 and r1 test copies? Hardly.** 0.942 [0.936, 0.948] on r2 vs 0.934 [0.927, 0.941] on r1 (leak-free subset 0.944 vs 0.935). The model's Mora detection does not depend on the re-encode: it is not a format cue.

(iii) **Run C vs the frozen N2 floor:** hold-out 0.942 (leak-free 0.944) vs the frozen-CLIP floor 0.900 for Mora vs same-pair reals: **+0.04 above the floor**. Unlike Run B (SVD, 0.549, below its 0.645 floor), LayerNorm tuning on r2 adds to the frozen representation for the unseen generator. But seen-distribution performance dropped: test_seen 0.887 (Run A/B on r1: 0.978 / 0.988), random-split floor 0.908, and val 0.883, so the hold-out (0.942) scores higher than the seen test set. Mora is an easy hold-out relative to the seen mix, which keeps MuseV and SVD (near-chance floors of 0.60 to 0.62).

(iv) **What the residual metadata cues (duration, bitrate) still allow:** on every evaluated set a metadata-only classifier trained on that set separates real from fake almost perfectly (0.998 to 1.000), driven by **duration**: r2 equalises fps, codec, resolution and compression history but not clip length (GenVidBench fakes are 1.1 to 4.1 s, reals mostly longer). A per-frame model with 8 uniformly spaced frames cannot read duration directly, but it can see frame spacing (duration/7) through motion between frames. Bitrate after the common re-encode is weak (single-feature AUC 0.38 to 0.66 in m18). Duration normalisation (for example a fixed time window) is the remaining lever; it is not part of r2.

Other observations: open-world detection rises slightly on r2 (Sora 0.80 vs 0.71 to 0.73 for Runs A/B, OpenSora 0.90 vs 0.78 to 0.81), but at a higher false-positive rate on Vript (6.3% vs 2.2 to 2.5%) because the seen-val reals are re-encoded and the 95% threshold moves. Robustness to fixed degradations improved (drops 0.02 to 0.03 vs 0.05 to 0.12).

## 5. Limitations
Single seed; one pre-registered hold-out (Mora) and no secondary (no Pair1 generator passed the gates); GenVidBench only (face-side sets not evaluated, by design of this prompt); 2,000 budget-driven steps; S-N2 (52,000) is a 37% subsample of the labelled set; the frozen floor and Run C use the same S-N2 roles, but the floor is a different model (logistic regression on frozen mean embeddings); CIs cover test-sample noise only; the metadata-only references stay at about 1.0 on every set because of duration.
