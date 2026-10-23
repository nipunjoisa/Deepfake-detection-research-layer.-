# M22: face-side floor and pre-registration (P26 step 2). PRELIMINARY

**Pre-registration commit: `22b16022c2d150e93d0f16d44d68638aa9a7f3cd`** (2026-10-23 10:12:02 IST). The rule code was committed
before it in `bae14fe` (before any face-floor number existed). Both precede every face-side model evaluation (Run C on face
started 10:15:18) and the LR runs and Runs D and E.

**Primary face hold-out: simswap.** Split file `splits/holdout_face_primary.csv.gz`; machine-readable record `reports/data/m22_prereg.json`;
floor table `reports/data/m22_face_floor.csv`; script `scripts/face_floor.py`.

## Pool
- Real: FF++ originals, 1,000 videos, roles 720 train / 140 val / 140 test (FF++ standard split).
- Fake: 8 DF40 face-swap methods (verified pairings only; the 30 unverified, 28 e4s and 2 facedancer, are excluded, see
  `reports/data/exclusions_face.csv`) + sadtalker + wav2lip. Every fake inherits the role of its FF++ original
  (`splits/face_side_by_original_id.csv`).
- Measured consequence: only **inswap (219)** and **simswap (275)** fakes have val/test-role originals. The other 8 methods have
  fakes only on train-role originals (decision D29).

## Floor (frozen CLIP ViT-B/16 probe, r2 embeddings; N2 metadata-only boosted trees)
| row | definition | train | test fake | test real | frozen-CLIP AUC | metadata AUC (N2) |
|---|---|---:|---:|---:|---:|---:|
| random split | val+test roles | 7,763 | 494 | 280 | 0.705 | 0.503 |
| LOMO inswap | prompt rule | 7,099 | 219 | 280 | **0.554** | 0.515 |
| LOMO simswap | prompt rule | 7,049 | 275 | 280 | **0.774** | 0.522 |
| other 8 methods | prompt rule | – | 0 | 280 | not evaluable | – |

Exploratory only (all-role fakes of the held-out method vs the 280 val+test originals; not part of the rule):
blendface 0.840, e4s 0.798, facedancer 0.688, faceswap 0.639, fsgan 0.770, inswap 0.571, mobileswap 0.692, simswap 0.794,
sadtalker 0.565 (metadata 0.989), wav2lip 0.678 (metadata 0.875), audio-driven family 0.629 (metadata 0.324).

## Rule and outcome (mechanical, no trained model used)
- Gate 1: metadata-only AUC < 0.99. Gate 2: frozen LOGO AUC in [0.65, 0.95]. Primary = candidate with the lowest Gate-2 AUC;
  fallback = audio-driven family as one stress hold-out.
- inswap: Gate 1 pass (0.515), Gate 2 **fail** (0.554 < 0.65). simswap: Gate 1 pass (0.522), Gate 2 pass (0.774).
  The only candidate is simswap, so it is primary. The fallback was not triggered.
- Roles after removing simswap: train 7,049; val 241; test_seen 258; none 989 (all simswap fakes). Hold-out set (b) =
  275 simswap fakes with val/test originals + the 280 val+test originals (555 videos, 280 clusters).

## Pre-registered evaluation protocol
(a) face test_seen (test-role originals + test-role fakes of seen methods); (b) face hold-out (above); (c) all-data secondary
(every val+test-role face video, simswap included). Each set on r2 and r1 pixels; cluster bootstrap 95% CI by FF++ original id
(1,000 resamples, seed 0); metadata-only AUC and duration-stratified AUC next to each.

## Caveats
- Face val is only 241 clips (D30), so face model selection is noisy.
- Gate 2 applies to only 2 of 10 methods under the prompt definition; this is a property of the FF++-inherited roles, not a choice.
- 720 train originals are shared by all train-role fakes: face training can overfit to identities.
