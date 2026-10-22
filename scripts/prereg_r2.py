"""Mechanical pre-registration of the r2 hold-out (Prompt 24 step 5). No trained model is used.

python scripts/prereg_r2.py      -> reports/data/m18_prereg.json and splits/holdout_r2_primary.csv.gz
Input: reports/data/m18_n2_floor.csv (frozen-CLIP N2 floor table) and splits/s_n2.csv.gz.
Gate 1: N2 metadata-only AUC of the held-out generator vs same-pair reals < 0.99.
Gate 2: N2 frozen-CLIP leave-one-generator-out AUC vs same-pair reals within [0.65, 0.95].
Candidates pass both. Primary: Pika if it is a candidate (the closed-source generator); otherwise the candidate most
architecturally distinct from the remaining training generators (families: {ModelScope, VideoCrafter2} same family;
{CogVideo, Mora} transformer-based; {MuseV, SVD} image-to-video; {Text2Video-Zero} training-free; {Pika} closed source):
a candidate with no other member of its family left in training is more distinct than one whose family partner stays;
ties broken by the lower Gate-2 AUC. Secondary: the best candidate from the other pair by the same ordering.
If no generator passes both gates: the primary hold-outs are the two whole-pair stress tests; single-generator hold-outs are
exploratory, and the split file then holds the Pair2 hold-out (train Pair1, test Pair2) as the primary stress test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FAMILY = {"ModelScope": "unet_t2v", "VideoCrafter2": "unet_t2v", "CogVideo": "transformer", "Mora": "transformer",
          "MuseV": "image_to_video", "SVD": "image_to_video", "Text2Video-Zero": "training_free", "Pika": "closed_source"}
PAIR = {"ModelScope": "Pair1", "Pika": "Pair1", "Text2Video-Zero": "Pair1", "VideoCrafter2": "Pair1",
        "CogVideo": "Pair2", "Mora": "Pair2", "MuseV": "Pair2", "SVD": "Pair2"}
REAL = {"Pair1": "Vript", "Pair2": "HD-VG-130M"}


def order(cands: pd.DataFrame) -> pd.DataFrame:
    c = cands.copy()
    c["closed_source"] = c.held_out.eq("Pika")
    c["family_partner_in_training"] = [sum(1 for g, f in FAMILY.items() if f == FAMILY[h] and g != h) > 0 for h in c.held_out]
    return c.sort_values(["closed_source", "family_partner_in_training", "clip_auc"], ascending=[False, True, True])


def main():
    t = pd.read_csv(REPO / "reports" / "data" / "m18_n2_floor.csv")
    same = t[t.row.str.startswith("(b)") & t.test_reals.str.startswith("same pair")].copy()
    same["gate1"] = same.meta_auc_n2 < 0.99
    same["gate2"] = same.clip_auc.between(0.65, 0.95)
    gates = same[["held_out", "pair", "meta_auc_n2", "clip_auc", "gate1", "gate2"]].to_dict("records")
    cands = same[same.gate1 & same.gate2]
    out = {"rule": __doc__.split("\n\n")[1], "gates": gates, "candidates": list(cands.held_out)}
    s = pd.read_csv(REPO / "splits" / "s_n2.csv.gz")
    if len(cands):
        ordered = order(cands)
        primary = ordered.iloc[0].held_out
        other = [g for g in ordered.held_out if PAIR[g] != PAIR[primary]]
        out.update({"outcome": "single-generator primary", "primary": primary, "secondary": other[0] if other else None,
                    "ordering": ordered[["held_out", "closed_source", "family_partner_in_training", "clip_auc"]].to_dict("records")})
        gen_mask = s.generator_or_method == primary
        holdout = gen_mask | ((s.generator_or_method == REAL[PAIR[primary]]) & (s.role == "test"))
        role = s.role.where(~gen_mask, "holdout_only")
    else:
        out.update({"outcome": "no generator passes both gates: primary = whole-pair stress tests; single-generator hold-outs exploratory",
                    "primary": "pair hold-outs", "secondary": None})
        keep = s.pair == "Pair1"
        holdout = (s.pair == "Pair2") & (s.role == "test")
        role = s.role.where(keep, "none")
    test_groups = set(s.loc[s.role == "test", "group_id"])
    f = pd.DataFrame({"video_id": s.video_id, "role": role, "in_test_holdout": holdout.values,
                      "holdout_clean": (holdout & s.group_id.isin(test_groups)).values, "group_id": s.group_id, "split_iid": s.split_iid,
                      "label": s.label, "generator_or_method": s.generator_or_method, "pair": s.pair})
    f.loc[f.role == "holdout_only", "role"] = "none"
    f.loc[f.role == "test", "role"] = "test_seen"                 # Prompt 20 role names
    f.to_csv(REPO / "splits" / "holdout_r2_primary.csv.gz", index=False, compression="gzip")
    out["split_file"] = {"roles": f.role.value_counts().to_dict(), "holdout": int(f.in_test_holdout.sum()),
                         "holdout_fake": int((f.in_test_holdout & (f.label == "fake")).sum()), "holdout_real": int((f.in_test_holdout & (f.label == "real")).sum()),
                         "holdout_clean": int(f.holdout_clean.sum())}
    (REPO / "reports" / "data" / "m18_prereg.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "rule"}, indent=1, default=str))


if __name__ == "__main__":
    main()
