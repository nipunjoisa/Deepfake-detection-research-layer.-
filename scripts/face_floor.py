"""P26 step 2: face-side frozen-CLIP floor (r2) and mechanical PRE-REGISTRATION of the face hold-out and protocol.

python scripts/face_floor.py   -> reports/data/m22_face_floor.csv, reports/data/m22_prereg.json, splits/holdout_face_primary.csv.gz
Face pool: real = FF++ originals (1,000; official roles train 720 / val 140 / test 140); fakes = the 8 DF40 face-swap methods
(verified pairs only: reports/data/exclusions_face.csv removed) + sadtalker + wav2lip (full frame); every fake inherits the
role of its original id (splits/face_side_by_original_id.csv). Embeddings: clip_vitb16_frozen_n2 (r2); metadata: the r2
files' width, height, duration, bitrate (manifests/n2.parquet).
Probe (as m12/m18): mean of 8 frames, StandardScaler + LogisticRegression(C=0.01, class_weight=balanced, random_state=0),
trained on train-role rows, tested on val+test-role rows. Metadata-only: HistGradientBoosting(max_iter=200, random_state=0)
trained on the same training rows (held-out method removed), scored on the same test rows.
Rows: random split; leave-one-method-out (LOMO) per method, test = the held-out method's fakes whose original is in the
val/test role vs the val+test originals (PROMPT DEFINITION; used by the rule). EXPLORATORY all-role LOMO: test = all of the
held-out method's fakes (any role; the method is never trained on) vs the val+test originals. Not used by the rule, except
for the audio-driven fallback family.
RULE: Gate 1 = metadata-only AUC < 0.99; Gate 2 = frozen-CLIP LOMO AUC in [0.65, 0.95] (prompt-definition rows); a method
without val/test-role fakes cannot be evaluated and is not a candidate. Primary = the candidate with the lowest Gate-2 AUC.
If none passes: the face hold-out is the audio-driven family (sadtalker + wav2lip) as one stress hold-out (evaluated on all
of its fakes vs the val+test originals), and single methods are exploratory.
Evaluation protocol (pre-registered here): (a) face test_seen = test-role originals + test-role fakes of the seen methods;
(b) face hold-out (as above); (c) all-data secondary = every val+test-role face video (all methods, plus the hold-out fakes);
each on r2 and r1 pixels; cluster bootstrap by original id (1,000 resamples, seed 0); metadata-only AUC next to each.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
METHODS = ["blendface", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "sadtalker", "wav2lip"]
AUDIO = ["sadtalker", "wav2lip"]
META = ["width", "height", "duration_sec", "video_bitrate_bps"]


def face_pool() -> pd.DataFrame:
    fs = pd.read_csv(REPO / "splits" / "face_side_by_original_id.csv", dtype=str)
    fs = fs[fs.method.isin(["original", *METHODS])]
    ex = set(pd.read_csv(REPO / "reports" / "data" / "exclusions_face.csv").sample_id)
    fs = fs[~fs.sample_id.isin(ex)]
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "label", *META, "eval_only"])
    m = fs.merge(n2, on="sample_id", how="inner")
    m = m[~m.eval_only.fillna(False).astype(bool)]
    return m.reset_index(drop=True)


def meta_auc(m, tr, te):
    y = (m.label == "fake").astype(int).values
    X = m[META].astype(float).values
    g = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(X[tr], y[tr])
    return auc(y[te], g.predict_proba(X[te])[:, 1])


def row(m, X, tr, te, extra):
    y = (m.label == "fake").astype(int).values
    if te.sum() == 0 or y[te].min() == y[te].max():
        return {**extra, "n_test_fake": int(y[te].sum()), "n_test_real": int((1 - y[te]).sum()), "clip_auc": None, "meta_auc_n2": None}
    p = train_probe(X[tr], y[tr])
    return {**extra, "n_train": int(tr.sum()), "n_test_fake": int(y[te].sum()), "n_test_real": int((1 - y[te]).sum()),
            "clip_auc": auc(y[te], score(p, X[te])), "meta_auc_n2": meta_auc(m, tr, te)}


def main():
    m = face_pool()
    emb = load_embeddings([ROOT / "embeddings" / "clip_vitb16_frozen_n2"], m.sample_id)
    m = m[m.sample_id.isin(emb)].reset_index(drop=True)
    X = matrix(emb, m.sample_id)
    train, evalr = (m.role == "train").values, m.role.isin(["val", "test"]).values
    real_eval = evalr & (m.method == "original").values
    rows = [row(m, X, train, evalr, {"row": "random split", "held_out": "-", "definition": "val+test roles"})]
    for meth in METHODS:
        mm = (m.method == meth).values
        tr = train & ~mm
        rows.append(row(m, X, tr, real_eval | (mm & evalr), {"row": f"LOMO {meth}", "held_out": meth, "definition": "prompt (val/test-role fakes)"}))
        rows.append(row(m, X, tr, real_eval | mm, {"row": f"LOMO {meth}", "held_out": meth, "definition": "exploratory (all-role fakes)"}))
    fam = m.method.isin(AUDIO).values
    rows.append(row(m, X, train & ~fam, real_eval | fam, {"row": "LOMO audio-driven family", "held_out": "sadtalker+wav2lip", "definition": "exploratory (all-role fakes)"}))
    t = pd.DataFrame(rows)
    t.to_csv(REPO / "reports" / "data" / "m22_face_floor.csv", index=False, float_format="%.4f")
    pr = t[(t.definition == "prompt (val/test-role fakes)")].copy()
    pr["evaluable"] = pr.clip_auc.notna()
    pr["gate1"] = pr.meta_auc_n2.lt(0.99) & pr.evaluable
    pr["gate2"] = pr.clip_auc.between(0.65, 0.95) & pr.evaluable
    cands = pr[pr.gate1 & pr.gate2].sort_values("clip_auc")
    out = {"rule": __doc__.split("RULE: ")[1].split("Evaluation protocol")[0].strip(), "protocol": "Evaluation protocol" + __doc__.split("Evaluation protocol")[1],
           "gates": pr[["held_out", "n_test_fake", "n_test_real", "clip_auc", "meta_auc_n2", "evaluable", "gate1", "gate2"]].to_dict("records"),
           "candidates": list(cands.held_out)}
    if len(cands):
        primary = cands.iloc[0].held_out
        hold = (m.method == primary)
        hold_test = real_eval | (hold.values & evalr)
        out.update({"outcome": "single-method primary", "primary": primary})
    else:
        primary = "sadtalker+wav2lip"
        hold = m.method.isin(AUDIO)
        hold_test = real_eval | hold.values
        out.update({"outcome": "no method passes both gates: face hold-out = audio-driven family (sadtalker + wav2lip) as one stress hold-out; single methods exploratory",
                    "primary": primary})
    role = pd.Series(np.where(m.role == "test", "test_seen", m.role), index=m.index)
    role[hold] = "none"
    f = pd.DataFrame({"video_id": m.sample_id, "role": role, "in_test_holdout": hold_test, "original_id": m.original_id, "method": m.method,
                      "label": m.label, "face_role": m.role})
    full = pd.read_csv(REPO / "splits" / "face_side_by_original_id.csv", dtype=str)
    f.to_csv(REPO / "splits" / "holdout_face_primary.csv.gz", index=False, compression="gzip")
    out["split_file"] = {"roles": f.role.value_counts().to_dict(), "holdout_fake": int((f.in_test_holdout & (f.label == "fake")).sum()),
                         "holdout_real": int((f.in_test_holdout & (f.label == "real")).sum()), "rows": len(f), "face_side_rows_in": len(full)}
    (REPO / "reports" / "data" / "m22_prereg.json").write_text(json.dumps(out, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False)); print(json.dumps({k: v for k, v in out.items() if k not in ("rule", "protocol", "gates")}, indent=1, default=str))


if __name__ == "__main__":
    main()
