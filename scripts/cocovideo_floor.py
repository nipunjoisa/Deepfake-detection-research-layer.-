"""P31 step 2: CoCoVideo floor table on r2 (frozen mean-pooled CLIP, the Prompt 24 probe) and N2 metadata-only AUC. PRELIMINARY (single seed).

python scripts/cocovideo_floor.py [--only meta]   -> reports/data/m27_floor.csv, reports/data/m27_floor.json
Rows (all r2 pixels / the re-encoded files' metadata):
  (a) cross-dataset : probe trained on the S-N2 scene pool (Run C's pool, train role without Mora), tested on the CoCoVideo test split
  (b) random grouped split : probe fit on the CoCoVideo train split (grouped by source clip), tested on its test split
  (c) LOGO <gen>    : probe fit on the other 12 generators' fakes + their same-source reals (reals of folder N), tested on the held-out
                      generator's fakes + its same-source reals (all splits: source clips are unique to a generator, so nothing leaks)
  (d) metadata-only : boosted trees (width, height, duration, bitrate; seed 0) for each row, same train/test design; plus the 5-fold CV
                      AUC inside each generator's own set (is there a shortcut at all?) and univariate AUCs.
Probe: dfd.eval.frozen_probe (StandardScaler + LogisticRegression C=0.01, balanced). Bootstrap 95% CIs: 1,000 resamples, seed 0.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from dfd.eval.duration_strat import metadata_only_auc  # noqa: E402
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402
from eval_p20 import boot  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RD = REPO / "reports" / "data"
COLS = ("width", "height", "duration_sec", "video_bitrate_bps")
EMB_R2 = ROOT / "embeddings" / "clip_vitb16_frozen_n2_cocovideo"


def cocovideo_r2() -> pd.DataFrame:
    """r2 manifest + folder number N and generator name for every video (reals take the generator of their folder N)."""
    m = pd.read_parquet(ROOT / "manifests" / "cocovideo_r2.parquet")
    path = m.sample_id.str.replace("cocovideo:", "", regex=False)
    m["n"] = [int(re.match(r"(?:original|generated)_videos/(\d+)", p).group(1)) for p in path]
    names = {n: re.match(r"generated_videos/\d+_(.+?)/", p).group(1) for n, p, lb in zip(m.n, path, m.label) if lb == "fake"}
    m["gen"] = m.n.map(names)
    return m


def meta_fit_auc(tr, te, seed=0) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    y = (tr.label == "fake").astype(int).values
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed, min_samples_leaf=20).fit(tr[list(COLS)].astype(float).values, y)
    return auc((te.label == "fake").astype(int).values, clf.predict_proba(te[list(COLS)].astype(float).values)[:, 1])


def uni_auc(df, col) -> float:
    return auc((df.label == "fake").astype(int).values, df[col].astype(float).values)


def meta_part(m, n2_train) -> dict:
    out = {"logo": {}, "within_cv": {}, "univariate": {}, "desc": {}}
    for g in sorted(m.gen.unique()):
        te = m[m.gen == g]
        out["logo"][g] = meta_fit_auc(m[m.gen != g], te)
        out["within_cv"][g] = metadata_only_auc(te)
        out["univariate"][g] = {c: uni_auc(te, c) for c in COLS}
        out["desc"][g] = {lb: {c: float(te[te.label == lb][c].median()) for c in COLS} | {"n": int((te.label == lb).sum())} for lb in ("real", "fake")}
    tr, te = m[m.split == "train"], m[m.split == "test"]
    out["grouped_split"] = meta_fit_auc(tr, te)
    out["cross_dataset"] = meta_fit_auc(n2_train, te)
    out["test_split_within_cv"] = metadata_only_auc(te)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["meta"], default=None)
    a = ap.parse_args()
    m = cocovideo_r2()
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet")
    from eval_face import scene_pool_ids
    pool = scene_pool_ids()
    n2_train = n2[n2.sample_id.isin(pool.sample_id)]
    res = {"n_videos": len(m), "meta": meta_part(m, n2_train)}
    if a.only == "meta":
        print(json.dumps(res["meta"], indent=1, default=float)); return
    emb = load_embeddings([EMB_R2], set(m.sample_id) | set(pool.sample_id.astype(str)))
    emb2 = load_embeddings([ROOT / "embeddings" / "clip_vitb16_frozen_n2"], set(pool.sample_id))
    emb.update(emb2)
    assert all(s in emb for s in m.sample_id), "CoCoVideo r2 embeddings incomplete"
    X = lambda df: matrix(emb, df.sample_id)
    Y = lambda df: (df.label == "fake").astype(int).values
    rows = []

    def row(name, held, probe, te, meta_auc):
        y, s = Y(te), score(probe, X(te))
        ci, _ = boot(y, s)
        rows.append({"row": name, "held_out": held, "n_test_fake": int(y.sum()), "n_test_real": int((1 - y).sum()), "clip_auc": auc(y, s), "clip_auc_lo": ci[0],
                     "clip_auc_hi": ci[1], "meta_auc_n2": meta_auc})
        print(rows[-1], flush=True)
    pool = pool[pool.sample_id.isin(emb)]
    p_a = train_probe(matrix(emb, pool.sample_id), (pool.label == "fake").astype(int).values)
    te = m[m.split == "test"]
    row("(a) cross-dataset S-N2 scene pool -> CoCoVideo test", "-", p_a, te, res["meta"]["cross_dataset"])
    for g in sorted(m.gen.unique()):          # (a) per generator on the test split (probe unchanged)
        t = te[te.gen == g]
        row(f"(a) per generator, CoCoVideo test", g, p_a, t, np.nan)
    tr = m[m.split == "train"]
    row("(b) random grouped split inside CoCoVideo", "-", train_probe(X(tr), Y(tr)), te, res["meta"]["grouped_split"])
    for g in sorted(m.gen.unique()):
        trg, teg = m[m.gen != g], m[m.gen == g]
        row("(c) LOGO", g, train_probe(X(trg), Y(trg)), teg, res["meta"]["logo"][g])
    t = pd.DataFrame(rows)
    t["meta_within_cv_n2"] = t.held_out.map(res["meta"]["within_cv"])
    t.to_csv(RD / "m27_floor.csv", index=False)
    res["rows"] = rows
    (RD / "m27_floor.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
