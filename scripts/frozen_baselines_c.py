"""P26 step 1: frozen-probe baseline for Run C on exactly Run C's evaluation sets, with duration-stratified AUC.

python scripts/frozen_baselines_c.py   -> reports/data/m21_frozen_baselines.json
Probe: dfd.eval.frozen_probe (r2 embeddings, clip_vitb16_frozen_n2), trained on the S-N2 train role without Mora
(splits/holdout_r2_primary.csv.gz role == train, blank-frame rows already excluded_blank; the 75 r2 blank videos also dropped
as in Run C). Scored on Run C's sets: test_seen (r2), Mora hold-out (r2 and r1), balanced subsample sub3k (r2 and r1);
r1 sets use the r1 cache (clip_vitb16_frozen_r1). Run C's logits come from runs/p24_C_r2_mora/preds/*.parquet.
For every set and both models: AUC, balanced accuracy (decision 0 / logit 0), bootstrap 95% CI (1,000, seed 0),
duration-stratified AUC (dfd.eval.duration_strat, bins >= 200 per class) and the set's metadata-only AUC.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import eval_p20 as E  # noqa: E402
from dfd.eval.duration_strat import duration_stratified_auc, metadata_only_auc  # noqa: E402
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402
from dfd.train.metrics import auc, balanced_accuracy  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
N2C, R1C = ROOT / "embeddings" / "clip_vitb16_frozen_n2", ROOT / "embeddings" / "clip_vitb16_frozen_r1"


def block(y, s, meta_df):
    ca, cb = E.boot(y, s)
    ds = duration_stratified_auc(y, s, meta_df.duration_sec.values)
    return {"n_fake": int(y.sum()), "n_real": int((1 - y).sum()), "auc": auc(y, s), "auc_ci95": ca, "bal_acc": balanced_accuracy(y, s),
            "bal_acc_ci95": cb, "duration_strat_auc": ds["weighted_auc"], "duration_bins_used": ds["n_bins_used"],
            "duration_bins": [b for b in ds["bins"] if b["used"]]}


def main():
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet")
    r1 = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet")
    n2s = n2.merge(sp[["sample_id", "role", "in_test_holdout", "holdout_clean"]], on="sample_id")
    train = n2s[(n2s.role == "train") & ~(n2s.n_constant_frames.fillna(0) > 0)]
    pre = pd.read_parquet(ROOT / "manifests" / "n2eval.parquet", columns=["sample_id", "set"])
    sub3k = set(pre[pre["set"].fillna("").str.contains("sub3k")].sample_id)
    sets = {"test_seen_n2": (n2s[n2s.role == "test_seen"], "a_test_seen_n2", N2C),
            "holdout_n2": (n2s[n2s.in_test_holdout.astype(bool)], "b_holdout_n2", N2C),
            "holdout_r1": (r1[r1.sample_id.isin(n2s[n2s.in_test_holdout.astype(bool)].sample_id)], "b_holdout_r1", R1C),
            "sub3k_n2": (n2[n2.sample_id.isin(sub3k)], "c_sub3k_n2", N2C),
            "sub3k_r1": (r1[r1.sample_id.isin(sub3k)], "c_sub3k_r1", R1C)}
    emb_n2 = load_embeddings([N2C], set(train.sample_id) | {s for k, (d, _, c) in sets.items() if c == N2C for s in d.sample_id})
    emb_r1 = load_embeddings([R1C], {s for k, (d, _, c) in sets.items() if c == R1C for s in d.sample_id})
    tr = train[train.sample_id.isin(emb_n2)]
    probe = train_probe(matrix(emb_n2, tr.sample_id), (tr.label == "fake").astype(int).values)
    out = {"probe": {"train_videos": len(tr), "train_fake": int((tr.label == "fake").sum()), "C": 0.01}, "sets": {}}
    for name, (df, pred_name, cache) in sets.items():
        emb = emb_n2 if cache == N2C else emb_r1
        df = df[df.sample_id.isin(emb)].reset_index(drop=True)
        y = (df.label == "fake").astype(int).values
        res = {"n": len(df), "metadata_only_auc": metadata_only_auc(df)}
        res["frozen_probe"] = block(y, score(probe, matrix(emb, df.sample_id)), df)
        pc = pd.read_parquet(ROOT / "runs" / "p24_C_r2_mora" / "preds" / f"{pred_name}.parquet").set_index("sample_id").loc[df.sample_id]
        res["run_c"] = block(pc.label.values.astype(int), pc.logit.values, df)
        out["sets"][name] = res
        print(f"{name:14s} n={len(df):5d} meta={res['metadata_only_auc']:.3f} | probe auc {res['frozen_probe']['auc']:.3f} dur-strat {res['frozen_probe']['duration_strat_auc']:.3f} "
              f"| runC auc {res['run_c']['auc']:.3f} dur-strat {res['run_c']['duration_strat_auc']:.3f} (bins {res['run_c']['duration_bins_used']})", flush=True)
    (REPO / "reports" / "data" / "m21_frozen_baselines.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
