"""Prompt 24 step 7: evaluate Run C (r2-trained, Mora held out) - PRELIMINARY, single seed.

python scripts/eval_p24.py --run p24_C_r2_mora [--dry N]
Sets (logits cached in runs/<run>/preds/; metric helpers from scripts/eval_p20.py):
  (a) test_seen_n2       : role test_seen of splits/holdout_r2_primary.csv.gz, r2 pixels
  (b) holdout_n2 / holdout_r1 : in_test_holdout (4,000 Mora fakes + 1,341 test HD-VG reals) on r2 and on r1 pixels of the same
                           videos; *_clean = the leak-free subset (group in the test split)
  (c) sub3k_n2 / sub3k_r1 : the Prompt 20 balanced random-test subsample (1,500 real + 1,500 fake) on r2 and r1 pixels
  (d) openworld_n2 / openworld_r1 : all Sora, all Kling, seeded 2,000 OpenSora vs test Vript reals; threshold = 95% real TPR on
                           the run's fixed seen-val subset (r2 pixels)
  (e) robust_<v>         : fixed degraded copies (eval_degraded/r2/) of a fixed balanced 500-video test_seen subsample (r2)
  (f) metadata-only AUC  : 5-fold CV gradient-boosted trees on each set's own file metadata (r2 sets: the re-encoded files)
  (g) frozen N2 floor    : reports/data/m18_n2_floor.csv, LOGO Mora vs same-pair reals
  (h) bootstrap 95% CIs  : 1,000 resamples, seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
import eval_p20 as E  # noqa: E402
from dfd.data.clip_dataset import build_eval_copies, variant_path  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
SEED = 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--dry", type=int, default=0)
    a = ap.parse_args()
    E.DRY = a.dry
    device = torch.device("mps")
    run_dir = ROOT / "runs" / a.run
    model, best_step = E.load_model(run_dir, device)
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet")
    n2["path"] = [str(ROOT / p) for p in n2.pixel_path]
    r1 = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet")
    r1["path"] = [str(ROOT / p) for p in r1.pixel_path]
    n2s = n2.merge(sp[["sample_id", "role", "in_test_holdout", "holdout_clean"]], on="sample_id", how="inner")
    res = {"run": a.run, "best_step": best_step, "best": json.loads((run_dir / "best.json").read_text()), "sets": {}}
    R = res["sets"]
    print("best step", best_step, flush=True)

    def score(name, df, meta=True):
        pr = E.cached(run_dir, model, device, name, df)
        R[name] = E.summary(pr, df, meta)
        return pr

    seen = n2s[n2s.role == "test_seen"]
    score("a_test_seen_n2", seen)
    ho = n2s[n2s.in_test_holdout.astype(bool)]
    p_ho = score("b_holdout_n2", ho)
    hc = ho[ho.holdout_clean.astype(bool)]
    R["b_holdout_n2_clean"] = E.summary(p_ho[p_ho.sample_id.isin(hc.sample_id)], hc)
    ho1 = r1[r1.sample_id.isin(ho.sample_id)]
    p_ho1 = score("b_holdout_r1", ho1)
    hc1 = ho1[ho1.sample_id.isin(hc.sample_id)]
    R["b_holdout_r1_clean"] = E.summary(p_ho1[p_ho1.sample_id.isin(hc1.sample_id)], hc1)
    in_set = lambda s, k: s.fillna("").str.split("|").apply(lambda x: k in x)
    pre = pd.read_parquet(ROOT / "manifests" / "n2eval.parquet", columns=["sample_id", "set"])   # Prompt 20 set membership
    s3 = n2[n2.sample_id.isin(pre[in_set(pre["set"], "sub3k")].sample_id)]
    score("c_sub3k_n2", s3)
    score("c_sub3k_r1", r1[r1.sample_id.isin(s3.sample_id)])
    # (d) open world
    six_ids = r1[r1.pair == "6.7m"]
    six_ids = pd.concat([six_ids[six_ids.generator_or_method != "OpenSora"], six_ids[six_ids.generator_or_method == "OpenSora"].sample(2000, random_state=0)]).sample_id
    cfg = __import__("yaml").safe_load((run_dir / "config.yaml").read_text())
    val = n2s[n2s.role == "val"]
    valsub = val.sample(n=min(int(cfg["eval"]["val_subset"]), len(val)), random_state=cfg["seed"])
    pv = E.cached(run_dir, model, device, "val_subset_n2", valsub)
    thr = float(np.quantile(pv[pv.label == 0].logit, 0.95))
    R["d_openworld"] = {"threshold_logit_95pct_real_tpr_on_val": thr, "val_real_tpr_at_thr": float((pv[pv.label == 0].logit <= thr).mean())}
    for tag, man in (("n2", n2), ("r1", r1)):
        six = man[man.sample_id.isin(six_ids)]
        vt = man[man.sample_id.isin(sp[(sp.generator_or_method == "Vript") & (sp.split_iid == "test")].sample_id)]
        p6 = E.cached(run_dir, model, device, f"openworld_{tag}", six)
        pvt = E.cached(run_dir, model, device, f"vript_test_{tag}", vt)
        ow = {"vript_test_false_positive_rate_at_thr": float((pvt.logit > thr).mean()), "n_vript_test": len(pvt), "per_generator": {}}
        p6 = p6.merge(six[["sample_id", "generator_or_method"]], on="sample_id")
        for g, d in p6.groupby("generator_or_method"):
            both = pd.concat([d[["label", "logit"]], pvt[["label", "logit"]]])
            ow["per_generator"][g] = {"n": len(d), "detection_rate_at_thr": float((d.logit > thr).mean()), "auc_vs_vript_test": auc(both.label, both.logit),
                                      "logit_quantiles_10_50_90": [float(x) for x in np.quantile(d.logit, [.1, .5, .9])]}
        ow["vript_test_logit_quantiles_10_50_90"] = [float(x) for x in np.quantile(pvt.logit, [.1, .5, .9])]
        R["d_openworld"][tag] = ow
    # (e) robustness on r2 fixed degraded copies
    rob = pd.concat([seen[seen.label == "real"].sample(250, random_state=SEED), seen[seen.label == "fake"].sample(250, random_state=SEED)])
    build_eval_copies(rob, ROOT, ("jpeg", "blur", "noise", "resize"), 20261021, None, "r2")
    p_seen = E.cached(run_dir, model, device, "a_test_seen_n2", seen)
    R["e_robust_clean"] = E.summary(p_seen[p_seen.sample_id.isin(rob.sample_id)], rob, with_meta=False)
    for v in ("jpeg", "blur", "noise", "resize"):
        rv = rob.copy(); rv["path"] = [str(variant_path(ROOT, "r2", v, s)) for s in rv.sample_id]
        R[f"e_robust_{v}"] = E.summary(E.cached(run_dir, model, device, f"robust_{v}", rv), rv, with_meta=False)
    # (g) frozen floor
    fl = pd.read_csv(REPO / "reports" / "data" / "m18_n2_floor.csv")
    R["g_frozen_n2_floor_mora"] = fl[(fl.row == "(b) LOGO Mora")][["test_reals", "clip_auc", "clip_bal_acc", "meta_auc_n2"]].to_dict("records")
    out = run_dir / ("eval_p24_dry.json" if a.dry else "eval_p24.json")
    out.write_text(json.dumps(res, indent=1, default=float))
    for k, v in R.items():
        if isinstance(v, dict) and "n" in v:
            print(f"{k:22s} n={v['n']} fake={v['n_fake']} real={v['n_real']} auc={v.get('auc', float('nan')):.3f} {v.get('auc_ci95')} bacc={v.get('bal_acc', float('nan')):.3f} meta={v.get('metadata_auc_cv')}")
    print(json.dumps(R["d_openworld"], indent=1)); print(R["g_frozen_n2_floor_mora"])


if __name__ == "__main__":
    main()
