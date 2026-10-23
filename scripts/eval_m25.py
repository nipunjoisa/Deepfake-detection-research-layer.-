"""m25 step 4: forward-only evaluation of one ablation run (best checkpoint by seen-val AUC), fp32, CUDA - PRELIMINARY, single seed.

python scripts/eval_m25.py --run m25_ln [--dry N]
Sets (r2 pixels; logits cached in <data_root>/runs/<run>/preds/):
  (a) test_seen   : role test_seen of splits/holdout_r2_primary.csv.gz, seeded random 3,000 clips
  (b) holdout     : in_test_holdout videos present in the subset (primary hold-out generator vs the same pair's test reals)
  (c) balanced    : seeded balanced random subsample of test_seen, 1,500 real + 1,500 fake
Each: AUC and balanced accuracy at logit 0 with 1,000-resample bootstrap 95% CIs (seed 0), and the metadata-only AUC
(5-fold CV gradient-boosted trees on the set's own file metadata) next to it. Helper functions are those of scripts/eval_p20.py.
Writes <run>/eval_m25.json and reports/data/m25_eval_<run>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts")); sys.path.insert(0, str(REPO / "src"))
from dfd.utils.config import data_root  # noqa: E402

os.environ.setdefault("DFD_DATA_ROOT", str(data_root()))
import eval_p20 as E  # noqa: E402

ROOT = data_root()
E.ROOT = ROOT
SEED = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dry", type=int, default=0)
    ap.add_argument("--manifest", default="manifests/n2_lan.parquet")
    ap.add_argument("--split", default="splits/holdout_r2_primary.csv.gz")
    ap.add_argument("--n-seen", type=int, default=3000)
    a = ap.parse_args()
    E.DRY = a.dry
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = ROOT / "runs" / a.run
    model, best_step = E.load_model(run_dir, device)
    sp = pd.read_csv(REPO / a.split).rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / a.manifest)
    n2["path"] = [str(ROOT / p) for p in n2.pixel_path]
    m = n2.merge(sp[["sample_id", "role", "in_test_holdout", "holdout_clean"]], on="sample_id", how="inner")
    present = m[[Path(p).exists() for p in m.path]] if a.dry == 0 else m          # only videos that are in the copied subset
    res = {"run": a.run, "best_step": best_step, "best": json.loads((run_dir / "best.json").read_text()), "sets": {},
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device), "n_manifest_rows_present": int(len(present))}
    R = res["sets"]
    seen = present[present.role == "test_seen"]
    s_a = seen.sample(n=min(a.n_seen, len(seen)), random_state=SEED)
    pr = E.cached(run_dir, model, device, "a_test_seen_3k", s_a)
    R["a_test_seen_3k"] = E.summary(pr, s_a)
    ho = present[present.in_test_holdout.fillna(False).astype(bool)]
    pr_h = E.cached(run_dir, model, device, "b_holdout", ho)
    R["b_holdout"] = E.summary(pr_h, ho)
    hc = ho[ho.holdout_clean.fillna(False).astype(bool)]
    if len(hc):
        R["b_holdout_leakfree"] = E.summary(pr_h[pr_h.sample_id.isin(hc.sample_id)], hc)
    k = min(1500, int((seen.label == "real").sum()), int((seen.label == "fake").sum()))
    s_c = pd.concat([seen[seen.label == "real"].sample(k, random_state=SEED), seen[seen.label == "fake"].sample(k, random_state=SEED)])
    pr_c = E.cached(run_dir, model, device, "c_balanced_3k", s_c)
    R["c_balanced_3k"] = E.summary(pr_c, s_c)
    out = json.dumps(res, indent=1, default=float)
    (run_dir / ("eval_m25_dry.json" if a.dry else "eval_m25.json")).write_text(out)
    if not a.dry:
        (REPO / "reports" / "data" / f"m25_eval_{a.run}.json").write_text(out)
    for key, v in R.items():
        print(f"{key:22s} n={v['n']} fake={v['n_fake']} real={v['n_real']} auc={v.get('auc', float('nan')):.3f} {v.get('auc_ci95')} "
              f"bacc={v.get('bal_acc', float('nan')):.3f} meta={v.get('metadata_auc_cv')}")


if __name__ == "__main__":
    main()
