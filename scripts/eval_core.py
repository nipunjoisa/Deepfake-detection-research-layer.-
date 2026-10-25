"""P37 step 2 (amended): core-set evaluation of a joint model (Run G), GenVidBench + face + robustness + per-dataset validation scoring. PRELIMINARY.

python scripts/eval_core.py --run p33_G_effort -> runs/<run>/eval_core.json, logits cached under the SAME names as eval_p24.py / eval_face.py
(a_test_seen_n2, b_holdout_n2, b_holdout_r1, face_r2, robust_<v>, val800_<dataset>_n2) so that scripts/paired_tests.py reads them like Run F's.
Sets: GenVidBench test_seen (r2) and the Mora hold-out (r2, r1); face test_seen and the simswap hold-out (r2); fixed degraded copies (jpeg, blur, noise,
resize) of the same balanced 500-video test_seen subsample as eval_p24.py (r2); the three fixed validation subsets used for the per-dataset
thresholds (800 GenVidBench, 800 CoCoVideo, 241 face). Metrics as in eval_p24.py / eval_face.py (AUC, balanced accuracy, bootstrap 95% CI,
metadata-only AUC). Skipped by amendment: balanced subsample, Vivago, open-world sets.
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
from eval_face import face_tables, metrics, set_masks  # noqa: E402
from runf_calibration import val_sets  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
    device = torch.device("mps")
    run_dir = ROOT / "runs" / a.run
    model, step = E.load_model(run_dir, device)
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet"); n2["path"] = [str(ROOT / p) for p in n2.pixel_path]
    r1 = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet"); r1["path"] = [str(ROOT / p) for p in r1.pixel_path]
    n2s = n2.merge(sp[["sample_id", "role", "in_test_holdout"]], on="sample_id", how="inner")
    res = {"run": a.run, "best_step": step, "best": json.loads((run_dir / "best.json").read_text()), "sets": {}}
    R = res["sets"]
    seen = n2s[n2s.role == "test_seen"]
    R["a_test_seen_n2"] = E.summary(E.cached(run_dir, model, device, "a_test_seen_n2", seen), seen)
    ho = n2s[n2s.in_test_holdout.astype(bool)]
    R["b_holdout_n2"] = E.summary(E.cached(run_dir, model, device, "b_holdout_n2", ho), ho)
    ho1 = r1[r1.sample_id.isin(ho.sample_id)]
    R["b_holdout_r1"] = E.summary(E.cached(run_dir, model, device, "b_holdout_r1", ho1), ho1)
    print("scene done", flush=True)
    # robustness: the same balanced 500-video test_seen subsample as eval_p24.py
    rob = pd.concat([seen[seen.label == "real"].sample(250, random_state=0), seen[seen.label == "fake"].sample(250, random_state=0)])
    build_eval_copies(rob, ROOT, ("jpeg", "blur", "noise", "resize"), 20261021, None, "r2")
    p_seen = E.cached(run_dir, model, device, "a_test_seen_n2", seen)
    R["e_robust_clean"] = E.summary(p_seen[p_seen.sample_id.isin(rob.sample_id)], rob, with_meta=False)
    for v in ("jpeg", "blur", "noise", "resize"):
        rv = rob.copy(); rv["path"] = [str(variant_path(ROOT, "r2", v, s)) for s in rv.sample_id]
        R[f"e_robust_{v}"] = E.summary(E.cached(run_dir, model, device, f"robust_{v}", rv), rv, with_meta=False)
    print("robust done", flush=True)
    # scene threshold exactly as eval_p24.py: 95% real TPR on the run's seen-val subset (S-N2 val role, val_subset clips, seeded)
    cfg = __import__("yaml").safe_load((run_dir / "config.yaml").read_text())
    val = n2s[n2s.role == "val"]
    valsub = val.sample(n=min(int(cfg["eval"]["val_subset"]), len(val)), random_state=cfg["seed"] if cfg["eval"].get("val_seed") is None else int(cfg["eval"]["val_seed"]))
    pv = E.cached(run_dir, model, device, "val_subset_n2", valsub)
    thr = float(np.quantile(pv[pv.label == 0].logit, 0.95))
    R["d_openworld"] = {"threshold_logit_95pct_real_tpr_on_val": thr, "val_real_tpr_at_thr": float((pv[pv.label == 0].logit <= thr).mean())}
    # face: test_seen and simswap hold-out, r2 (cache name face_r2 as in eval_face.py; only these rows are scored)
    sp_f, t2, _ = face_tables()
    m = set_masks(t2)
    keep = t2[(m["a_test_seen"] | m["b_holdout"]).values].reset_index(drop=True)
    pf = E.cached(run_dir, model, device, "face_r2", keep).set_index("sample_id")
    for name in ("a_test_seen", "b_holdout"):
        d = t2[m[name].values].reset_index(drop=True)
        R[f"face_{name}_r2"] = metrics(d, pf.loc[d.sample_id].logit.values)
    print("face done", flush=True)
    for dname, d in val_sets().items():                    # fixed validation subsets (thresholds)
        E.cached(run_dir, model, device, f"val800_{dname}_n2", d)
    (run_dir / "eval_core.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in R.items():
        if "auc" not in v:
            continue
        print(f"{k:22s} n={v['n'] if 'n' in v else ''} auc={v.get('auc', float('nan')):.3f} {v.get('auc_ci95', v.get('auc_ci95_cluster'))}")


if __name__ == "__main__":
    main()
