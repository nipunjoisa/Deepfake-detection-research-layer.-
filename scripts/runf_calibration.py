"""P32 step 2: per-dataset 95%-real-TPR thresholds from the validation sets, false-positive rate on reals and ECE, for Runs C2, E and F. PRELIMINARY.

python scripts/runf_calibration.py [--runs C2,E,F]   -> reports/data/m31_calibration.json
Validation sets (r2, the fixed seeded subsets of Run F's trainer: scene 800 GenVidBench, coco 800 CoCoVideo (no Jimeng), face 241 = all):
a threshold per dataset = the 95th percentile of the model's logits on that set's val reals (95% real TPR). Each evaluation set is scored with the
threshold of its own dataset (GenVidBench sets -> scene, CoCoVideo sets -> coco, face sets -> face) AND with the scene threshold (the m28
operating point). DF26 has no validation set and may not be tuned on: it is read with the scene, coco and face thresholds, all fixed beforehand.
ECE: 15 equal-width bins on sigmoid(logit) against the label; each model's own raw output. CoCoVideo val is a calibration set for C2 and E only
(they never trained on CoCoVideo), not a tuning set for anything else.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import eval_p20 as E  # noqa: E402
import paired_tests as PT  # noqa: E402
from dfd.train.sampling import domain_key  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


def ece(y, logit, bins=15) -> float:
    p = 1 / (1 + np.exp(-np.asarray(logit, float))); y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(bins) if (idx == b).any()))


def val_sets() -> dict:
    m = pd.read_parquet(ROOT / "manifests" / "p32_runF.parquet")
    sp = pd.read_csv(REPO / "splits" / "p32_runF.csv.gz").rename(columns={"video_id": "sample_id"})[["sample_id", "role"]]
    m = m.merge(sp, on="sample_id"); m = m[m.role == "val"].reset_index(drop=True)
    m["path"] = [str(ROOT / p) for p in m.pixel_path]
    dom = domain_key(m)
    out = {}
    for name, n in (("scene", 800), ("coco", 800), ("face", 800)):
        d = m[dom == name]
        out[name] = d.sample(n=n, random_state=0) if len(d) > n else d
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="C2,E,F"); ap.add_argument("--out", default="m31_calibration"); a = ap.parse_args()
    import torch
    device = torch.device("mps")
    vals = val_sets()
    sets = {**PT.scene_sets(), **PT.face_sets(), **PT.xd_sets()}
    dataset_of = lambda lab: "scene" if lab.startswith("scene") else "face" if lab.startswith("face") else "coco" if lab.startswith("CoCoVideo") else None
    out = {}
    for key in a.runs.split(","):
        run_dir = ROOT / "runs" / PT.RUNS[key]
        model, step = E.load_model(run_dir, device)
        thr = {}
        for dname, d in vals.items():
            pr = E.cached(run_dir, model, device, f"val800_{dname}_n2", d)
            thr[dname] = float(np.quantile(pr[pr.label == 0].logit, 0.95))
        res = {"run": PT.RUNS[key], "best_step": step, "thresholds_val_95pct_real_tpr": thr, "val_n": {k: len(v) for k, v in vals.items()}, "sets": {}}
        for lab, (pname, cl) in sets.items():
            p = PT.preds(PT.RUNS[key], pname)
            if p is None:
                continue
            q = p.loc[[i for i in cl.index if i in p.index]]
            if len(q) < 0.99 * len(cl):                     # partial cache: not this set
                continue
            y, s = q.label.values, q.logit.values
            row = {"n": len(q), "ece": ece(y, s), "mean_prob_fake_class": float((1 / (1 + np.exp(-s[y == 1]))).mean()), "mean_prob_real_class": float((1 / (1 + np.exp(-s[y == 0]))).mean())}
            for tname, t in thr.items():
                row[f"fpr_{tname}_thr"] = float((s[y == 0] > t).mean()); row[f"tpr_{tname}_thr"] = float((s[y == 1] > t).mean())
            row["own_dataset"] = dataset_of(lab) or "scene (no val set of its own)"
            res["sets"][lab] = row
        out[key] = res
        print(key, "done", thr, flush=True)
    (REPO / "reports" / "data" / f"{a.out}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
