"""P38 step 4 (A): fit the Layer 1 calibration sidecar with the real checkpoint and evaluate it on sets that were NOT used in fitting.

python scripts/p38_fit_eval.py --run p33_G_effort -> <ckpt>.layer1.json (data root), reports/data/<tag>_export_fit.json (--tag, default m38; --key = run key in scripts/paired_tests.py RUNS)
Fit: pooled validation embeddings of GenVidBench (800), CoCoVideo (800, no Jimeng) and face (241), equal weight per dataset (dfd.export.fit).
Not used in fitting, evaluated with the fitted temperature and pooled threshold: GenVidBench test_seen and the Mora hold-out, CoCoVideo test and the
Jimeng hold-out, face test_seen and the simswap hold-out, DF26 open-weight and closed-source (pooled and per generator). Logits of these sets are
the cached evaluation logits of the run. Unseen-content score: AUROC of the fitted Mahalanobis score separating {DF26 closed-source fakes, Jimeng
fakes, ...} (positives = unseen content) from in-distribution videos (the fit pool itself, in-sample, and a held-out in-distribution sample).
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
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import paired_tests as PT  # noqa: E402
from dfd.export.fit import WeightedMahalanobis, collect_dataset, fit_sidecar, weighted_ece  # noqa: E402
from dfd.export.layer1 import load_classifier  # noqa: E402
from dfd.infer.predict import sidecar_path  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402
from runf_calibration import val_sets  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--key", default="G"); ap.add_argument("--tag", default="m38"); a = ap.parse_args()
    ckpt = ROOT / "runs" / a.run / "best.pt"
    device = torch.device("mps")
    model, blob = load_classifier(ckpt, device)
    vs = val_sets()
    names = {"scene": "genvidbench_val", "coco": "cocovideo_val", "face": "face_val"}
    fit_sets = [collect_dataset(model, device, vs[k].reset_index(drop=True), ROOT, "r2", names[k]) for k in ("scene", "coco", "face")]
    side = fit_sidecar(ckpt, fit_sets, "r2")
    T, thr = side["temperature"], side["threshold_logit"]
    print("sidecar", sidecar_path(ckpt), "T", T, "thr", thr, flush=True)
    out = {"run": a.run, "checkpoint_sha256": side["checkpoint_sha256"], "temperature": T, "threshold_logit": thr, "fit_report": side["report"],
           "datasets": side["datasets"], "ood": {k: v for k, v in side["ood"].items() if k in ("method", "shrinkage", "p95_val")}, "eval": {}, "unseen_auroc": {}}
    # export-path logits vs the evaluation-path logits of the same validation clips (max difference)
    ev = pd.read_parquet(ROOT / "runs" / a.run / "preds" / "val800_scene_n2.parquet").set_index("sample_id")
    d0 = fit_sets[0]
    out["export_vs_eval_logit_max_diff_val_scene"] = float(np.abs(np.array(d0.logit) - ev.loc[d0.ids, "logit"].values).max())
    # held-out evaluation with the fitted temperature and pooled threshold
    sets = {**PT.scene_sets(), **PT.xd_sets(), **PT.face_sets()}
    want = ["scene test_seen r2", "scene Mora hold-out r2", "CoCoVideo test r2", "CoCoVideo Jimeng hold-out r2", "face test_seen r2", "face simswap hold-out r2",
            "DF26 open-weight pooled r2", "DF26 closed-source pooled r2"] + [f"DF26 {g} r2" for g in ("Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6")]
    for lab in want:
        pname, cl = sets[lab]
        p = PT.preds(PT.RUNS[a.key], pname); q = p.loc[[i for i in cl.index if i in p.index]]
        z, y = q.logit.values, q.label.values
        w = np.full(len(y), 1.0 / len(y))
        sg = lambda x: 1 / (1 + np.exp(-x))
        row = {"n": len(q), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()), "auc": auc(y, z),
               "ece_T1": weighted_ece(sg(z), y, w), "ece_fitted": weighted_ece(sg(z / T), y, w),
               "fpr_real_at_pooled_thr": float((z[y == 0] > thr).mean()) if (y == 0).any() else None, "tpr_fake_at_pooled_thr": float((z[y == 1] > thr).mean())}
        out["eval"][lab] = row
        print(lab, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    # unseen-content score
    ood = WeightedMahalanobis(np.array(side["ood"]["means"]), np.array(side["ood"]["precision"]), side["ood"]["shrinkage"])
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet"); cm = pd.read_parquet(ROOT / "manifests" / "cocovideo_r2.parquet"); dm = pd.read_parquet(ROOT / "manifests" / "df26_r2.parquet")
    ho = pd.read_csv(REPO / "data" / "splits" / "holdout_cocovideo_primary.csv")
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    fsp = pd.read_csv(REPO / "splits" / "holdout_face_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    held = {"genvidbench_test_seen": n2[n2.sample_id.isin(sp[sp.role == "test_seen"].sample_id)].sample(600, random_state=0),
            "cocovideo_test": cm[(cm.split == "test") & ~cm.sample_id.isin(ho[ho.in_holdout.astype(bool)].sample_id)].sample(600, random_state=0),
            "face_test_seen": n2[n2.sample_id.isin(fsp[fsp.role == "test_seen"].sample_id)]}
    unseen = {"df26_closed_fakes": dm[(dm.label == "fake") & dm.closed_source.fillna(False).astype(bool)], "jimeng_fakes": cm[cm.sample_id.isin(ho[ho.in_holdout.astype(bool)].sample_id) & (cm.label == "fake")],
              "jimeng_reals": cm[cm.sample_id.isin(ho[ho.in_holdout.astype(bool)].sample_id) & (cm.label == "real")], "df26_open_fakes": dm[(dm.label == "fake") & ~dm.closed_source.fillna(False).astype(bool)],
              "df26_reals": dm[dm.label == "real"]}
    sc = {}
    for k, df in {**held, **unseen}.items():
        d = collect_dataset(model, device, df.reset_index(drop=True), ROOT, "r2", k)
        sc[k] = ood.score(d.emb); print("ood scored", k, len(df), flush=True)
    pool_sc = ood.score(np.concatenate([d.emb for d in fit_sets]))
    held_sc = np.concatenate([sc[k] for k in held])
    p95 = side["ood"]["p95_val"]
    out["ood_score_summary"] = {"p95_val_in_sample": p95, "fit_pool_median": float(np.median(pool_sc)), "held_out_in_dist_median": float(np.median(held_sc)),
                                **{f"{k}_median": float(np.median(v)) for k, v in sc.items()}, **{f"{k}_share_above_p95": float((v > p95).mean()) for k, v in {"fit_pool": pool_sc, "held_out_in_dist": held_sc, **sc}.items()}}
    for pk, pv in unseen.items():
        for nk, nv in (("fit_pool_in_sample", pool_sc), ("held_out_in_dist", held_sc)):
            out["unseen_auroc"][f"{pk} vs {nk}"] = auc(np.r_[np.zeros(len(nv)), np.ones(len(sc[pk]))], np.r_[nv, sc[pk]])
    (REPO / "reports" / "data" / f"{a.tag}_export_fit.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["unseen_auroc"], indent=1))


if __name__ == "__main__":
    main()
