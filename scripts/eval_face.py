"""Face-side evaluation (pre-registered protocol, reports/m22-face-floor.md; commit 22b1602). PRELIMINARY.

python scripts/eval_face.py --run <run>                 # a trained checkpoint (runs/<run>/best.pt)
python scripts/eval_face.py --probe scene|face|joint    # frozen-CLIP probe trained on that pool (no backbone training)
Sets, each on r2 (N2) and r1 pixels:
  (a) test_seen   : splits/holdout_face_primary.csv.gz role test_seen (test-role originals + test-role fakes of seen methods)
  (b) holdout     : in_test_holdout (simswap fakes with val/test originals + the val+test originals)
  (c) all_secondary : every val+test-role face video (all methods incl. simswap, plus the originals)
  method_<m>      : all fakes of method m (any role) vs the 280 val+test originals, for the 10 full-frame methods
  overall         : every face video in the pool (all fakes vs all 1,000 originals)
Metrics: AUC, balanced accuracy (logit/decision 0), cluster bootstrap 95% CI by FF++ original id (1,000, seed 0),
duration-stratified AUC (dfd.eval.duration_strat), metadata-only AUC (5-fold CV boosted trees on the set's own file metadata).
Probe pools: scene = S-N2 train role without Mora (Run C's pool); face = face train role of holdout_face_primary; joint = both.
Output: runs/<run>/eval_face.json or reports/data/eval_face_probe_<pool>.json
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
import eval_p20 as E  # noqa: E402
from dfd.eval.bootstrap import cluster_bootstrap  # noqa: E402
from dfd.eval.duration_strat import duration_stratified_auc, metadata_only_auc  # noqa: E402
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402
from dfd.train.metrics import auc, balanced_accuracy  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
N2C = ROOT / "embeddings" / "clip_vitb16_frozen_n2"
R1C = [ROOT / "embeddings" / "clip_vitb16_frozen_r1", ROOT / "embeddings" / "clip_vitb16_frozen_r1_ffpp"]
METHODS = ["blendface", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "sadtalker", "wav2lip"]
COLS = ["sample_id", "label", "pixel_path", "width", "height", "duration_sec", "video_bitrate_bps"]


def face_tables():
    sp = pd.read_csv(REPO / "splits" / "holdout_face_primary.csv.gz", dtype={"original_id": str}).rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=COLS)
    r1 = pd.concat([pd.read_parquet(ROOT / "manifests" / "df40_r1.parquet", columns=COLS), pd.read_parquet(ROOT / "manifests" / "ffpp_r1.parquet", columns=COLS)])
    t2 = sp.merge(n2, on=["sample_id", "label"]); t1 = sp.merge(r1, on=["sample_id", "label"])
    for t in (t2, t1):
        t["path"] = [str(ROOT / p) for p in t.pixel_path]
    return sp, t2, t1


def set_masks(t):
    orig_eval = (t.method == "original") & t.face_role.isin(["val", "test"])
    m = {"a_test_seen": t.role == "test_seen", "b_holdout": t.in_test_holdout.astype(bool),
         "c_all_secondary": t.face_role.isin(["val", "test"])}
    for meth in METHODS:
        m[f"method_{meth}"] = (t.method == meth) | orig_eval
    m["overall"] = pd.Series(True, index=t.index)
    return m


def metrics(df, s):
    y = (df.label == "fake").astype(int).values
    out = {"n": len(df), "n_fake": int(y.sum()), "n_real": int((1 - y).sum())}
    if y.min() == y.max():
        return out
    cb = cluster_bootstrap(y, s, df.original_id.values)
    ds = duration_stratified_auc(y, s, df.duration_sec.values)
    out.update({"auc": auc(y, s), "auc_ci95_cluster": cb["auc_ci95"], "bal_acc": balanced_accuracy(y, s), "bal_acc_ci95_cluster": cb["bal_acc_ci95"],
                "n_clusters": cb["n_clusters"], "duration_strat_auc": ds["weighted_auc"], "duration_bins_used": ds["n_bins_used"],
                "metadata_only_auc": metadata_only_auc(df)})
    return out


def scene_pool_ids():
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz")
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "n_constant_frames", "label"])
    s = sp[sp.role == "train"].rename(columns={"video_id": "sample_id"}).merge(n2, on=["sample_id", "label"])
    s = s[~(s.n_constant_frames.fillna(0) > 0)]
    return s[["sample_id", "label"]]


def coco_train_ids():
    """CoCoVideo r2 train role of Run F's split (Jimeng removed, blank-frame videos removed): the third part of the joint3 probe pool."""
    sp = pd.read_csv(REPO / "splits" / "p32_runF.csv.gz")
    sp = sp[(sp.domain == "full_scene_coco") & (sp.role == "train")].rename(columns={"video_id": "sample_id"})[["sample_id", "label"]]
    blank = pd.read_parquet(ROOT / "manifests" / "cocovideo_r2.parquet", columns=["sample_id", "n_constant_frames"])
    blank = set(blank[blank.n_constant_frames.fillna(0) > 0].sample_id)
    return sp[~sp.sample_id.isin(blank)]


N2C_COCO = ROOT / "embeddings" / "clip_vitb16_frozen_n2_cocovideo"


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run"); g.add_argument("--probe", choices=["scene", "face", "joint", "joint3"])
    a = ap.parse_args()
    sp, t2, t1 = face_tables()
    res = {"model": a.run or f"frozen probe ({a.probe} pool)", "sets": {}}
    if a.run:
        device = torch.device("mps")
        run_dir = ROOT / "runs" / a.run
        model, step = E.load_model(run_dir, device)
        res["best_step"] = step

        def scores(tag, df):
            p = E.cached(run_dir, model, device, f"face_{tag}", df)
            return p.set_index("sample_id").loc[df.sample_id].logit.values
    else:
        face_train = sp[sp.role == "train"][["sample_id", "label"]]
        pool = {"scene": scene_pool_ids, "face": lambda: face_train, "joint": lambda: pd.concat([scene_pool_ids(), face_train]),
                "joint3": lambda: pd.concat([scene_pool_ids(), face_train, coco_train_ids()])}[a.probe]()
        emb_tr = load_embeddings([N2C, N2C_COCO], pool.sample_id)
        pool = pool[pool.sample_id.isin(emb_tr)]
        probe = train_probe(matrix(emb_tr, pool.sample_id), (pool.label == "fake").astype(int).values)
        res["probe_train_videos"] = len(pool)
        e2, e1 = load_embeddings([N2C], t2.sample_id), load_embeddings(R1C, t1.sample_id)

        def scores(tag, df):
            emb = e2 if tag == "r2" else e1
            return score(probe, matrix(emb, df.sample_id))
    for tag, t in (("r2", t2), ("r1", t1)):
        all_s = pd.Series(scores(tag, t), index=t.sample_id.values)
        for name, mask in set_masks(t).items():
            df = t[mask.values].reset_index(drop=True)
            res["sets"][f"{name}_{tag}"] = metrics(df, all_s.loc[df.sample_id].values)
            r = res["sets"][f"{name}_{tag}"]
            print(f"{name}_{tag:3s} n={r['n']:5d} auc={r.get('auc', float('nan')):.3f} ci={[round(x, 3) for x in r.get('auc_ci95_cluster', [])]} "
                  f"bacc={r.get('bal_acc', float('nan')):.3f} meta={r.get('metadata_only_auc', float('nan')):.3f} dur={r.get('duration_strat_auc', float('nan')):.3f}", flush=True)
    if a.run:   # fixed degraded copies for ONE face set (the face hold-out, r2 pixels) to bound the time
        from dfd.data.clip_dataset import build_eval_copies, variant_path
        ho = t2[set_masks(t2)["b_holdout"].values].reset_index(drop=True)
        build_eval_copies(ho, ROOT, ("jpeg", "blur", "noise", "resize"), 20261021, None, "r2")
        for v in ("jpeg", "blur", "noise", "resize"):
            hv = ho.copy(); hv["path"] = [str(variant_path(ROOT, "r2", v, x)) for x in hv.sample_id]
            p = E.cached(run_dir, model, device, f"face_robust_{v}", hv)
            res["sets"][f"robust_{v}_b_holdout_r2"] = metrics(ho, p.set_index("sample_id").loc[ho.sample_id].logit.values)
            print(v, round(res["sets"][f"robust_{v}_b_holdout_r2"]["auc"], 3), flush=True)
    out = (ROOT / "runs" / a.run / "eval_face.json") if a.run else (REPO / "reports" / "data" / f"eval_face_probe_{a.probe}.json")
    out.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
