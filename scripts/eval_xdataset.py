"""P31 step 3: zero-shot cross-dataset evaluation on CoCoVideo-26K and DF26 (evaluation only). PRELIMINARY, single seed. No tuning on any set.

python scripts/eval_xdataset.py [--dry N] [--models run1,run2,...]  -> reports/data/m28_xdata.json (+ logits cached in runs/<run>/preds/xd_*.parquet)
Models (best checkpoint of each run; the three m25 ablation checkpoints are not in the repo or on this Mac and are skipped):
  Run C p24_C_r2_mora (scene pool), Run C2 p26_C2_scene_lr1e-3 (scene), Run D p26_D_face (face), Run E p26_E_joint (joint)
Sets, each on r2 and on r1 pixels of the same videos:
  coco_test        : CoCoVideo test split (2,571)
  coco_holdout     : the pre-registered primary hold-out (data/splits/holdout_cocovideo_primary.csv): that generator's fakes + its same-source reals
  coco_holdout_alt : exploratory second hold-out (Gate 1 on the LOGO metadata AUC reading; never the primary)
  df26_<generator> : each of the 10 DF26 generators against the 271 DF26 reals; df26_open (6 open-weight variants) and df26_closed
                     (Grok_Imagine, Kling_3.0, Veo_3.1, Wan_2.6) pooled
Per model and set: AUC [bootstrap 95% CI, 1,000 resamples, seed 0], real FPR and fake detection rate at the 95%-real-TPR threshold of the model's
own scene validation set (runs/<run>/eval_p24.json, d_openworld), metadata-only AUC (5-fold CV boosted trees on width, height, duration, bitrate
of the pixel recipe's files), duration-stratified AUC (bins with >= 200 real and >= 200 fake videos; CI by the same bootstrap).
Baseline: frozen-CLIP probe trained on the matching pool (scene / face / joint; r2 embeddings), scored with r2 or r1 embeddings.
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
from cocovideo_floor import cocovideo_r2  # noqa: E402
from dfd.eval.duration_strat import duration_stratified_auc, metadata_only_auc  # noqa: E402
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
MODELS = [("Run C (scene)", "p24_C_r2_mora", "scene"), ("Run C2 (scene, lr 1e-3)", "p26_C2_scene_lr1e-3", "scene"),
          ("Run D (face)", "p26_D_face", "face"), ("Run E (joint)", "p26_E_joint", "joint"),
          ("Run F (joint3)", "p32_F_joint3", "joint3"), ("Run G (joint3, Effort)", "p33_G_effort", "joint3"),
          ("Layer1 seed 1", "p34_L1_s1", "joint3"), ("Layer1 seed 2", "p34_L1_s2", "joint3"), ("Layer1 long 12k", "p36_long_s0", "joint3")]
OPEN = ["HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"]
CLOSED = ["Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"]
EMB = {("coco", "r2"): "clip_vitb16_frozen_n2_cocovideo", ("coco", "r1"): "clip_vitb16_frozen_r1_cocovideo",
       ("df26", "r2"): "clip_vitb16_frozen_n2_df26", ("df26", "r1"): "clip_vitb16_frozen_r1_df26"}
DUR_BOOT = 1000


def load_sets(recipe: str, core: bool = False):
    """{set name: DataFrame (manifest rows)} for one pixel recipe, plus the manifests."""
    cm = pd.read_parquet(ROOT / "manifests" / f"cocovideo_{recipe}.parquet")
    g = cocovideo_r2()[["sample_id", "gen"]]
    cm = cm.merge(g, on="sample_id")
    ho = pd.read_csv(REPO / "data" / "splits" / "holdout_cocovideo_primary.csv")
    alt = ho[ho.in_alternate.astype(bool)].sample_id
    dm = pd.read_parquet(ROOT / "manifests" / f"df26_{recipe}.parquet")
    sets = {"coco_test": cm[cm.split == "test"], "coco_holdout": cm[cm.sample_id.isin(ho[ho.in_holdout.astype(bool)].sample_id)],
            "coco_holdout_alt": cm[cm.sample_id.isin(alt)],
            "coco_holdout_alt_test": cm[cm.sample_id.isin(alt) & (cm.split == "test")]}      # Vivago test split only (seen by Run F)
    real = dm[dm.label == "real"]
    for gname in OPEN + CLOSED:
        sets[f"df26_{gname}"] = pd.concat([dm[dm.generator_or_method == gname], real])
    sets["df26_open"] = pd.concat([dm[dm.generator_or_method.isin(OPEN)], real])
    sets["df26_closed"] = pd.concat([dm[dm.generator_or_method.isin(CLOSED)], real])
    if core:
        sets.pop("coco_holdout_alt"); sets.pop("coco_holdout_alt_test")
        if recipe == "r1":
            sets.pop("coco_test")
    return sets, cm, dm


def boot_dur(y, s, d, n=DUR_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        w = duration_stratified_auc(y[i], s[i], d[i])["weighted_auc"]
        if w == w:
            v.append(w)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 50 else None


def cell(df, y, s, thr, meta_cache):
    if y.min() == y.max():                       # only possible in --dry subsamples
        return {"n_fake": int(y.sum()), "n_real": int((1 - y).sum()), "auc": None}
    ci, _ = E.boot(y, s)
    ds = duration_stratified_auc(y, s, df.duration_sec.values)
    out = {"n_fake": int(y.sum()), "n_real": int((1 - y).sum()), "auc": auc(y, s), "auc_ci95": ci,
           "real_fpr_at_thr": float((s[y == 0] > thr).mean()), "fake_detect_at_thr": float((s[y == 1] > thr).mean()),
           "metadata_only_auc": meta_cache, "duration_strat_auc": ds["weighted_auc"], "duration_bins_used": ds["n_bins_used"]}
    out["duration_strat_auc_ci95"] = boot_dur(y, s, df.duration_sec.values) if ds["n_bins_used"] else None
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", type=int, default=0); ap.add_argument("--models", default=""); ap.add_argument("--out", default="m28_xdata"); ap.add_argument("--core", action="store_true", help="P37 amendment: CoCoVideo test (r2) + Jimeng (r2, r1), all DF26 sets; no Vivago")
    a = ap.parse_args()
    E.DRY = a.dry
    import torch
    device = torch.device("mps")
    want = set(a.models.split(",")) - {""}
    out = {"models": {}, "probes": {}, "set_sizes": {}}
    S = {r: load_sets(r, a.core) for r in ("r2", "r1")}
    # metadata-only AUC is a property of the set, not of the model: compute once per (recipe, set)
    meta = {(r, k): metadata_only_auc(d.reset_index(drop=True)) for r in S for k, d in S[r][0].items()}
    out["metadata_only_auc"] = {f"{r}|{k}": v for (r, k), v in meta.items()}
    out["set_sizes"] = {f"{r}|{k}": {"n": len(d), "n_fake": int((d.label == "fake").sum()), "n_real": int((d.label == "real").sum())} for r in S for k, d in S[r][0].items()}
    # probes (r2 embeddings of the matching pool; r1 sets scored with r1 embeddings of the same videos)
    from eval_face import N2C_COCO, coco_train_ids, scene_pool_ids
    fsp = pd.read_csv(REPO / "splits" / "holdout_face_primary.csv.gz")
    face_train = fsp[fsp.role == "train"].rename(columns={"video_id": "sample_id"})[["sample_id", "label"]]
    sc = scene_pool_ids()
    pools = {"scene": sc, "face": face_train, "joint": pd.concat([sc, face_train]), "joint3": pd.concat([sc, face_train, coco_train_ids()])}
    n2c = ROOT / "embeddings" / "clip_vitb16_frozen_n2"
    pe = load_embeddings([n2c, N2C_COCO], set(pools["joint3"].sample_id))
    emb = {}
    for (ds, r), name in EMB.items():
        ids = set(S[r][1 if ds == "coco" else 2].sample_id)
        emb[(ds, r)] = load_embeddings([ROOT / "embeddings" / name], ids)
    for pool, pdf in pools.items():
        pdf = pdf[pdf.sample_id.isin(pe)]
        probe = train_probe(matrix(pe, pdf.sample_id), (pdf.label == "fake").astype(int).values)
        out["probes"][pool] = {"train_videos": len(pdf), "sets": {}}
        for r in S:
            for k, d in S[r][0].items():
                e = emb[("coco" if k.startswith("coco") else "df26", r)]
                d = d[d.sample_id.isin(e)].reset_index(drop=True)
                if d.empty:
                    continue
                y = (d.label == "fake").astype(int).values
                s = score(probe, matrix(e, d.sample_id))
                thr = 0.0
                out["probes"][pool]["sets"][f"{r}|{k}"] = cell(d, y, s, thr, meta[(r, k)])
        print("probe", pool, "done", flush=True)
    for label, run, pool in MODELS:
        if want and run not in want:
            continue
        run_dir = ROOT / "runs" / run
        ev = run_dir / "eval_p24.json" if (run_dir / "eval_p24.json").exists() else run_dir / "eval_core.json"      # Run G: eval_core.py
        thr = json.loads(ev.read_text())["sets"]["d_openworld"]["threshold_logit_95pct_real_tpr_on_val"]
        model, step = E.load_model(run_dir, device)
        res = {"run": run, "best_step": step, "pool": pool, "threshold_95pct_real_tpr_scene_val": thr, "sets": {}}
        for r in S:
            sets, cm, dm = S[r]
            for ds, man in (("coco", cm), ("df26", dm)):
                keys = [k for k in sets if k.startswith(ds)]
                ids = pd.concat([sets[k] for k in keys]).drop_duplicates("sample_id")
                ids = ids.assign(path=[str(ROOT / p) for p in ids.pixel_path])
                pr = E.cached(run_dir, model, device, f"xd_{ds}_{r}", ids).set_index("sample_id")
                for k in keys:
                    d = sets[k].drop_duplicates("sample_id").reset_index(drop=True)
                    d = d[d.sample_id.isin(pr.index)].reset_index(drop=True)
                    s = pr.loc[d.sample_id, "logit"].values
                    y = (d.label == "fake").astype(int).values
                    res["sets"][f"{r}|{k}"] = cell(d, y, s, thr, meta[(r, k)])
        out["models"][label] = res
        print(label, "done", flush=True)
        (REPO / "reports" / "data" / (f"{a.out}_dry.json" if a.dry else f"{a.out}.json")).write_text(json.dumps(out, indent=1, default=float))
    (REPO / "reports" / "data" / (f"{a.out}_dry.json" if a.dry else f"{a.out}.json")).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
