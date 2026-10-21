"""Prompt 20 step 5: evaluate a run's best checkpoint (PRELIMINARY, single seed).

python scripts/eval_p20.py --run p20_A_pika --split splits/p20/holdout_pika.csv.gz --gen Pika --real Vript --n2set pika
Sets (cached logits in <data_root>/runs/<run>/preds/<set>__<variant>.parquet, so overlapping sets are scored once):
  (a) iid_test        : the project's random test split (all labelled test videos)
  (b) test_seen       : role test_seen of the split file
  (c) holdout         : in_test_holdout (all built fakes of the held-out generator + that pair's test reals); holdout_clean subset too
      holdout_n2      : the same fakes/reals that exist in the N2-eval build (fakes: the 3,000-sample; reals: all test reals),
                        scored on N2-eval pixels; holdout_n2_orig = exactly those videos on original r1 pixels (paired)
      sub3k_n2 / sub3k_orig : the balanced 3,000-video random-test subsample on N2-eval vs original pixels
  (d) openworld       : 6.7m (all Sora, all Kling, seeded 2,000 OpenSora) vs test-split Vript reals; threshold = 95% real
                        TPR on the run's fixed seen-val subset
  (e) robust_<v>      : fixed degraded copies (jpeg, blur, noise, resize) of a fixed balanced 500-video test subsample
  (f) with/without the blank-frame videos (iid_test, test_seen, holdout)
Metrics: AUC, balanced accuracy at logit 0, bootstrap 95% CI (1,000 resamples, seed 0). Metadata-only AUC per set:
5-fold stratified CV of a seeded HistGradientBoosting on the set's own metadata (fps, height, width, duration, bitrate,
codec) - for N2 sets the metadata of the re-encoded files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.clip_dataset import CLIP_MEAN, CLIP_STD, build_eval_copies, variant_path  # noqa: E402
from dfd.data.sampler import decode_pixels  # noqa: E402
from dfd.models.classifier import build_classifier  # noqa: E402
from dfd.train.metadata_ref import metadata_features  # noqa: E402
from dfd.train.metrics import auc, balanced_accuracy  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
SEED = 0


class U8(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        return torch.from_numpy(np.ascontiguousarray(decode_pixels(Path(p).read_bytes(), "png")))


def load_model(run_dir: Path, device):
    blob = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model, _ = build_classifier(blob["cfg"]["model"])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in blob["trainable"].items():
            params[n].copy_(t)
    return model.to(device).eval(), int(blob["step"])


@torch.no_grad()
def predict(model, paths, device, batch=8, workers=6):
    mean, std = CLIP_MEAN.to(device), CLIP_STD.to(device)
    out = []
    for x in DataLoader(U8(paths), batch_size=batch, num_workers=workers, persistent_workers=False, prefetch_factor=4):
        x = x.to(device).permute(0, 1, 4, 2, 3).float().div_(255)          # [B,8,3,224,224]
        x = (x - mean) / std
        out.append(model(x).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


DRY = 0


def cached(run_dir, model, device, name, df, path_col="path"):
    if DRY:
        df = df.sample(n=min(DRY, len(df)), random_state=SEED) if len(df) > DRY else df
    p = run_dir / ("preds_dry" if DRY else "preds") / f"{name}.parquet"
    if p.exists():
        c = pd.read_parquet(p)
        if set(df.sample_id) <= set(c.sample_id):
            return c[c.sample_id.isin(df.sample_id)].reset_index(drop=True)
    t0 = time.time()
    logit = predict(model, df[path_col], device)
    c = pd.DataFrame({"sample_id": df.sample_id.values, "label": (df.label == "fake").astype(int).values, "logit": logit})
    p.parent.mkdir(parents=True, exist_ok=True)
    c.to_parquet(p, index=False)
    print(f"  scored {name}: {len(df)} videos in {time.time() - t0:.0f}s ({len(df) * 8 / max(time.time() - t0, 1e-6):.1f} img/s)", flush=True)
    return c


def boot(y, s, n=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    a, b = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a.append(auc(y[i], s[i])); b.append(balanced_accuracy(y[i], s[i]))
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))], [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def meta_cv_auc(df) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    y = (df.label == "fake").astype(int).values
    if y.min() == y.max() or len(df) < 20:
        return float("nan")
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=SEED), metadata_features(df), y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    return auc(y, p)


def summary(pred, meta_df=None, with_meta=True):
    y, s = pred.label.values, pred.logit.values
    out = {"n": int(len(pred)), "n_fake": int(y.sum()), "n_real": int((1 - y).sum())}
    if y.min() == y.max():
        out["detection_rate"] = float((s > 0).mean()); return out
    ca, cb = boot(y, s)
    out.update({"auc": auc(y, s), "auc_ci95": ca, "bal_acc": balanced_accuracy(y, s), "bal_acc_ci95": cb})
    if with_meta and meta_df is not None:
        out["metadata_auc_cv"] = meta_cv_auc(meta_df)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--split", required=True); ap.add_argument("--gen", required=True)
    ap.add_argument("--real", required=True); ap.add_argument("--n2set", required=True)
    ap.add_argument("--dry", type=int, default=0, help="debug: N videos per set, cache/results in preds_dry/, eval_p20_dry.json")
    a = ap.parse_args()
    global DRY
    DRY = a.dry
    device = torch.device("mps")
    run_dir = ROOT / "runs" / a.run
    model, best_step = load_model(run_dir, device)
    m = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet")
    m["path"] = [str(ROOT / p) for p in m.pixel_path]
    iid = pd.read_csv(REPO / "splits" / "genvidbench_r1_split_iid.csv.gz", usecols=["sample_id", "split_iid"])
    sp = pd.read_csv(REPO / a.split).rename(columns={"video_id": "sample_id"})
    m = m.merge(iid, on="sample_id", how="left").merge(sp[["sample_id", "role", "in_test_holdout", "holdout_clean"]], on="sample_id", how="left")
    m["blank"] = m.n_constant_frames.fillna(0) > 0
    res = {"run": a.run, "best_step": best_step, "best": json.loads((run_dir / "best.json").read_text()), "sets": {}}
    R = res["sets"]

    def add(name, df, pred_name=None, path_col="path", meta=True, meta_df=None):
        pr = cached(run_dir, model, device, pred_name or name, df, path_col)
        R[name] = summary(pr, meta_df if meta_df is not None else df, meta)
        return pr

    print("best step", best_step, flush=True)
    iid_test = m[m.split_iid == "test"]
    p_iid = add("a_iid_test", iid_test, "iid_test")
    seen = m[m.role == "test_seen"]
    R["b_test_seen"] = summary(p_iid[p_iid.sample_id.isin(seen.sample_id)], seen)
    ho = m[m.in_test_holdout.fillna(False).astype(bool)]
    p_ho = add("c_holdout", ho, "holdout")
    hc = ho[ho.holdout_clean.fillna(False).astype(bool)]
    R["c_holdout_clean"] = summary(p_ho[p_ho.sample_id.isin(hc.sample_id)], hc)
    # N2-eval paired comparison
    n2 = pd.read_parquet(ROOT / "manifests" / "n2eval.parquet")
    n2["path"] = [str(ROOT / p) for p in n2.pixel_path]
    in_set = lambda s, k: s.fillna("").str.split("|").apply(lambda x: k in x)
    real_set = "vript_t" if a.real == "Vript" else "hdvg_t"
    hn2 = n2[(in_set(n2["set"], a.n2set) & (n2.generator_or_method == a.gen)) | in_set(n2["set"], real_set)]
    add("c_holdout_n2", hn2, "holdout_n2", meta_df=hn2)
    orig = m.set_index("sample_id").loc[hn2.sample_id].reset_index()
    R["c_holdout_n2_orig"] = summary(cached(run_dir, model, device, "holdout", orig), orig)
    s3 = n2[in_set(n2["set"], "sub3k")]
    add("c_sub3k_n2", s3, "sub3k_n2", meta_df=s3)
    s3o = m.set_index("sample_id").loc[s3.sample_id].reset_index()
    R["c_sub3k_orig"] = summary(p_iid[p_iid.sample_id.isin(s3o.sample_id)], s3o)
    # (d) open world
    vt = m[(m.generator_or_method == "Vript") & (m.split_iid == "test")]
    six = m[m.pair == "6.7m"]
    six = pd.concat([six[six.generator_or_method != "OpenSora"], six[six.generator_or_method == "OpenSora"].sample(2000, random_state=SEED)])
    p6 = cached(run_dir, model, device, "openworld_67m", six)
    cfg_val = json.loads(json.dumps(__import__("yaml").safe_load((run_dir / "config.yaml").read_text())))
    valsub = m[m.role == "val"].sample(n=min(int(cfg_val["eval"]["val_subset"]), int((m.role == "val").sum())), random_state=cfg_val["seed"])
    pv = cached(run_dir, model, device, "val_subset", valsub)
    thr = float(np.quantile(pv[pv.label == 0].logit, 0.95))
    pvt = p_iid[p_iid.sample_id.isin(vt.sample_id)]
    ow = {"threshold_logit_95pct_real_tpr_on_val": thr, "val_real_tpr_at_thr": float((pv[pv.label == 0].logit <= thr).mean()),
          "vript_test_false_positive_rate_at_thr": float((pvt.logit > thr).mean()), "per_generator": {}}
    six_p = p6.merge(six[["sample_id", "generator_or_method"]], on="sample_id")
    for g, d in six_p.groupby("generator_or_method"):
        both = pd.concat([d[["label", "logit"]], pvt[["label", "logit"]]])
        ow["per_generator"][g] = {"n": len(d), "detection_rate_at_thr": float((d.logit > thr).mean()),
                                  "auc_vs_vript_test": auc(both.label, both.logit),
                                  "logit_quantiles_10_50_90": [float(x) for x in np.quantile(d.logit, [.1, .5, .9])]}
    ow["vript_test_logit_quantiles_10_50_90"] = [float(x) for x in np.quantile(pvt.logit, [.1, .5, .9])]
    R["d_openworld"] = ow
    # (e) robustness on fixed degraded copies of a balanced 500-video test subsample
    te = iid_test
    rob = pd.concat([te[te.label == "real"].sample(250, random_state=SEED), te[te.label == "fake"].sample(250, random_state=SEED)])
    rep = build_eval_copies(rob, ROOT, ("jpeg", "blur", "noise", "resize"), 20261021, None, "r1")
    R["e_robust_clean"] = summary(p_iid[p_iid.sample_id.isin(rob.sample_id)], rob, with_meta=False)
    for v in ("jpeg", "blur", "noise", "resize"):
        rv = rob.copy(); rv["path"] = [str(variant_path(ROOT, "r1", v, s)) for s in rv.sample_id]
        R[f"e_robust_{v}"] = summary(cached(run_dir, model, device, f"robust_{v}", rv), rv, with_meta=False)
    # (f) blank-frame videos
    for key, df, pr in (("iid_test", iid_test, p_iid), ("holdout", ho, p_ho)):
        keep = df[~df.blank]
        R[f"f_{key}_without_blank"] = summary(pr[pr.sample_id.isin(keep.sample_id)], keep, with_meta=False)
        R[f"f_{key}_n_blank"] = int(df.blank.sum())
    (run_dir / ("eval_p20_dry.json" if DRY else "eval_p20.json")).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v
                      for k, v in R.items() if k != "d_openworld"}, indent=1, default=float))
    print(json.dumps(R["d_openworld"], indent=1))


if __name__ == "__main__":
    main()
