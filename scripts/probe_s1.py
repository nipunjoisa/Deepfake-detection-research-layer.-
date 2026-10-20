"""Steps B-D of Prompt 13 for one pixel-master variant (PRELIMINARY, S1).

python scripts/probe_s1.py --variant N0 [--manifest manifests/s1.parquet]
Reads $DFD_DATA_ROOT/embeddings/s1_<variant>.npy (+ .ids.json) and the S1 manifest (ffprobe metadata of the ORIGINAL
videos, identical for every variant). Writes $DFD_DATA_ROOT/manifests/m9_<variant>.json.

Video embedding = mean of the 8 frame embeddings. Seeds fixed (0). Definitions: reports/m9-shortcut-anatomy.md.
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
SEED = 0

# ---------------- bins (exact definitions, also in m9)
def height_bucket(h):  return np.select([h <= 256, h <= 480, h <= 720], ["<=256", "257-480", "481-720"], ">720")
def aspect_class(a):   return np.select([a < 1.1, a < 1.5, a < 1.7, a < 1.85], ["~1:1 (<1.1)", "1.1-1.5", "1.5-1.7", "1.7-1.85 (~16:9)"], ">=1.85")
def fps_bucket(f):     return np.select([f <= 8.5, f <= 15, f <= 24.5], ["<=8", "9-15", "16-24"], ">24")
def dur_bucket(d):     return np.select([d <= 2.05, d <= 5, d <= 15], ["<=2s", "2-5s", "5-15s"], ">15s")


def load(variant, manifest):
    m = pd.read_parquet(manifest)
    meta = json.loads((ROOT / "embeddings" / f"s1_{variant}.ids.json").read_text())
    E = np.load(ROOT / "embeddings" / f"s1_{variant}.npy")
    pos = {s: i for i, s in enumerate(meta["sample_ids"])}
    keep = m.sample_id.isin(pos).values
    m = m[keep].reset_index(drop=True)
    E = E[[pos[s] for s in m.sample_id]]
    m["aspect"] = m.width / m.height
    tert = np.quantile(m.video_bitrate_bps, [1 / 3, 2 / 3])
    m["height_bucket"] = height_bucket(m.height.values); m["aspect_class"] = aspect_class(m.aspect.values)
    m["fps_bucket"] = fps_bucket(m.frame_rate.values); m["dur_bucket"] = dur_bucket(m.duration_sec.values)
    m["bitrate_tertile"] = np.select([m.video_bitrate_bps <= tert[0], m.video_bitrate_bps <= tert[1]], ["low", "mid"], "high")
    return m, E.mean(1), meta, tert


def meta_X(m):
    X = pd.DataFrame({"width": m.width, "height": m.height, "aspect": m.aspect, "fps": m.frame_rate,
                      "duration": m.duration_sec, "bitrate": m.video_bitrate_bps})
    for c in sorted(m.codec.unique()):
        X[f"codec_{c}"] = (m.codec == c).astype(float)
    return X.values.astype(float)


def clf(kind):
    if kind == "meta":   # as m8 logreg: log1p + standardise
        return make_pipeline(FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None))), StandardScaler(), LogisticRegression(max_iter=3000))
    inner = GridSearchCV(LogisticRegression(max_iter=3000), {"C": C_GRID}, cv=StratifiedKFold(3, shuffle=True, random_state=SEED), scoring="roc_auc")
    return make_pipeline(StandardScaler(), inner)


def fit_auc(kind, Xtr, ytr, Xte, yte):
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return None, None
    model = clf(kind).fit(Xtr, ytr)
    C = model[-1].best_params_["C"] if kind != "meta" else None
    return float(roc_auc_score(yte, model.predict_proba(Xte)[:, 1])), C


def splits_i(m):
    """leave-one-fake-generator-out within its pair; 25% of that pair's reals held out (seed 0 per pair)."""
    out = []
    for pair in ("Pair1", "Pair2"):
        reals = np.where((m.pair == pair) & (m.label == "real"))[0]
        te_real = set(np.random.default_rng(SEED).permutation(reals)[: len(reals) // 4].tolist())
        for gen in sorted(m.loc[(m.pair == pair) & (m.label == "fake"), "generator_or_method"].unique()):
            idx = np.arange(len(m))
            tr = idx[(m.pair == pair).values & ((((m.label == "real").values) & ~np.isin(idx, list(te_real))) | ((m.label == "fake").values & (m.generator_or_method != gen).values))]
            te = idx[np.isin(idx, list(te_real)) | ((m.pair == pair).values & (m.generator_or_method == gen).values)]
            out.append((f"{pair}/{gen}", tr, te))
    return out


def splits_ii(m):
    idx = np.arange(len(m))
    return [(f"train {a} -> test {b}", idx[(m.pair == a).values], idx[(m.pair == b).values]) for a, b in (("Pair1", "Pair2"), ("Pair2", "Pair1"))]


def splits_iii(m, y):
    return [(f"fold{k}", tr, te) for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))]


def probe_block(m, Xe):
    y = (m.label == "fake").astype(int).values
    Xm = meta_X(m); Xc = np.hstack([Xe, StandardScaler().fit(Xm).transform(np.log1p(np.clip(Xm, 0, None)))])
    res = {}
    for name, sp in (("i_leave_generator", splits_i(m)), ("ii_hold_out_pair", splits_ii(m)), ("iii_random_5fold", splits_iii(m, y))):
        rows = {}
        for key, tr, te in sp:
            r = {}
            for kind, X in (("emb", Xe), ("meta", Xm), ("emb+meta", Xc)):
                a, C = fit_auc(kind if kind != "emb+meta" else "emb", X[tr], y[tr], X[te], y[te])
                r[kind] = a
                if C is not None:
                    r[f"{kind}_C"] = C
            r["n_test"] = int(len(te)); r["n_test_fake"] = int(y[te].sum())
            rows[key] = r
        means = {k: (float(np.mean([v[k] for v in rows.values() if v.get(k) is not None])) if any(v.get(k) is not None for v in rows.values()) else None)
                 for k in ("emb", "meta", "emb+meta")}
        res[name] = {"per_split": rows, "mean": means}
    return res


def recover_block(m, Xe):
    """Probe metadata classes from embeddings: leave-generator-out folds (strict) and random stratified 5-fold."""
    out = {}
    for field in ("height_bucket", "aspect_class", "bitrate_tertile", "fps_bucket", "dur_bucket"):
        t = m[field].values
        res = {"classes": {k: int(v) for k, v in pd.Series(t).value_counts().items()}}
        for name, sp in (("leave_generator", splits_i(m)), ("random_5fold", [(k, tr, te) for k, tr, te in splits_iii(m, t)])):
            acc, bacc, base, base_bacc = [], [], [], []
            for _, tr, te in sp:
                if len(set(t[tr])) < 2:
                    continue
                model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)).fit(Xe[tr], t[tr])
                p = model.predict(Xe[te])
                maj = pd.Series(t[tr]).value_counts().index[0]
                acc.append(float((p == t[te]).mean())); bacc.append(float(balanced_accuracy_score(t[te], p)))
                base.append(float((t[te] == maj).mean())); base_bacc.append(float(balanced_accuracy_score(t[te], np.full(len(te), maj))))
            res[name] = {"accuracy": float(np.mean(acc)), "balanced_accuracy": float(np.mean(bacc)),
                         "majority_baseline_accuracy": float(np.mean(base)), "majority_baseline_balanced": float(np.mean(base_bacc)), "folds": len(acc)}
        out[field] = res
    return out


def matched_subset(m, seed=SEED, fields=("height_bucket", "aspect_class", "fps_bucket", "dur_bucket")):
    """Bins = product of `fields` (default: height bucket x aspect class x fps bucket x duration bucket, as asked);
    keep bins with both labels; equal n of real and fake per bin (seeded)."""
    m = m.copy(); m["bin"] = m[list(fields)].astype(str).agg("|".join, axis=1)
    rng = np.random.default_rng(seed); keep = []
    bins = {}
    for b, g in m.groupby("bin"):
        r, f = g.index[g.label == "real"].values, g.index[g.label == "fake"].values
        bins[b] = {"real": int(len(r)), "fake": int(len(f))}
        k = min(len(r), len(f))
        if k:
            keep += list(rng.choice(r, k, replace=False)) + list(rng.choice(f, k, replace=False))
    return sorted(keep), bins


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--variant", required=True)
    ap.add_argument("--manifest", default=str(ROOT / "manifests" / "s1.parquet"))
    a = ap.parse_args()
    m, Xe, meta, tert = load(a.variant, a.manifest)
    res = {"variant": a.variant, "n": len(m), "embed_ms_per_video": meta["ms_per_video"], "bitrate_tertile_edges_bps": tert.tolist(), "C_grid": C_GRID, "seed": SEED}
    res["B_probes"] = probe_block(m, Xe)
    res["C_recoverability"] = recover_block(m, Xe)
    keep, bins = matched_subset(m)
    ms = m.loc[keep].reset_index(drop=True); Xs = Xe[keep]
    res["D_matched"] = {"n": len(ms), "bins": bins,
                        "by_stratum": ms.groupby("generator_or_method").size().to_dict(),
                        "generators_with_no_real_overlap": sorted(set(m.loc[m.label == "fake", "generator_or_method"]) - set(ms.generator_or_method))}
    res["D_matched"]["probes"] = probe_block(ms, Xs) if len(ms) >= 50 else None
    # supplementary D': match only on fields a per-frame model can see (height bucket x aspect class)
    keep2, bins2 = matched_subset(m, fields=("height_bucket", "aspect_class"))
    ms2 = m.loc[keep2].reset_index(drop=True)
    res["D2_matched_visible"] = {"n": len(ms2), "bins": bins2, "by_stratum": ms2.groupby("generator_or_method").size().to_dict(),
                                 "generators_with_no_real_overlap": sorted(set(m.loc[m.label == "fake", "generator_or_method"]) - set(ms2.generator_or_method)),
                                 "probes": probe_block(ms2, Xe[keep2]) if len(ms2) >= 50 else None}
    out = ROOT / "manifests" / f"m9_{a.variant}.json"
    out.write_text(json.dumps(res, indent=1, default=str))
    B = res["B_probes"]
    print(json.dumps({"B_means": {k: v["mean"] for k, v in B.items()},
                      "B_i": {k: {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in B["i_leave_generator"]["per_split"].items()},
                      "C": {f: {s: {k: round(v, 3) for k, v in r[s].items() if k != "folds"} for s in ("leave_generator", "random_5fold")} for f, r in res["C_recoverability"].items()},
                      "D_n": res["D_matched"]["n"], "D_by": res["D_matched"]["by_stratum"], "D_none": res["D_matched"]["generators_with_no_real_overlap"],
                      "D_means": {k: v["mean"] for k, v in res["D_matched"]["probes"].items()} if res["D_matched"]["probes"] else None,
                      "D2_n": res["D2_matched_visible"]["n"], "D2_by": res["D2_matched_visible"]["by_stratum"], "D2_none": res["D2_matched_visible"]["generators_with_no_real_overlap"],
                      "D2_means": {k: v["mean"] for k, v in res["D2_matched_visible"]["probes"].items()} if res["D2_matched_visible"]["probes"] else None}, indent=1))


if __name__ == "__main__":
    main()
