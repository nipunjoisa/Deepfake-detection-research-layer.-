"""Early shortcut-audit numbers on S1 (PRELIMINARY; 2,800 videos). Definitions are in reports/m8-audit-s1.md.

python scripts/audit_s1.py motion     # motion proxy from the raw S1 videos (6 workers) -> manifests/s1_motion.parquet
python scripts/audit_s1.py report     # metadata distributions, motion comparison, metadata-only probe -> manifests/s1_audit.json
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
MAN = ROOT / "manifests"
EXTRACT = ROOT / "scratch" / "extract" / "s1"
WINDOW_SEC, SIDE = 2.0, 112
WORKERS = min(6, int(os.environ.get("DFD_MAX_WORKERS", "6")))


def motion(path: str) -> dict:
    """Frames with pts in [0, 2.0) s from the start at native fps -> 112x112 gray -> mean |f_t - f_{t-1}| per pair of
    consecutive frames; returns the mean and std over the window and the number of frames used."""
    import av
    frames = []
    with av.open(path) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        tb, t0 = st.time_base, st.start_time or 0
        for fr in c.decode(st):
            t = float((fr.pts - t0) * tb) if fr.pts is not None else len(frames) / float(st.average_rate or 1)
            if t >= WINDOW_SEC:
                break
            frames.append(fr.reformat(width=SIDE, height=SIDE, format="gray").to_ndarray().astype(np.float32))
    if len(frames) < 2:
        return {"motion_mean": None, "motion_std": None, "motion_frames": len(frames)}
    d = np.array([np.abs(b - a).mean() for a, b in zip(frames, frames[1:])])
    return {"motion_mean": float(d.mean()), "motion_std": float(d.std()), "motion_frames": len(frames)}


def _m(args):
    sid, p = args
    try:
        return {"sample_id": sid, **motion(p)}
    except Exception as e:  # noqa: BLE001
        return {"sample_id": sid, "motion_error": repr(e)[:200]}


def cmd_motion():
    m = pd.read_parquet(MAN / "s1.parquet")
    jobs = [(r.sample_id, str(EXTRACT / Path(r.archive).stem / r.member_path)) for r in m.itertuples()]
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(_m, jobs, chunksize=8))
    pd.DataFrame(res).to_parquet(MAN / "s1_motion.parquet", index=False)
    print(pd.DataFrame(res).describe().to_string())


def features(df: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame({"width": df.width, "height": df.height, "aspect": df.width / df.height, "fps": df.frame_rate,
                      "duration": df.duration_sec, "bitrate": df.video_bitrate_bps})
    for c in sorted(df.codec.unique()):
        X[f"codec_{c}"] = (df.codec == c).astype(float)
    return X


def models():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    log1p = FunctionTransformer(lambda x: np.log1p(np.clip(x, 0, None)))
    return {"gbt": lambda: HistGradientBoostingClassifier(max_iter=200, random_state=0),
            "logreg": lambda: make_pipeline(log1p, StandardScaler(), LogisticRegression(max_iter=2000))}


def auc(model_fn, Xtr, ytr, Xte, yte):
    from sklearn.metrics import roc_auc_score
    m = model_fn().fit(Xtr, ytr)
    return float(roc_auc_score(yte, m.predict_proba(Xte)[:, 1]))


def cmd_report():
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    m = pd.read_parquet(MAN / "s1.parquet")
    mo = pd.read_parquet(MAN / "s1_motion.parquet")
    m = m.merge(mo, on="sample_id", how="left")
    m["aspect"] = m.width / m.height
    y = (m.label == "fake").astype(int).values
    X = features(m)
    out = {"n": len(m)}
    # (a) distributions
    dist = {}
    for (pair, gen), g in m.groupby(["pair", "generator_or_method"]):
        q = lambda s: {"min": float(s.min()), "p25": float(s.quantile(.25)), "p50": float(s.median()), "p75": float(s.quantile(.75)), "max": float(s.max())}
        dist[f"{pair}/{gen}"] = {"label": g.label.iloc[0], "n": len(g), "resolution_top": g.resolution.value_counts().head(3).to_dict(),
                                 "aspect": q(g.aspect), "fps": q(g.frame_rate), "duration": q(g.duration_sec), "bitrate_kbps": q(g.video_bitrate_bps / 1e3),
                                 "codec": g.codec.value_counts().to_dict(), "width": q(g.width), "height": q(g.height)}
    out["distributions"] = dist
    # (b) motion
    mot = {"errors": int(mo.get("motion_error", pd.Series(dtype=str)).notna().sum()), "null": int(m.motion_mean.isna().sum()), "by_stratum": {}, "auc_fake_higher": {}}
    for (pair, gen), g in m.groupby(["pair", "generator_or_method"]):
        s = g.motion_mean.dropna()
        mot["by_stratum"][f"{pair}/{gen}"] = {"n": int(len(s)), "p25": float(s.quantile(.25)), "p50": float(s.median()), "p75": float(s.quantile(.75)),
                                              "frames_in_window_p50": float(g.motion_frames.median())}
    for pair, g in m.groupby("pair"):
        g = g.dropna(subset=["motion_mean"])
        mot["auc_fake_higher"][pair] = float(roc_auc_score((g.label == "fake").astype(int), g.motion_mean))
        for gen, gg in g[g.label == "fake"].groupby("generator_or_method"):
            sub = pd.concat([g[g.label == "real"], gg])
            mot["auc_fake_higher"][f"{pair}/{gen}"] = float(roc_auc_score((sub.label == "fake").astype(int), sub.motion_mean))
    g = m.dropna(subset=["motion_mean"]); mot["auc_fake_higher"]["pooled"] = float(roc_auc_score((g.label == "fake").astype(int), g.motion_mean))
    out["motion"] = mot
    # (c) metadata-only probe
    probe = {}
    rng = np.random.default_rng(0)
    for name, mf in models().items():
        res = {"hold_out_generator": {}, "hold_out_pair": {}, "random_5fold": None}
        for pair in ("Pair1", "Pair2"):
            reals = m.index[(m.pair == pair) & (m.label == "real")].values
            perm = rng.permutation(reals); te_real = set(perm[: len(perm) // 4])   # 25% of the pair's reals held out
            for gen in sorted(m.loc[(m.pair == pair) & (m.label == "fake"), "generator_or_method"].unique()):
                tr = m.index[(m.pair == pair) & (((m.label == "real") & ~m.index.isin(te_real)) | ((m.label == "fake") & (m.generator_or_method != gen)))]
                te = m.index[(m.index.isin(te_real)) | ((m.pair == pair) & (m.generator_or_method == gen))]
                res["hold_out_generator"][f"{pair}/{gen}"] = auc(mf, X.loc[tr], y[tr], X.loc[te], y[te])
        for tr_pair, te_pair in (("Pair1", "Pair2"), ("Pair2", "Pair1")):
            tr, te = m.index[m.pair == tr_pair], m.index[m.pair == te_pair]
            res["hold_out_pair"][f"train {tr_pair} -> test {te_pair}"] = auc(mf, X.loc[tr], y[tr], X.loc[te], y[te])
        aucs = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            aucs.append(auc(mf, X.iloc[tr], y[tr], X.iloc[te], y[te]))
        res["random_5fold"] = {"mean": float(np.mean(aucs)), "folds": aucs}
        res["hold_out_generator_mean"] = float(np.mean(list(res["hold_out_generator"].values())))
        probe[name] = res
    # single-feature AUCs (pooled, direction-free: max(auc, 1-auc))
    single = {}
    for c in ["width", "height", "aspect", "fps", "duration", "bitrate"]:
        a = roc_auc_score(y, X[c]); single[c] = {"auc": float(a), "direction_free": float(max(a, 1 - a))}
    probe["single_feature_pooled"] = single
    out["metadata_probe"] = probe
    (MAN / "s1_audit.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({"motion_auc": mot["auc_fake_higher"], "probe": {k: v for k, v in probe.items()}}, indent=1))


if __name__ == "__main__":
    {"motion": cmd_motion, "report": cmd_report}[sys.argv[1]]()
