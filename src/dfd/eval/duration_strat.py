"""Duration-stratified evaluation: AUC inside duration bins, so that a model cannot score by clip length alone.

duration_stratified_auc(labels, scores, durations) -> {"bins": [...], "weighted_auc": ..., "n_bins_used": ...}
  bins: fixed edges in seconds (default 0, 2, 3, 5, 8, 12, 20, 40, inf); a bin is used only if it holds at least
  `min_per_class` real AND `min_per_class` fake videos (default 200). weighted_auc = mean of the used bins' AUCs weighted
  by their video counts (NaN if no bin qualifies). Inside a bin, real and fake have similar durations, so the AUC there is
  the signal not explained by duration.
metadata_only_auc(df, cols, seed) -> 5-fold stratified CV AUC of seeded gradient-boosted trees on the given metadata
  columns (the reference line: how far metadata alone separates the set).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dfd.train.metrics import auc

DEFAULT_EDGES = (0.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0, float("inf"))


def duration_stratified_auc(labels, scores, durations, edges=DEFAULT_EDGES, min_per_class: int = 200) -> dict:
    y, s, d = np.asarray(labels).astype(int), np.asarray(scores, float), np.asarray(durations, float)
    bins, used = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (d >= lo) & (d < hi)
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        b = {"lo": lo, "hi": hi, "n_fake": n1, "n_real": n0, "auc": None, "used": False}
        if n1 >= min_per_class and n0 >= min_per_class:
            b["auc"], b["used"] = auc(y[m], s[m]), True
            used.append(b)
        bins.append(b)
    w = sum(b["n_fake"] + b["n_real"] for b in used)
    wauc = float(sum(b["auc"] * (b["n_fake"] + b["n_real"]) for b in used) / w) if used else float("nan")
    return {"bins": bins, "weighted_auc": wauc, "n_bins_used": len(used), "n_in_used_bins": int(w), "min_per_class": min_per_class}


def metadata_only_auc(df: pd.DataFrame, cols=("width", "height", "duration_sec", "video_bitrate_bps"), seed: int = 0) -> float:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    y = (df.label == "fake").astype(int).values
    if y.min() == y.max() or min(y.sum(), (1 - y).sum()) < 5:
        return float("nan")
    X = df[list(cols)].astype(float).values
    leaf = 20 if len(y) >= 200 else max(1, len(y) // 10)
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200, random_state=seed, min_samples_leaf=leaf), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    return auc(y, p)
