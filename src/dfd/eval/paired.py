"""Paired cluster bootstrap for the AUC difference between two models scored on the same clips.

paired_bootstrap(labels, scores_a, scores_b, clusters, n=1000, seed=0) -> {"auc_a", "auc_b", "delta" (= auc_a - auc_b),
  "delta_ci95", "sign_flip_frac", "n_valid", "n_clusters"}
Each resample draws cluster ids with replacement (all videos of a drawn cluster enter, with multiplicity) and scores BOTH
models on the same resampled videos, so the shared difficulty of the clips cancels. sign_flip_frac = fraction of valid
resamples whose delta has the opposite sign to the observed delta (0 when delta is 0 and every resample is 0); a small value
with a CI excluding 0 means the ordering of the two models is stable. Resamples with a single class are skipped.
Clusters: source clip / FF++ original id / GenVidBench pair id (use one id per video to get a plain per-video bootstrap).
"""
from __future__ import annotations

import numpy as np

from dfd.train.metrics import auc


def paired_bootstrap(labels, scores_a, scores_b, clusters, n: int = 1000, seed: int = 0) -> dict:
    y, a, b, c = np.asarray(labels).astype(int), np.asarray(scores_a, float), np.asarray(scores_b, float), np.asarray(clusters)
    if not (len(y) == len(a) == len(b) == len(c)):
        raise ValueError("labels, both score vectors and clusters must have the same length")
    ids, inv = np.unique(c, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    obs = auc(y, a) - auc(y, b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        if y[idx].min() == y[idx].max():
            continue
        d.append(auc(y[idx], a[idx]) - auc(y[idx], b[idx]))
    d = np.asarray(d)
    if not len(d):
        nan = float("nan")
        return {"auc_a": auc(y, a), "auc_b": auc(y, b), "delta": obs, "delta_ci95": [nan, nan], "sign_flip_frac": nan, "n_valid": 0, "n_clusters": len(ids)}
    flip = float((d * np.sign(obs) < 0).mean()) if obs != 0 else float((d != 0).mean())
    return {"auc_a": auc(y, a), "auc_b": auc(y, b), "delta": float(obs), "delta_ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "sign_flip_frac": flip, "n_valid": int(len(d)), "n_clusters": int(len(ids))}
