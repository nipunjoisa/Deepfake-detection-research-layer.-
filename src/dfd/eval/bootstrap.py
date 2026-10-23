"""Bootstrap confidence intervals: plain (per video) and clustered (resample clusters, e.g. FF++ original ids)."""
from __future__ import annotations

import numpy as np

from dfd.train.metrics import auc, balanced_accuracy


def cluster_bootstrap(labels, scores, clusters, n: int = 1000, seed: int = 0) -> dict:
    """Resample cluster ids with replacement; every video of a drawn cluster enters (with multiplicity). Returns
    {"auc_ci95": [lo, hi], "bal_acc_ci95": [lo, hi], "n_clusters": k, "n_valid": m} (resamples with one class only are skipped)."""
    y, s, c = np.asarray(labels).astype(int), np.asarray(scores, float), np.asarray(clusters)
    ids, inv = np.unique(c, return_inverse=True)
    members = [np.flatnonzero(inv == k) for k in range(len(ids))]
    rng = np.random.default_rng(seed)
    a, b = [], []
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(ids), len(ids))])
        if y[idx].min() == y[idx].max():
            continue
        a.append(auc(y[idx], s[idx])); b.append(balanced_accuracy(y[idx], s[idx]))
    if not a:
        return {"auc_ci95": [float("nan")] * 2, "bal_acc_ci95": [float("nan")] * 2, "n_clusters": len(ids), "n_valid": 0}
    return {"auc_ci95": [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))],
            "bal_acc_ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_clusters": len(ids), "n_valid": len(a)}
