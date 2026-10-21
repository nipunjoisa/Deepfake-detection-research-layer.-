"""Binary-detection metrics (fake = positive class, scores are logits or any monotone score)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def auc(labels, scores) -> float:
    """ROC AUC by the Mann-Whitney rank statistic (ties get average ranks). NaN if one class is missing."""
    y = np.asarray(labels).astype(int)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(np.asarray(scores, dtype=float)).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def balanced_accuracy(labels, scores, threshold: float = 0.0) -> float:
    """Mean of recall on fakes and recall on reals at `threshold` on the logit (0.0 = probability 0.5)."""
    y = np.asarray(labels).astype(int)
    pred = (np.asarray(scores, dtype=float) > threshold).astype(int)
    if (y == 1).sum() == 0 or (y == 0).sum() == 0:
        return float("nan")
    return float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))
