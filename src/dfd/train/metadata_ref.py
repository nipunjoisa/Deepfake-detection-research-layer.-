"""Metadata-only reference AUC (an automatic shortcut baseline next to every evaluation).

Gradient-boosted trees (sklearn HistGradientBoostingClassifier, max_iter=200, random_state=seed, min_samples_leaf=20 for >= 200
training rows) on the source video's
[fps, height, width, duration, bitrate, codec one-hot], trained on the training rows, scored on each evaluation set.
A value near 1.0 means the set can be separated from container metadata alone (see reports/m8, m12).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dfd.train.metrics import auc

CODECS = ("h264", "mpeg4", "hevc", "vp9", "av1")


def metadata_features(df: pd.DataFrame) -> np.ndarray:
    X = np.column_stack([df.frame_rate.astype(float), df.height.astype(float), df.width.astype(float),
                         df.duration_sec.astype(float), df.video_bitrate_bps.astype(float)])
    codec = np.column_stack([(df.codec == c).astype(float) for c in CODECS])
    return np.hstack([X, codec])


def fit_metadata_model(train_df: pd.DataFrame, seed: int = 0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    need = ("frame_rate", "height", "width", "duration_sec", "video_bitrate_bps", "codec")
    if any(c not in train_df.columns for c in need):
        return None                                    # manifest without source metadata: no reference line
    y = (train_df.label == "fake").astype(int).values
    if y.min() == y.max():
        return None
    # sklearn's default min_samples_leaf=20 cannot split a tiny training set (constant output, AUC 0.5); keep the default
    # for >= 200 rows (every real run) and scale it down only for small sets such as unit tests
    leaf = 20 if len(y) >= 200 else max(1, len(y) // 4)
    return HistGradientBoostingClassifier(max_iter=200, random_state=seed, min_samples_leaf=leaf).fit(metadata_features(train_df), y)


def metadata_auc(model, eval_df: pd.DataFrame) -> float:
    if model is None or eval_df.empty:
        return float("nan")
    s = model.predict_proba(metadata_features(eval_df))[:, 1]
    return auc((eval_df.label == "fake").astype(int).values, s)
