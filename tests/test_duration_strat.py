"""Duration-stratified AUC: a pure duration shortcut collapses inside bins; a real signal does not."""
import numpy as np
import pandas as pd
import pytest

from dfd.eval.duration_strat import duration_stratified_auc, metadata_only_auc


def data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    d = np.where(y == 1, rng.uniform(1, 6, n), rng.uniform(4, 30, n))      # fakes shorter, overlapping in 4-6 s
    return y, d, rng


def test_duration_shortcut_vanishes_within_bins():
    y, d, rng = data()
    score = -d                                                            # "shorter = fake": pure duration shortcut
    r = duration_stratified_auc(y, score, d, edges=(0, 4, 5, 6, 100), min_per_class=50)
    from dfd.train.metrics import auc
    assert auc(y, score) > 0.9
    used = [b for b in r["bins"] if b["used"]]
    assert used and all(b["lo"] >= 4 for b in used)                       # only the overlapping bins qualify
    assert 0.35 < r["weighted_auc"] < 0.65


def test_real_signal_survives_within_bins():
    y, d, rng = data(seed=1)
    score = y + rng.normal(0, 0.5, len(y))                                 # independent of duration
    r = duration_stratified_auc(y, score, d, edges=(0, 4, 5, 6, 100), min_per_class=50)
    assert r["weighted_auc"] > 0.85


def test_min_per_class_and_nan():
    y = np.array([1] * 10 + [0] * 10)
    r = duration_stratified_auc(y, y.astype(float), np.arange(20.0), min_per_class=200)
    assert r["n_bins_used"] == 0 and np.isnan(r["weighted_auc"])


def test_metadata_only_auc():
    y, d, rng = data(n=600, seed=2)
    df = pd.DataFrame({"label": np.where(y == 1, "fake", "real"), "width": 256, "height": 256, "duration_sec": d, "video_bitrate_bps": 1e6})
    assert metadata_only_auc(df) > 0.9                                     # duration alone separates most of this set
    df["duration_sec"] = rng.uniform(1, 30, len(df))
    assert metadata_only_auc(df) == pytest.approx(0.5, abs=0.1)
