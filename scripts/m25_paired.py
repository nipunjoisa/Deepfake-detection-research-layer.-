"""m25: paired bootstrap of the AUC difference between ablation variants on the SAME test videos (1,000 resamples, seed 0).

python scripts/m25_paired.py -> reports/data/m25_paired.json
Uses the cached logits in <data_root>/runs/<run>/preds/. Covers test-sample noise only: it says nothing about seed-to-seed or
learning-rate variation (single seed, untuned lr).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("C:/dfd-data/r2_subset/runs")
RUNS = {"LayerNorm-only": "m25_ln", "Effort": "m25_effort", "DevFD": "m25_devfd"}
SETS = {"test_seen (3,000)": "a_test_seen_3k", "hold-out Mora vs same-pair reals (5,341)": "b_holdout", "balanced random (3,000)": "c_balanced_3k"}


def auc(y, s):
    from dfd.train.metrics import auc as _a
    return _a(y, s)


def main():
    import sys
    sys.path.insert(0, str(REPO / "src"))
    out = {}
    for sname, f in SETS.items():
        p = {k: pd.read_parquet(ROOT / r / "preds" / f"{f}.parquet").set_index("sample_id") for k, r in RUNS.items()}
        ids = p["LayerNorm-only"].index
        assert all(p[k].index.equals(ids) or set(p[k].index) == set(ids) for k in p)
        y = p["LayerNorm-only"].label.values
        s = {k: p[k].loc[ids].logit.values for k in p}
        rng = np.random.default_rng(0)
        idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
        idx = [i for i in idx if y[i].min() != y[i].max()]
        pairs = [("Effort", "LayerNorm-only"), ("DevFD", "LayerNorm-only"), ("DevFD", "Effort")]
        out[sname] = {}
        for a, b in pairs:
            d = np.array([auc(y[i], s[a][i]) - auc(y[i], s[b][i]) for i in idx])
            pt = auc(y, s[a]) - auc(y, s[b])
            out[sname][f"{a} - {b}"] = {"delta_auc": round(float(pt), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
    (REPO / "reports" / "data" / "m25_paired.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
