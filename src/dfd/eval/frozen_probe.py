"""Frozen-backbone probe baselines on the embedding caches (FROZEN WORK ONLY; Correction C-1).

load_embeddings(cache_dirs, sample_ids) -> dict sample_id -> mean-pooled 512-d float32 embedding (8 frames averaged)
train_probe(X, y, seed) -> StandardScaler + LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state)
  (the probe of reports/m12, m18, m21: fixed C, standardised, seeded)
score(probe, X) -> decision values (logit scale; fake = positive)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_embeddings(cache_dirs, sample_ids) -> dict:
    want = set(sample_ids)
    out = {}
    for cdir in cache_dirs:
        for js in sorted(Path(cdir).glob("shard_*.json")):
            ids = json.loads(js.read_text())["sample_ids"]
            hit = [j for j, s in enumerate(ids) if s in want and s not in out]
            if not hit:
                continue
            E = np.load(js.with_suffix(".npy"), mmap_mode="r")
            for j in hit:
                out[ids[j]] = np.asarray(E[j], dtype=np.float32).mean(0)
    return out


def matrix(emb: dict, ids) -> np.ndarray:
    return np.stack([emb[s] for s in ids])


def train_probe(X, y, seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state=seed)).fit(X, y)


def score(probe, X) -> np.ndarray:
    return probe.decision_function(X)
