"""P26 step 7(a): frozen-CLIP probe trained on a given pool, scored on the scene sets Runs C, D and E are evaluated on.

python scripts/scene_probe_eval.py --pool scene|face|joint   -> reports/data/eval_scene_probe_<pool>.json
Pools: scene = S-N2 train role without Mora (Run C's pool); face = face train role without simswap (Run D's pool);
joint = both (Run E's pool). Sets: test_seen (r2), Mora hold-out (r2, r1), balanced subsample sub3k (r2, r1);
r1 sets use the r1 cache. Metrics: AUC [bootstrap 95% CI], balanced accuracy, duration-stratified AUC, metadata-only AUC.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from eval_face import N2C_COCO, coco_train_ids, scene_pool_ids  # noqa: E402
from frozen_baselines_c import N2C, R1C, block  # noqa: E402
from dfd.eval.duration_strat import metadata_only_auc  # noqa: E402
from dfd.eval.frozen_probe import load_embeddings, matrix, score, train_probe  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True, choices=["scene", "face", "joint", "joint3"])
    a = ap.parse_args()
    fsp = pd.read_csv(REPO / "splits" / "holdout_face_primary.csv.gz")
    face_train = fsp[fsp.role == "train"].rename(columns={"video_id": "sample_id"})[["sample_id", "label"]]
    pool = {"scene": scene_pool_ids, "face": lambda: face_train, "joint": lambda: pd.concat([scene_pool_ids(), face_train]),
            "joint3": lambda: pd.concat([scene_pool_ids(), face_train, coco_train_ids()])}[a.pool]()
    sp = pd.read_csv(REPO / "splits" / "holdout_r2_primary.csv.gz").rename(columns={"video_id": "sample_id"})
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet"); r1 = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet")
    n2s = n2.merge(sp[["sample_id", "role", "in_test_holdout"]], on="sample_id")
    pre = pd.read_parquet(ROOT / "manifests" / "n2eval.parquet", columns=["sample_id", "set"])
    sub3k = set(pre[pre["set"].fillna("").str.contains("sub3k")].sample_id)
    ho = n2s[n2s.in_test_holdout.astype(bool)]
    sets = {"test_seen_n2": (n2s[n2s.role == "test_seen"], N2C), "holdout_n2": (ho, N2C), "holdout_r1": (r1[r1.sample_id.isin(ho.sample_id)], R1C),
            "sub3k_n2": (n2[n2.sample_id.isin(sub3k)], N2C), "sub3k_r1": (r1[r1.sample_id.isin(sub3k)], R1C)}
    e2 = load_embeddings([N2C, N2C_COCO], set(pool.sample_id) | {s for d, c in sets.values() if c == N2C for s in d.sample_id})
    e1 = load_embeddings([R1C], {s for d, c in sets.values() if c == R1C for s in d.sample_id})
    pool = pool[pool.sample_id.isin(e2)]
    probe = train_probe(matrix(e2, pool.sample_id), (pool.label == "fake").astype(int).values)
    out = {"pool": a.pool, "train_videos": len(pool), "sets": {}}
    for name, (df, c) in sets.items():
        emb = e2 if c == N2C else e1
        df = df[df.sample_id.isin(emb)].reset_index(drop=True)
        y = (df.label == "fake").astype(int).values
        out["sets"][name] = {**block(y, score(probe, matrix(emb, df.sample_id)), df), "n": len(df), "metadata_only_auc": metadata_only_auc(df)}
        print(a.pool, name, round(out["sets"][name]["auc"], 3), flush=True)
    (REPO / "reports" / "data" / f"eval_scene_probe_{a.pool}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
