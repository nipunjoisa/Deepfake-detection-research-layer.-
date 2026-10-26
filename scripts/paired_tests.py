"""Paired bootstrap tests (dfd.eval.paired) between two trained models on the sets both were scored on. PRELIMINARY (single seed).

python scripts/paired_tests.py [--pairs C:C2,C2:E,D:E] [--out m30]   -> reports/data/<out>_paired.json, reports/data/<out>_paired.md
Sets (cached logits in runs/<run>/preds/): scene sets of m24 (test_seen r2, Mora hold-out r2/r1, sub3k r2/r1; clusters = GenVidBench pair id,
else the video itself), face sets of m24 (test_seen, simswap hold-out, all-data secondary, overall; clusters = FF++ original id), and
the cross-dataset sets of m28 (CoCoVideo test, Jimeng, Vivago, DF26 pooled open and closed; clusters = CoCoVideo pair id / the video).
delta = AUC(first) - AUC(second); 1,000 cluster resamples, seed 0, both models scored on the same resampled videos.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from dfd.eval.paired import paired_bootstrap  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RUNS = {"L": "p36_long_s0", "S1": "p34_L1_s1", "S2": "p34_L1_s2", "G": "p33_G_effort", "C": "p24_C_r2_mora", "C2": "p26_C2_scene_lr1e-3", "D": "p26_D_face", "E": "p26_E_joint", "F": "p32_F_joint3"}
CLUSTER_KEY = "cluster"


def preds(run: str, name: str):
    p = ROOT / "runs" / run / "preds" / f"{name}.parquet"
    return pd.read_parquet(p).set_index("sample_id") if p.exists() else None


def scene_sets() -> dict:
    """{set label: (preds file, sample_id -> cluster Series)}"""
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "pair_id"])
    cl = pd.Series(np.where(n2.pair_id.notna(), n2.pair_id.astype(str), n2.sample_id), index=n2.sample_id)
    def only(name):                                     # the set = the videos the reference run (Run E) scored under this cache name
        ref = preds(RUNS["E"], name)
        return cl[cl.index.isin(ref.index)]
    return {"scene test_seen r2": ("a_test_seen_n2", only("a_test_seen_n2")), "scene Mora hold-out r2": ("b_holdout_n2", only("b_holdout_n2")),
            "scene Mora hold-out r1": ("b_holdout_r1", only("b_holdout_r1")), "scene sub3k r2": ("c_sub3k_n2", only("c_sub3k_n2")),
            "scene sub3k r1": ("c_sub3k_r1", only("c_sub3k_r1"))}


def face_sets() -> dict:
    from eval_face import face_tables, set_masks
    sp, t2, t1 = face_tables()
    out = {}
    for rec, t in (("r2", t2), ("r1", t1)):
        masks = set_masks(t)
        for key, lab in (("a_test_seen", "test_seen"), ("b_holdout", "simswap hold-out"), ("c_all_secondary", "all-data secondary"), ("overall", "overall")):
            if key == "overall" and rec == "r1":
                continue
            ids = t[masks[key].values]
            out[f"face {lab} {rec}"] = (f"face_{rec}", pd.Series(ids.original_id.astype(str).values, index=ids.sample_id.values))
    return out


def xd_sets() -> dict:
    out = {}
    for rec in ("r2", "r1"):
        cm = pd.read_parquet(ROOT / "manifests" / f"cocovideo_{rec}.parquet", columns=["sample_id", "pair_id", "split"])
        cl = pd.Series(np.where(cm.pair_id.notna(), cm.pair_id.astype(str), cm.sample_id), index=cm.sample_id)
        out[f"CoCoVideo test {rec}"] = (f"xd_coco_{rec}", cl[cm.set_index("sample_id").split == "test"])
        ho = pd.read_csv(REPO / "data" / "splits" / "holdout_cocovideo_primary.csv")
        out[f"CoCoVideo Jimeng hold-out {rec}"] = (f"xd_coco_{rec}", cl[cl.index.isin(ho[ho.in_holdout.astype(bool)].sample_id)])
        out[f"CoCoVideo Vivago (exploratory) {rec}"] = (f"xd_coco_{rec}", cl[cl.index.isin(ho[ho.in_alternate.astype(bool)].sample_id)])
        dm = pd.read_parquet(ROOT / "manifests" / f"df26_{rec}.parquet", columns=["sample_id", "label", "closed_source", "generator_or_method"])
        s = pd.Series(dm.sample_id.values, index=dm.sample_id.values)
        closed = dm.closed_source.fillna(False).astype(bool).values
        out[f"DF26 open-weight pooled {rec}"] = (f"xd_df26_{rec}", s[(~closed) | (dm.label == "real").values])
        out[f"DF26 closed-source pooled {rec}"] = (f"xd_df26_{rec}", s[closed | (dm.label == "real").values])
        for g in dm.generator_or_method.dropna().unique():                     # per generator vs the shared reals
            out[f"DF26 {g} {rec}"] = (f"xd_df26_{rec}", s[((dm.generator_or_method == g) | (dm.label == "real")).values])
    return out


def compare(ra: str, rb: str, sets: dict) -> list[dict]:
    rows = []
    for label, (pname, cl) in sets.items():
        pa, pb = preds(RUNS[ra], pname), preds(RUNS[rb], pname)
        if pa is None or pb is None:
            continue
        ids = [i for i in cl.index if i in pa.index and i in pb.index]
        if len(ids) < 0.99 * len(cl):                    # a cached file that covers only part of the set must not be read as the set
            continue
        r = paired_bootstrap(pa.loc[ids, "label"].values, pa.loc[ids, "logit"].values, pb.loc[ids, "logit"].values, cl.loc[ids].values)
        rows.append({"pair": f"{ra} vs {rb}", "set": label, "n": len(ids), **r})
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", default="C:C2,C2:E,D:E"); ap.add_argument("--out", default="m30")
    ap.add_argument("--groups", default="scene,face,xd")
    a = ap.parse_args()
    sets = {}
    for g in a.groups.split(","):
        sets.update({"scene": scene_sets, "face": face_sets, "xd": xd_sets}[g]())
    rows = []
    for pr in a.pairs.split(","):
        x, y = pr.split(":")
        rows += compare(x, y, sets)
        print(pr, "done", flush=True)
    (REPO / "reports" / "data" / f"{a.out}_paired.json").write_text(json.dumps(rows, indent=1, default=float))
    L = ["| pair (first − second) | set | n | AUC first | AUC second | Δ AUC [95% CI] | sign flips | verdict |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["delta_ci95"]
        v = "first better" if lo > 0 else "second better" if hi < 0 else "inside noise"
        L.append(f"| {r['pair']} | {r['set']} | {r['n']} | {r['auc_a']:.3f} | {r['auc_b']:.3f} | {r['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] | {r['sign_flip_frac']:.3f} | {v} |")
    (REPO / "reports" / "data" / f"{a.out}_paired.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
