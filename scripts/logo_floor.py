"""m12: leave-one-generator-out (LOGO) floor table on the frozen-CLIP r1 embedding cache (PRELIMINARY; frozen backbone,
linear probe; no training of the backbone). Also the blank-frame check (m12 section 4).

python scripts/logo_floor.py [--allow-partial]
Inputs: $DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_r1 (shards), manifests/genvidbench_r1.parquet,
        splits/genvidbench_r1_split_iid.csv.gz. Output: reports/data/m12_logo_floor.csv, manifests/m12_logo_floor.json.

Video feature = mean of the 8 frame embeddings (float32). Probe = StandardScaler + LogisticRegression(C=0.01,
class_weight="balanced", max_iter=3000, random_state=0). Metadata references = HistGradientBoostingClassifier
(max_iter=200, random_state=0) on [fps, height, width, duration, bitrate, codec one-hot] ("metadata"), [width, height]
("resolution"), [fps] ("fps"). Train rows always come from split_iid == train, test rows from split_iid == test.
Rows:
  (a) random split: all labelled train -> all labelled test.
  (b) LOGO for generator g in pair P: train = train rows of everything except g; test = test rows of g (fake) vs
      (b-same) test reals of P, (b-other) test reals of the other pair.
  (c) pair hold-out: train = train rows of pair A; test = test rows of pair B (fake + real).
AUC = ROC AUC (fake = positive); balanced accuracy at the probe's 0.5 threshold (class-balanced weights).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
REPO = Path(__file__).resolve().parents[1]
CACHE = ROOT / "embeddings" / "clip_vitb16_frozen_r1"
C, SEED = 0.01, 0
GENS = {"Pair1": ["ModelScope", "Pika", "Text2Video-Zero", "VideoCrafter2"], "Pair2": ["CogVideo", "Mora", "MuseV", "SVD"]}


def load(allow_partial: bool):
    m = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet",
                        columns=["sample_id", "pair", "label", "generator_or_method", "width", "height", "frame_rate", "duration_sec",
                                 "video_bitrate_bps", "codec", "n_constant_frames"])
    s = pd.read_csv(REPO / "splits" / "genvidbench_r1_split_iid.csv.gz", usecols=["sample_id", "split_iid"])
    m = m.merge(s, on="sample_id")
    m = m[m.pair != "6.7m"].reset_index(drop=True)
    pos = {sid: i for i, sid in enumerate(m.sample_id)}
    X = np.full((len(m), 512), np.nan, np.float32)
    for js in sorted(CACHE.glob("shard_*.json")):
        meta = json.loads(js.read_text())
        E = np.load(CACHE / (js.stem + ".npy"))
        for j, sid in enumerate(meta["sample_ids"]):
            if sid in pos:
                X[pos[sid]] = E[j].astype(np.float32).mean(0)
    have = ~np.isnan(X).any(1)
    if not have.all():
        if not allow_partial:
            raise SystemExit(f"{(~have).sum()} labelled videos have no embedding yet")
        print(f"PARTIAL: using {have.sum()} of {len(m)} labelled videos")
        m, X = m[have].reset_index(drop=True), X[have]
    return m, X


def meta_X(m, kind):
    if kind == "resolution":
        return m[["width", "height"]].values.astype(float)
    if kind == "fps":
        return m[["frame_rate"]].values.astype(float)
    X = m[["frame_rate", "height", "width", "duration_sec", "video_bitrate_bps"]].copy()
    for c in ["h264", "mpeg4"]:
        X[f"codec_{c}"] = (m.codec == c).astype(float)
    return X.values.astype(float)


def scores(Xtr, ytr, Xte, yte, model):
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, p)), float(balanced_accuracy_score(yte, (p >= 0.5).astype(int)))


def evaluate(m, X, tr, te, name, extra=None):
    y = (m.label == "fake").astype(int).values
    row = {"row": name, **(extra or {}), "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_test_fake": int(y[te].sum()), "n_test_real": int((1 - y[te]).sum())}
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=SEED))
    row["clip_auc"], row["clip_bal_acc"] = scores(X[tr], y[tr], X[te], y[te], probe)
    for kind in ("metadata", "resolution", "fps"):
        Mx = meta_X(m, kind)
        row[f"{kind}_auc"], row[f"{kind}_bal_acc"] = scores(Mx[tr], y[tr], Mx[te], y[te], HistGradientBoostingClassifier(max_iter=200, random_state=SEED))
    row["metadata_degenerate"] = row["metadata_auc"] >= 0.99
    return row


def table(m, X):
    rows = []
    tr_all, te_all = (m.split_iid == "train").values, (m.split_iid == "test").values
    rows.append(evaluate(m, X, tr_all, te_all, "(a) random split", {"held_out": "-", "test_reals": "both pairs"}))
    for pair, gens in GENS.items():
        other = "Pair2" if pair == "Pair1" else "Pair1"
        for g in gens:
            tr = tr_all & (m.generator_or_method != g).values
            fake = te_all & (m.generator_or_method == g).values
            for which, rp in (("same pair", pair), ("other pair", other)):
                te = fake | (te_all & (m.label == "real").values & (m.pair == rp).values)
                rows.append(evaluate(m, X, tr, te, f"(b) LOGO {g}", {"held_out": g, "pair": pair, "test_reals": f"{which} ({rp})"}))
    for a, b in (("Pair1", "Pair2"), ("Pair2", "Pair1")):
        rows.append(evaluate(m, X, tr_all & (m.pair == a).values, te_all & (m.pair == b).values, f"(c) train {a} -> test {b}",
                             {"held_out": b, "test_reals": b}))
    return pd.DataFrame(rows)


def blank_check(m, X):
    b = m.n_constant_frames > 0
    out = {"n_flagged_labelled": int(b.sum()),
           "by_generator": m[b].groupby("generator_or_method").size().to_dict(),
           "by_label": m[b].groupby("label").size().to_dict(), "by_pair": m[b].groupby("pair").size().to_dict(),
           "by_split": m[b].groupby("split_iid").size().to_dict(),
           "share_by_generator": (m[b].groupby("generator_or_method").size() / m.groupby("generator_or_method").size()).fillna(0).round(5).to_dict(),
           "n_constant_frames_hist": m[b].n_constant_frames.value_counts().sort_index().to_dict()}
    tr_all, te_all = (m.split_iid == "train").values, (m.split_iid == "test").values
    out["with"] = evaluate(m, X, tr_all, te_all, "(a) random, with blank-frame videos")
    keep = ~b.values
    out["without"] = evaluate(m, X, tr_all & keep, te_all & keep, "(a) random, without blank-frame videos")
    y = (m.label == "fake").astype(int).values
    # how separable are the flagged videos themselves (within-test AUC on the flagged subset only, if both labels present)
    sub = te_all & b.values
    out["flagged_test_counts"] = {"fake": int(y[sub].sum()), "real": int((1 - y[sub]).sum())}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--allow-partial", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    m, X = load(a.allow_partial)
    t = table(m, X)
    (REPO / "reports" / "data").mkdir(parents=True, exist_ok=True)
    t.to_csv(REPO / "reports" / "data" / "m12_logo_floor.csv", index=False, float_format="%.4f")
    bc = blank_check(m, X)
    res = {"n_labelled": len(m), "C": C, "seed": SEED, "table": t.to_dict("records"), "blank_frames": bc, "sec": round(time.time() - t0, 1)}
    (ROOT / "manifests" / "m12_logo_floor.json").write_text(json.dumps(res, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(t[["row", "test_reals", "n_test_fake", "n_test_real", "clip_auc", "clip_bal_acc", "metadata_auc", "resolution_auc", "fps_auc", "metadata_degenerate"]].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in bc.items() if k not in ("with", "without")}, indent=1, default=str))
    for k in ("with", "without"):
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in bc[k].items()})


if __name__ == "__main__":
    main()
