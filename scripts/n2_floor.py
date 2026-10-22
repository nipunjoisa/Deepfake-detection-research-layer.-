"""m18: frozen-CLIP floor table on S-N2 under recipe r2 (PRELIMINARY; frozen backbone + linear probe).

python scripts/n2_floor.py
Inputs: $DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_n2 (shards), manifests/n2.parquet (metadata of the RE-ENCODED files),
splits/s_n2.csv.gz (roles), reports/data/m12_logo_floor.csv (r1 values). Output: reports/data/m18_n2_floor.csv.
Same probe as m12: mean of the 8 frame embeddings, StandardScaler + LogisticRegression(C=0.01, class_weight=balanced,
max_iter=3000, random_state=0). Train rows = role train (excluded_blank never trains), test rows = role test.
Metadata-only reference: HistGradientBoosting(max_iter=200, random_state=0) on the N2 files' [width, height, duration, bitrate]
(fps is constant at 24 and codec is h264 for every r2 file, so they carry no information).
Rows: (a) random split; (b) leave one generator out, test fakes of that generator vs test reals of the SAME pair and,
separately, of the OTHER pair; (c) train Pair1 -> test Pair2 and the reverse.
"""
from __future__ import annotations

import json
import os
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
CACHE = ROOT / "embeddings" / "clip_vitb16_frozen_n2"
GENS = {"Pair1": ["ModelScope", "Pika", "Text2Video-Zero", "VideoCrafter2"], "Pair2": ["CogVideo", "Mora", "MuseV", "SVD"]}


def load():
    s = pd.read_csv(REPO / "splits" / "s_n2.csv.gz").rename(columns={"video_id": "sample_id"})
    m = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "width", "height", "duration_sec", "video_bitrate_bps", "frame_rate", "codec"])
    m = s.merge(m, on="sample_id", how="inner")
    pos = {sid: i for i, sid in enumerate(m.sample_id)}
    X = np.full((len(m), 512), np.nan, np.float32)
    for js in sorted(CACHE.glob("shard_*.json")):
        meta = json.loads(js.read_text()); E = np.load(CACHE / (js.stem + ".npy"))
        for j, sid in enumerate(meta["sample_ids"]):
            if sid in pos:
                X[pos[sid]] = E[j].astype(np.float32).mean(0)
    have = ~np.isnan(X).any(1)
    return m[have].reset_index(drop=True), X[have], {"s_n2": len(s), "with_r2_and_embedding": int(have.sum())}


def score(Xtr, ytr, Xte, yte, model):
    model.fit(Xtr, ytr); p = model.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(yte, p)), float(balanced_accuracy_score(yte, (p >= 0.5).astype(int)))


def evaluate(m, X, tr, te, extra):
    y = (m.label == "fake").astype(int).values
    row = {**extra, "n_train": int(tr.sum()), "n_test_fake": int(y[te].sum()), "n_test_real": int((1 - y[te]).sum())}
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=3000, random_state=0))
    row["clip_auc"], row["clip_bal_acc"] = score(X[tr], y[tr], X[te], y[te], probe)
    M = m[["width", "height", "duration_sec", "video_bitrate_bps"]].values.astype(float)
    row["meta_auc_n2"], row["meta_bal_acc_n2"] = score(M[tr], y[tr], M[te], y[te], HistGradientBoostingClassifier(max_iter=200, random_state=0))
    for name, cols in (("duration", ["duration_sec"]), ("bitrate", ["video_bitrate_bps"]), ("resolution", ["width", "height"])):
        Mi = m[cols].values.astype(float)
        row[f"{name}_auc_n2"], _ = score(Mi[tr], y[tr], Mi[te], y[te], HistGradientBoostingClassifier(max_iter=200, random_state=0))
    return row


def main():
    m, X, cnt = load()
    print("rows", cnt, "fps values", sorted(m.frame_rate.round(3).unique().tolist())[:5], "codecs", m.codec.unique().tolist())
    tr_all, te_all = (m.role == "train").values, (m.role == "test").values
    rows = [evaluate(m, X, tr_all, te_all, {"row": "(a) random split", "held_out": "-", "test_reals": "both pairs"})]
    for pair, gens in GENS.items():
        other = "Pair2" if pair == "Pair1" else "Pair1"
        for g in gens:
            tr = tr_all & (m.generator_or_method != g).values
            fake = te_all & (m.generator_or_method == g).values
            for which, rp in (("same pair", pair), ("other pair", other)):
                te = fake | (te_all & (m.label == "real").values & (m.pair == rp).values)
                rows.append(evaluate(m, X, tr, te, {"row": f"(b) LOGO {g}", "held_out": g, "pair": pair, "test_reals": f"{which} ({rp})"}))
    for a, b in (("Pair1", "Pair2"), ("Pair2", "Pair1")):
        rows.append(evaluate(m, X, tr_all & (m.pair == a).values, te_all & (m.pair == b).values, {"row": f"(c) train {a} -> test {b}", "held_out": b, "test_reals": b}))
    t = pd.DataFrame(rows)
    r1 = pd.read_csv(REPO / "reports" / "data" / "m12_logo_floor.csv")
    r1 = r1.rename(columns={"clip_auc": "r1_clip_auc", "metadata_auc": "r1_metadata_auc"})[["row", "test_reals", "r1_clip_auc", "r1_metadata_auc"]]
    t = t.merge(r1, on=["row", "test_reals"], how="left")
    t.to_csv(REPO / "reports" / "data" / "m18_n2_floor.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print(t[["row", "test_reals", "n_test_fake", "n_test_real", "clip_auc", "clip_bal_acc", "meta_auc_n2", "duration_auc_n2", "bitrate_auc_n2",
             "resolution_auc_n2", "r1_clip_auc", "r1_metadata_auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
