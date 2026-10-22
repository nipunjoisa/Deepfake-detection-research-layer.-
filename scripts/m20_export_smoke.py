"""m20 step 5 data check of the Layer 1 calibration and OOD pieces on the stand-in slice (a harness check, not a result).

python scripts/m20_export_smoke.py
 1. frozen-CLIP (build_backbone, fp32) mean-over-frames embeddings for all 2,079 LocalV1 videos (cached under <data_root>/scratch/m20);
 2. consistency: the slice's FF++ originals vs data/ff_originals_r1_embeddings.npz (same videos, same pipeline);
 3. 'seen' distribution = Celeb-DF rows of the slice. A logistic-regression head (stand-in for a trained head) is fitted on the
    Celeb-DF train split. The Celeb-DF val split is cut in two stratified halves: calibration set (temperature) and OOD-fit
    set (Mahalanobis statistics). ECE before / after temperature scaling is measured on the Celeb-DF test split.
 4. OOD: scores of Celeb-DF test (seen), the OOD-fit half (fitting set), the FF++ videos of the slice (unseen domain) and the 124
    FF++ originals from the committed npz, for both Mahalanobis and energy; AUROC of 'unseen vs seen'.
Writes reports/data/m20_export_smoke.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.clip_dataset import ClipDataset  # noqa: E402
from dfd.export.layer1 import MahalanobisOOD, energy_score, expected_calibration_error, fit_temperature, sigmoid  # noqa: E402
from dfd.models import build_backbone  # noqa: E402
from dfd.utils.config import data_root  # noqa: E402


def embed_slice(root: Path, df: pd.DataFrame, cache: Path) -> np.ndarray:
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["sample_id"]) == df.sample_id.tolist():
            return z["emb"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_backbone().to(dev).eval()
    ds = ClipDataset(df, root, recipe="r1")
    dl = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False, num_workers=2)
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, b in enumerate(dl):
            x = b["pixels"].to(dev)
            e = model(x.flatten(0, 1)).float().view(x.shape[0], x.shape[1], -1).mean(1)
            out.append(e.cpu().numpy())
            if i % 100 == 0:
                print(f"  {i * 4}/{len(df)} videos, {time.time() - t0:.0f}s", flush=True)
    emb = np.concatenate(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, emb=emb, sample_id=np.array(df.sample_id.tolist(), dtype=object))
    return emb


def auroc(pos, neg) -> float:
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


def main():
    root = data_root()
    df = pd.read_parquet(root / "manifests" / "local_v1_slice.parquet")
    df = df[df.pixel_path.notna()].reset_index(drop=True)
    grp = df.sample_id.str.split("/").str[0].str.replace("localv1:", "", regex=False)
    df["grp"] = grp
    emb = embed_slice(root, df, root / "scratch" / "m20" / "slice_frozen_embeddings.npz")
    y = (df.label == "fake").to_numpy().astype(float)
    res = {"n_videos": int(len(df)), "groups": df.groupby("grp").size().to_dict()}

    # 2. consistency with the committed FF++ originals file
    z = np.load(REPO / "data" / "ff_originals_r1_embeddings.npz")
    orig = {k: z[k].astype(np.float32).mean(0) for k in z.files if k != "__meta__"}
    rows = df[df.grp == "ff_orig"]
    pairs = [(emb[i], orig[Path(sid).stem]) for i, sid in zip(rows.index, rows.sample_id) if Path(sid).stem in orig]
    cos = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in pairs]
    res["ffpp_originals_consistency"] = {"n_matched": len(pairs), "min_cosine": min(cos), "median_cosine": float(np.median(cos)),
                                         "max_abs_diff": float(max(np.abs(a - b).max() for a, b in pairs)),
                                         "note": "npz is fp16 per-frame; the slice embeddings here are fp32 mean-pooled"}

    # 3. seen distribution = Celeb-DF
    cdf = df.grp.str.startswith("cdf").to_numpy()
    tr, va, te = (cdf & (df.split == s).to_numpy() for s in ("train", "val", "test"))
    head = LogisticRegression(C=100.0, max_iter=5000).fit(emb[tr], y[tr])
    logit = emb @ head.coef_[0] + head.intercept_[0]
    rng = np.random.default_rng(0)
    vi = np.flatnonzero(va)
    cal_idx, fit_idx = [], []
    for c in (0.0, 1.0):                                              # stratified halves of the Celeb-DF val split
        ii = rng.permutation(vi[y[vi] == c])
        cal_idx += ii[: len(ii) // 2].tolist(); fit_idx += ii[len(ii) // 2:].tolist()
    cal_idx, fit_idx = np.array(cal_idx), np.array(fit_idx)
    cal = fit_temperature(logit[cal_idx], y[cal_idx], min_videos=20)
    t = cal["temperature"]
    ti = np.flatnonzero(te)
    res["calibration"] = {
        "head": "sklearn LogisticRegression C=100 on frozen mean embeddings (stand-in for a trained head), Celeb-DF train",
        "n_train": int(tr.sum()), "n_calibration": int(len(cal_idx)), "n_ood_fit": int(len(fit_idx)), "n_test": int(len(ti)),
        "temperature": t, "fit_on_calibration_set": {k: cal[k] for k in ("ece_before", "ece_after", "nll_before", "nll_after", "acc")},
        "test": {"acc": float(((logit[ti] >= 0) == (y[ti] > 0.5)).mean()),
                 "ece_before": expected_calibration_error(sigmoid(logit[ti]), y[ti]), "ece_after": expected_calibration_error(sigmoid(logit[ti] / t), y[ti]),
                 "ece_before_ci_note": "single split, 15 equal-width bins; with ~200 test videos ECE has a sampling error of a few points"},
    }

    # 4. OOD
    mah = MahalanobisOOD.fit(emb[fit_idx], y[fit_idx])
    ff_slice = np.flatnonzero(df.grp.str.startswith("ff_").to_numpy())
    orig_arr = np.stack(list(orig.values()))
    sets = {"fit_set (Celeb-DF val half)": emb[fit_idx], "seen_test (Celeb-DF test)": emb[ti],
            "unseen FF++ videos of the slice (all splits)": emb[ff_slice], "unseen FF++ originals npz (124)": orig_arr}
    logits_of = {"fit_set (Celeb-DF val half)": logit[fit_idx], "seen_test (Celeb-DF test)": logit[ti],
                 "unseen FF++ videos of the slice (all splits)": logit[ff_slice], "unseen FF++ originals npz (124)": orig_arr @ head.coef_[0] + head.intercept_[0]}
    ood = {"mahalanobis_shrinkage": mah.shrinkage, "sets": {}}
    for k, e in sets.items():
        m, en = mah.score(e), energy_score(logits_of[k])
        ood["sets"][k] = {"n": int(len(e)), "mahalanobis_median": float(np.median(m)), "mahalanobis_mean": float(m.mean()),
                          "energy_median": float(np.median(en)), "energy_mean": float(en.mean())}
    for name, key in (("unseen_slice_vs_seen_test", "unseen FF++ videos of the slice (all splits)"), ("unseen_npz_vs_seen_test", "unseen FF++ originals npz (124)"),
                      ("unseen_slice_vs_fit_set", "unseen FF++ videos of the slice (all splits)")):
        ref = "seen_test (Celeb-DF test)" if name.endswith("seen_test") else "fit_set (Celeb-DF val half)"
        ood[f"auroc_{name}"] = {"mahalanobis": auroc(mah.score(sets[key]), mah.score(sets[ref])),
                                "energy": auroc(energy_score(logits_of[key]), energy_score(logits_of[ref]))}
    ood["unseen_exceeds_fit_set_median"] = {"mahalanobis": bool(ood["sets"]["unseen FF++ videos of the slice (all splits)"]["mahalanobis_median"] > ood["sets"]["fit_set (Celeb-DF val half)"]["mahalanobis_median"]),
                                            "energy": bool(ood["sets"]["unseen FF++ videos of the slice (all splits)"]["energy_median"] > ood["sets"]["fit_set (Celeb-DF val half)"]["energy_median"])}
    # same check with statistics fitted on the large Celeb-DF TRAIN split (n >> d): the 93-video val half above is smaller than the
    # 512-d embedding, so its in-sample scores are tiny and its held-out scores inflated (see the fit_set vs seen_test medians)
    mah_tr = MahalanobisOOD.fit(emb[tr], y[tr])
    ood["fit_on_train_split"] = {
        "n_fit": int(tr.sum()), "shrinkage": mah_tr.shrinkage,
        "mahalanobis_median": {"fit_set (train, in-sample)": float(np.median(mah_tr.score(emb[tr]))),
                               "seen val+test (held out)": float(np.median(mah_tr.score(emb[va | te]))),
                               "unseen FF++ slice videos": float(np.median(mah_tr.score(emb[ff_slice]))),
                               "unseen FF++ originals npz": float(np.median(mah_tr.score(orig_arr)))},
        "auroc_unseen_slice_vs_seen_val_test": auroc(mah_tr.score(emb[ff_slice]), mah_tr.score(emb[va | te])),
        "auroc_unseen_npz_vs_seen_val_test": auroc(mah_tr.score(orig_arr), mah_tr.score(emb[va | te])),
        "auroc_unseen_slice_vs_fit_set": auroc(mah_tr.score(emb[ff_slice]), mah_tr.score(emb[tr])),
        "energy_auroc_unseen_slice_vs_seen_val_test": auroc(energy_score(logit[ff_slice]), energy_score(logit[va | te])),
    }
    res["ood"] = ood
    (REPO / "reports" / "data").mkdir(parents=True, exist_ok=True)
    (REPO / "reports" / "data" / "m20_export_smoke.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
