"""Fit the Layer 1 calibration sidecar from pooled validation embeddings of several datasets (equal weight per dataset).

For a checkpoint and K validation datasets (each: mean-frame embeddings, video logits, labels, sample ids) this fits
  * the temperature T of sigmoid(logit / T) by weighted NLL (each dataset has total weight 1/K, shared equally by its videos);
  * the operating threshold on the logit: the weighted 95% quantile of the REAL videos' logits (95% real TPR on the pooled set;
    a video is called fake iff logit > threshold);
  * the unseen-content statistics: class-conditional (real, fake) weighted means and one shared covariance with Ledoit-Wolf
    shrinkage (weighted generalisation, see `shrunk_covariance`), because the embedding is 512-dimensional and the validation set
    may hold few more videos than that; the score is the squared Mahalanobis distance to the nearest class mean (higher = more
    unseen). Optionally the energy score of the logit instead (`ood_method="energy"`).
and writes `<checkpoint>.layer1.json` (schema layer1.sidecar/1, read by dfd.infer): temperature, threshold_logit, the OOD statistics
and its 95th percentile on the pooled validation set (in-sample, hence optimistic), the datasets (name, sizes, hash of the sorted sample
ids, weight), the checkpoint SHA-256, the model version, and a report with ECE and the false-positive rate on reals per dataset before
(T = 1, threshold 0) and after (fitted T, fitted threshold). ECE: 15 equal-width bins on the predicted-class confidence, with the
decision at p_fake >= 0.5 for the calibration measure.

CLI (datasets are comma-separated key=value; manifest paths are relative to the data root unless absolute):
  python -m dfd.export.fit --checkpoint runs/x/best.pt \
      --dataset "name=celebdf,manifest=manifests/local_v1_slice.parquet,split=val,prefix=localv1:cdf" \
      --dataset "name=ffpp,manifest=manifests/local_v1_slice.parquet,split=val,prefix=localv1:ff" [--recipe r2] [--max 500]
Keys: name, manifest, split (default val; "all" = no split filter), prefix (sample_id prefix filter), split_csv, split_column (default role), max (per dataset, seeded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIDECAR_SCHEMA = "layer1.sidecar/1"


@dataclass
class DatasetEmb:
    name: str
    emb: np.ndarray       # [n, d] mean-over-frames embedding of the adapted backbone
    logit: np.ndarray     # [n] video logit
    label: np.ndarray     # [n] 1 = fake, 0 = real
    ids: list[str]


def dataset_weights(datasets: list[DatasetEmb]) -> list[np.ndarray]:
    """Equal total weight per dataset (1/K), equal per video within a dataset."""
    k = len(datasets)
    return [np.full(len(d.label), 1.0 / (k * len(d.label))) for d in datasets]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def weighted_ece(p_fake, y, w, n_bins: int = 15) -> float:
    p, y, w = (np.asarray(a, dtype=np.float64) for a in (p_fake, y, w))
    w = w / w.sum()
    pred = (p >= 0.5).astype(float)
    conf = np.where(pred == 1, p, 1 - p)
    acc = (pred == y).astype(float)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            wb = w[m].sum()
            ece += wb * abs((w[m] * acc[m]).sum() / wb - (w[m] * conf[m]).sum() / wb)
    return float(ece)


def weighted_nll(logit, y, w, temperature: float = 1.0) -> float:
    z, y, w = np.asarray(logit, dtype=np.float64) / temperature, np.asarray(y, dtype=np.float64), np.asarray(w, dtype=np.float64)
    return float((w * (np.logaddexp(0, z) - y * z)).sum() / w.sum())


def fit_temperature_weighted(logit, y, w) -> float:
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda lt: weighted_nll(logit, y, w, float(np.exp(lt))), bounds=(np.log(0.05), np.log(50.0)), method="bounded")
    return float(np.exp(res.x))


def weighted_quantile(x, w, q: float) -> float:
    """Smallest value v with weighted CDF(v) >= q."""
    o = np.argsort(x)
    x, w = np.asarray(x, dtype=np.float64)[o], np.asarray(w, dtype=np.float64)[o]
    c = np.cumsum(w) / w.sum()
    return float(x[min(int(np.searchsorted(c, q - 1e-12)), len(x) - 1)])


def threshold_at_real_tpr(logit, y, w, tpr: float = 0.95) -> float:
    """Logit threshold such that a weighted `tpr` of the reals are called real (logit <= threshold)."""
    r = np.asarray(y) < 0.5
    return weighted_quantile(np.asarray(logit)[r], np.asarray(w)[r], tpr)


def shrunk_covariance(xc: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    """Weighted Ledoit-Wolf shrinkage toward (tr S / d) I for centred data xc [m, d] with weights w (sum 1).
    S = sum w x x^T; delta^2 = ||S - mu I||_F^2; beta^2 = sum w^2 ||x x^T - S||_F^2 (= (1/n^2) sum for equal weights);
    alpha = min(beta^2, delta^2) / delta^2. Returns ((1 - alpha) S + alpha mu I, alpha)."""
    w = w / w.sum()
    d = xc.shape[1]
    s = (xc * w[:, None]).T @ xc
    mu = np.trace(s) / d
    delta2 = float(((s - mu * np.eye(d)) ** 2).sum())
    n2 = (xc ** 2).sum(1)
    xsx = np.einsum("id,de,ie->i", xc, s, xc)
    beta2 = float((w ** 2 * (n2 ** 2 - 2 * xsx + (s ** 2).sum())).sum())
    alpha = 1.0 if delta2 <= 0 else min(beta2, delta2) / delta2
    return (1 - alpha) * s + alpha * mu * np.eye(d), float(alpha)


class WeightedMahalanobis:
    def __init__(self, means: np.ndarray, precision: np.ndarray, shrinkage: float):
        self.means, self.precision, self.shrinkage = means, precision, shrinkage

    @classmethod
    def fit(cls, emb, y, w) -> "WeightedMahalanobis":
        x, y, w = np.asarray(emb, dtype=np.float64), np.asarray(y) > 0.5, np.asarray(w, dtype=np.float64)
        if y.all() or (~y).all():
            raise ValueError("the validation set needs both classes")
        means = np.stack([(x[~y] * w[~y, None]).sum(0) / w[~y].sum(), (x[y] * w[y, None]).sum(0) / w[y].sum()])
        xc = x - means[y.astype(int)]
        cov, alpha = shrunk_covariance(xc, w)
        return cls(means, np.linalg.inv(cov), alpha)

    def score(self, emb) -> np.ndarray:
        x = np.asarray(emb, dtype=np.float64)
        d = [np.einsum("nd,de,ne->n", x - m, self.precision, x - m) for m in self.means]
        return np.minimum(d[0], d[1])


def _ids_hash(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def report(datasets, ws, temperature: float, threshold: float, ece_bins: int = 15) -> dict:
    """ECE and false-positive rate on reals per dataset, before (T=1, threshold 0) and after (fitted)."""
    out = {}
    for d, w in list(zip(datasets, ws)) + [("pooled", None)]:
        if w is None:
            logit = np.concatenate([x.logit for x in datasets]); y = np.concatenate([x.label for x in datasets]); w = np.concatenate(ws); name = "pooled (equal weight per dataset)"
        else:
            logit, y, name = d.logit, d.label, d.name
        real = y < 0.5
        wr = w[real] / w[real].sum()
        out[name] = {
            "n": int(len(y)), "n_real": int(real.sum()),
            "ece_before": weighted_ece(_sigmoid(logit), y, w, ece_bins), "ece_after": weighted_ece(_sigmoid(logit / temperature), y, w, ece_bins),
            "fpr_real_before": float((wr * (logit[real] > 0.0)).sum()), "fpr_real_after": float((wr * (logit[real] > threshold)).sum()),
            "tpr_fake_before": float(((w[~real] / w[~real].sum()) * (logit[~real] > 0.0)).sum()),
            "tpr_fake_after": float(((w[~real] / w[~real].sum()) * (logit[~real] > threshold)).sum()),
            "nll_before": weighted_nll(logit, y, w), "nll_after": weighted_nll(logit, y, w, temperature)}
    return out


def fit_from_arrays(datasets: list[DatasetEmb], ood_method: str = "mahalanobis", tpr: float = 0.95, ece_bins: int = 15, energy_tau: float = 1.0) -> dict:
    """The fitted quantities and the report, without any checkpoint (used by the tests and by fit_sidecar)."""
    if len(datasets) < 1:
        raise ValueError("need at least one validation dataset")
    for d in datasets:
        if len(np.unique(d.label)) < 2 and len(datasets) == 1:
            raise ValueError("a single dataset must hold both classes")
    ws = dataset_weights(datasets)
    logit, y, emb, w = (np.concatenate(a) for a in ([d.logit for d in datasets], [d.label for d in datasets], [d.emb for d in datasets], ws))
    T = fit_temperature_weighted(logit, y, w)
    thr = threshold_at_real_tpr(logit, y, w, tpr)
    o = {"method": ood_method}
    if ood_method == "mahalanobis":
        m = WeightedMahalanobis.fit(emb, y, w)
        sc = m.score(emb)
        o.update({"means": m.means.tolist(), "precision": m.precision.tolist(), "shrinkage": m.shrinkage, "p95_val": weighted_quantile(sc, w, 0.95),
                  "p95_note": "in-sample on the pooled validation set (optimistic): held-out videos can exceed it more often"})
    elif ood_method == "energy":
        from dfd.export.layer1 import energy_score
        o.update({"energy_tau": energy_tau, "p95_val": weighted_quantile(energy_score(logit, energy_tau), w, 0.95)})
    else:
        raise ValueError("ood_method must be 'mahalanobis' or 'energy'")
    return {"temperature": T, "threshold_logit": thr, "threshold_rule": f"{int(tpr * 100)}% real TPR on the pooled validation set (equal weight per dataset); fake iff logit > threshold",
            "ood": o, "datasets": [{"name": d.name, "n": int(len(d.label)), "n_real": int((d.label < 0.5).sum()), "n_fake": int((d.label > 0.5).sum()),
                                    "weight_total": 1.0 / len(datasets), "ids_sha256": _ids_hash(d.ids)} for d in datasets],
            "report": report(datasets, ws, T, thr, ece_bins)}


def fit_sidecar(checkpoint: str | Path, datasets: list[DatasetEmb], recipe: str | None = None, out: str | Path | None = None, **kw) -> dict:
    from dfd.export.layer1 import model_version
    from dfd.infer.predict import sidecar_path
    from dfd.infer.video import sha256_file
    from dfd.utils.provenance import provenance
    import torch
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    fit = fit_from_arrays(datasets, **kw)
    side = {"schema": SIDECAR_SCHEMA, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
            "model_version": model_version(blob["cfg"], blob.get("git"), recipe), "recipe": recipe or (blob["cfg"].get("data") or {}).get("recipe", "r1"),
            "step": int(blob.get("step", -1)), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "provenance": provenance(), **fit}
    p = Path(out) if out else sidecar_path(checkpoint)
    p.write_text(json.dumps(side))
    return side


def collect_dataset(model, device, df, root, recipe: str, name: str, batch_clips: int = 4, num_workers: int = 0) -> DatasetEmb:
    """Mean-frame embeddings and logits of the manifest rows `df` (clean pixels of `recipe`) with a loaded classifier."""
    from dfd.export.layer1 import embed_and_logit, iter_clip_batches
    embs, logits, labels, ids = [], [], [], []
    for b in iter_clip_batches(df, root, recipe, batch_clips, "clean", num_workers):
        e, l = embed_and_logit(model, b["pixels"], device)
        embs.append(e); logits.append(l); labels.append(b["label"].numpy()); ids += list(b["sample_id"])
    return DatasetEmb(name, np.concatenate(embs), np.concatenate(logits), np.concatenate(labels), ids)


def _parse_dataset(spec: str) -> dict:
    kv = dict(p.split("=", 1) for p in spec.split(","))
    return {"split": "val", "split_column": "role", **kv}


def main(argv=None):
    from dfd.data.clip_dataset import load_manifest
    from dfd.export.layer1 import load_classifier
    from dfd.infer.predict import pick_device
    from dfd.utils.config import data_root
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", action="append", required=True, help="name=..,manifest=..,split=val,prefix=..,split_csv=..,split_column=role,max=N")
    ap.add_argument("--recipe", default=None, help="pixel recipe of the manifests (default: the checkpoint's data.recipe)")
    ap.add_argument("--ood-method", default="mahalanobis", choices=["mahalanobis", "energy"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=None, help="sidecar path (default <checkpoint>.layer1.json)")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args(argv)
    root, device = data_root(), pick_device(a.device)
    model, blob = load_classifier(a.checkpoint, device)
    recipe = a.recipe or (blob["cfg"].get("data") or {}).get("recipe", "r1")
    sets = []
    for spec in a.dataset:
        s = _parse_dataset(spec)
        df = load_manifest(s["manifest"], None if s["split"] in ("", "all") else [s["split"]], s.get("split_csv"), s["split_column"], root)
        if s.get("prefix"):
            df = df[df.sample_id.str.startswith(s["prefix"])]
        if s.get("max") and len(df) > int(s["max"]):
            df = df.sample(n=int(s["max"]), random_state=0)
        df = df.reset_index(drop=True)
        print(f"dataset {s['name']}: {len(df)} videos", flush=True)
        sets.append(collect_dataset(model, device, df, root, recipe, s["name"], num_workers=a.workers))
    side = fit_sidecar(a.checkpoint, sets, recipe, a.out, ood_method=a.ood_method)
    print(json.dumps({k: side[k] for k in ("temperature", "threshold_logit", "datasets", "report")}, indent=1))


if __name__ == "__main__":
    main()
