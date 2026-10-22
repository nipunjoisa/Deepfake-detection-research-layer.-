"""Layer 1 export contract: what the detector hands to Layer 2, per video.

For every video the export returns
  (a) embedding       mean over the clip's 8 frames of the adapted backbone's 512-d frame embedding (the vector the head reads);
  (b) decision        'fake' / 'real' at p_fake >= 0.5 and calibrated confidence = probability of the decided class, after
                      temperature scaling (p_fake = sigmoid(logit / T), T fitted on a held-out calibration set; the
                      temperature, ECE and NLL before / after are stored in the export);
  (c) ood_score       higher = further from the seen distribution; `ood_method` is a config flag:
                        'mahalanobis' (DEFAULT): min over the two classes of the squared Mahalanobis distance of the mean frame
                          embedding to the class mean, with one shared covariance (Ledoit-Wolf shrinkage), all fitted on the
                          seen-distribution validation set's embeddings;
                        'energy': -tau * log(1 + exp(logit / tau)), the energy score of the logits [0, logit] (the logits of a
                          one-logit sigmoid head as a 2-class softmax), tau = `energy_tau` (default 1);
  (d) model_version   '<git hash of the training commit>/<config hash>/<recipe>', e.g. 'a1f8e07/3c9d41b2/r1' (a '+dirty' suffix
                      on the hash means the training tree had uncommitted changes).
Why Mahalanobis is the default: a one-logit sigmoid head makes the energy score a monotone function of the logit, i.e. it only
measures how close a video is to the decision boundary, so a confidently classified out-of-distribution video looks "in
distribution"; the class-conditional Mahalanobis distance looks at the embedding itself and does not depend on the head
(Lee et al., NeurIPS 2018). This is a design argument, not a measured result: both scores are implemented so the choice can be
checked on the full data, and `tests/test_export_layer1.py` / `reports/m20-peft-and-export.md` show only a small-data check.

Typical use (Mac, full data):
    ex = fit_layer1_export(ckpt, calib=(calib_batches), ood_fit=(val_batches), config=Layer1Config())
    ex.save("export/layer1_state.json")
    rows = ex.export(iter_clip_batches(df, root, recipe))
`calib` and `ood_fit` are iterables of batches {pixels [B,8,3,224,224], label [B], sample_id, video_id} (see `iter_clip_batches`).
The calibration set must be disjoint from the training data and from the OOD-fit set when possible; it is the caller's job.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

OOD_METHODS = ("mahalanobis", "energy")


@dataclass
class Layer1Config:
    ood_method: str = "mahalanobis"        # or "energy"
    energy_tau: float = 1.0
    ece_bins: int = 15
    threshold: float = 0.5                 # decision threshold on the calibrated p_fake
    min_calibration_videos: int = 20       # refuse to fit a temperature on fewer videos
    device: str = "auto"


# ----------------------------------------------------------------------------- pure numpy pieces
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def expected_calibration_error(p_fake, labels, n_bins: int = 15) -> float:
    """ECE of the predicted-class confidence: equal-width bins over [0.5, 1], sum_b (n_b / N) |acc_b - conf_b|."""
    p, y = np.asarray(p_fake, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    pred = (p >= 0.5).astype(np.float64)
    conf = np.where(pred == 1, p, 1 - p)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def binary_nll(logits, labels, temperature: float = 1.0) -> float:
    z = np.asarray(logits, dtype=np.float64) / temperature
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_temperature(logits, labels, n_bins: int = 15, min_videos: int = 20) -> dict:
    """Temperature scaling (Guo et al. 2017): T > 0 minimising the NLL of sigmoid(logit / T) on the calibration set."""
    from scipy.optimize import minimize_scalar

    z, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if len(z) < min_videos or len(np.unique(y)) < 2:
        raise ValueError(f"need >= {min_videos} calibration videos with both classes (got {len(z)}, classes {np.unique(y).tolist()})")
    res = minimize_scalar(lambda lt: binary_nll(z, y, float(np.exp(lt))), bounds=(np.log(0.05), np.log(50.0)), method="bounded")
    t = float(np.exp(res.x))
    return {"temperature": t, "n": int(len(z)),
            "ece_before": expected_calibration_error(sigmoid(z), y, n_bins), "ece_after": expected_calibration_error(sigmoid(z / t), y, n_bins),
            "nll_before": binary_nll(z, y), "nll_after": binary_nll(z, y, t),
            "acc": float(np.mean((z >= 0) == (y > 0.5)))}


def energy_score(logits, tau: float = 1.0):
    """E(x) = -tau * logsumexp([0, logit] / tau); higher = more out-of-distribution."""
    z = np.asarray(logits, dtype=np.float64) / tau
    return -tau * np.logaddexp(0.0, z)


@dataclass
class MahalanobisOOD:
    means: np.ndarray          # [2, d] class means (real, fake)
    precision: np.ndarray      # [d, d] shared precision matrix
    shrinkage: float

    @classmethod
    def fit(cls, emb, labels) -> "MahalanobisOOD":
        from sklearn.covariance import LedoitWolf

        x, y = np.asarray(emb, dtype=np.float64), np.asarray(labels) > 0.5
        if y.all() or (~y).all():
            raise ValueError("OOD fit set needs both classes")
        means = np.stack([x[~y].mean(0), x[y].mean(0)])
        centred = np.concatenate([x[~y] - means[0], x[y] - means[1]])
        lw = LedoitWolf().fit(centred)
        return cls(means=means, precision=lw.precision_, shrinkage=float(lw.shrinkage_))

    def score(self, emb) -> np.ndarray:
        x = np.asarray(emb, dtype=np.float64)
        d = [np.einsum("nd,de,ne->n", x - m, self.precision, x - m) for m in self.means]
        return np.minimum(d[0], d[1])


# ----------------------------------------------------------------------------- model side
def config_hash(cfg: dict) -> str:
    """8 hex chars of sha256 over the parts of the training config that define the model and its inputs (not run bookkeeping)."""
    keep = {k: cfg.get(k) for k in ("model", "data", "degrade", "optim", "seed")}
    keep["train"] = {k: v for k, v in (cfg.get("train") or {}).items() if k in ("batch_clips",)}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:8]


def model_version(cfg: dict, git: str | None, recipe: str | None = None) -> str:
    """'<git hash of the training commit, +dirty if the tree was modified>/<config hash>/<recipe>'."""
    g = git if isinstance(git, str) and git else "unknown"
    return f"{g}/{config_hash(cfg)}/{recipe or (cfg.get('data') or {}).get('recipe', 'r1')}"


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


def load_classifier(checkpoint: str | Path, device: torch.device | None = None):
    """Rebuild the classifier from the checkpoint's own config and load its trainable tensors. -> (model, blob)."""
    from dfd.models.classifier import build_classifier

    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(blob["cfg"]["model"])
    cfg["pretrained"] = cfg.get("pretrained")        # as trained (None in unit tests)
    model, _ = build_classifier(cfg)
    params = dict(model.named_parameters())
    missing = set(blob["trainable"]) - set(params)
    if missing:
        raise ValueError(f"checkpoint tensors not in the rebuilt model: {sorted(missing)[:5]}")
    with torch.no_grad():
        for n, t in blob["trainable"].items():
            params[n].copy_(t)
    model.eval()
    return (model.to(device) if device is not None else model), blob


@torch.no_grad()
def embed_and_logit(model, pixels: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """pixels [B, T, 3, 224, 224] -> (mean frame embedding [B, 512], video logit [B]); same arithmetic as model.forward."""
    b, t = pixels.shape[:2]
    emb = model.backbone(pixels.to(device).flatten(0, 1)).float()                # [B*T, 512]
    logit = model.head(emb).view(b, t).mean(1)
    return emb.view(b, t, -1).mean(1).cpu().numpy(), logit.cpu().numpy()


def iter_clip_batches(df, root, recipe: str = "r1", batch_clips: int = 4, variant: str = "clean", num_workers: int = 0) -> Iterator[dict]:
    """Batches of clean (or fixed-degraded) clips from manifest rows, for export / fitting."""
    from torch.utils.data import DataLoader

    from dfd.data.clip_dataset import ClipDataset

    ds = ClipDataset(df, Path(root), variant=variant, recipe=recipe)
    yield from DataLoader(ds, batch_size=batch_clips, shuffle=False, num_workers=num_workers)


class Layer1Exporter:
    def __init__(self, model, device: torch.device, config: Layer1Config, version: str, temperature: float,
                 calibration: dict, ood: MahalanobisOOD | None):
        self.model, self.device, self.config, self.version = model, device, config, version
        self.temperature, self.calibration, self.ood = temperature, calibration, ood

    # -- scoring a batch of arrays (used by export() and by the tests on precomputed embeddings)
    def score_arrays(self, emb: np.ndarray, logit: np.ndarray) -> dict:
        p = sigmoid(logit / self.temperature)
        fake = p >= self.config.threshold
        conf = np.where(fake, p, 1 - p)
        if self.config.ood_method == "mahalanobis":
            ood = self.ood.score(emb)
        else:
            ood = energy_score(logit, self.config.energy_tau)
        return {"p_fake": p, "decision": np.where(fake, "fake", "real"), "confidence": conf, "ood_score": ood}

    def export(self, batches: Iterable[dict]) -> list[dict]:
        rows = []
        for b in batches:
            emb, logit = embed_and_logit(self.model, b["pixels"], self.device)
            s = self.score_arrays(emb, logit)
            for i, sid in enumerate(b["sample_id"]):
                rows.append({"sample_id": sid, "video_id": b["video_id"][i], "embedding": emb[i].astype(np.float32),
                             "logit": float(logit[i]), "p_fake": float(s["p_fake"][i]), "decision": str(s["decision"][i]),
                             "confidence": float(s["confidence"][i]), "ood_score": float(s["ood_score"][i]),
                             "ood_method": self.config.ood_method, "temperature": self.temperature, "model_version": self.version})
        return rows

    def state(self) -> dict:
        return {"model_version": self.version, "temperature": self.temperature, "calibration": self.calibration, "config": asdict(self.config),
                "ood": None if self.ood is None else {"means": self.ood.means.tolist(), "precision": self.ood.precision.tolist(),
                                                      "shrinkage": self.ood.shrinkage}}

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.state()))


def fit_layer1_export(checkpoint: str | Path, calib: Iterable[dict], ood_fit: Iterable[dict] | None = None,
                      config: Layer1Config | None = None) -> Layer1Exporter:
    """Load the checkpoint, fit the temperature on `calib` and (for Mahalanobis) the OOD statistics on `ood_fit`."""
    config = config or Layer1Config()
    if config.ood_method not in OOD_METHODS:
        raise ValueError(f"ood_method must be one of {OOD_METHODS}")
    device = _device(config.device)
    model, blob = load_classifier(checkpoint, device)
    ce, cl, cy = [], [], []
    for b in calib:
        e, l = embed_and_logit(model, b["pixels"], device)
        ce.append(e); cl.append(l); cy.append(b["label"].numpy())
    cal = fit_temperature(np.concatenate(cl), np.concatenate(cy), config.ece_bins, config.min_calibration_videos)
    ood = None
    if config.ood_method == "mahalanobis":
        if ood_fit is None:
            raise ValueError("ood_method='mahalanobis' needs the seen-distribution validation set (ood_fit)")
        oe, oy = [], []
        for b in ood_fit:
            e, _ = embed_and_logit(model, b["pixels"], device)
            oe.append(e); oy.append(b["label"].numpy())
        ood = MahalanobisOOD.fit(np.concatenate(oe), np.concatenate(oy))
    version = model_version(blob["cfg"], blob.get("git"))
    return Layer1Exporter(model, device, config, version, cal["temperature"], cal, ood)
