"""Layer 1 predictor: checkpoint (+ sidecar from dfd.export.fit) -> the per-video contract of dfd.infer.schema.

Sidecar: `<checkpoint>.layer1.json` next to the checkpoint (schema "layer1.sidecar/1", written by dfd.export.fit): temperature,
threshold_logit, the unseen-content statistics, the validation sets used, and the SHA-256 of the checkpoint it belongs to. Without a
sidecar the predictor refuses to run unless `allow_uncalibrated=True`, in which case temperature = 1, threshold = 0, and confidence and
ood_score are null (and the result says so).

Videos are processed one at a time (batch of 1 clip = 8 frames) so that a video's output does not depend on what else is in the folder.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from dfd.data.clip_dataset import CLIP_MEAN, CLIP_STD
from dfd.export.layer1 import MahalanobisOOD, embed_and_logit, energy_score, load_classifier, model_version, sigmoid
from dfd.infer.schema import SCHEMA_VERSION
from dfd.infer.video import VideoError, load_pixels, sha256_file
from dfd.utils.provenance import provenance

SIDECAR_SCHEMA = "layer1.sidecar/1"


def sidecar_path(checkpoint: str | Path) -> Path:
    c = Path(checkpoint)
    return c.with_name(c.name + ".layer1.json")


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pixels_to_tensor(px: np.ndarray) -> torch.Tensor:
    """uint8 [8,224,224,3] -> float32 [1,8,3,224,224], CLIP mean/std (same arithmetic as ClipDataset)."""
    x = torch.from_numpy(np.ascontiguousarray(px)).permute(0, 3, 1, 2).float().div_(255.0)
    return ((x - CLIP_MEAN) / CLIP_STD).unsqueeze(0)


class Predictor:
    def __init__(self, checkpoint: str | Path, device: str = "auto", recipe: str = "r2", sidecar: str | Path | None = None,
                 allow_uncalibrated: bool = False):
        self.checkpoint = Path(checkpoint)
        self.device = pick_device(device)
        self.recipe = recipe
        self.model, self.blob = load_classifier(self.checkpoint, self.device)
        self.checkpoint_sha256 = sha256_file(self.checkpoint)
        train_recipe = (self.blob["cfg"].get("data") or {}).get("recipe", "r1")
        self.model_version = model_version(self.blob["cfg"], self.blob.get("git"), recipe)
        self.warnings = []
        if train_recipe != recipe:
            self.warnings.append(f"checkpoint was trained on recipe {train_recipe} but inference uses {recipe}")
        sp = Path(sidecar) if sidecar else sidecar_path(self.checkpoint)
        self.sidecar, self.sidecar_sha256 = None, None
        if sp.exists():
            self.sidecar = json.loads(sp.read_text())
            self.sidecar_sha256 = sha256_file(sp)
            if self.sidecar.get("schema") != SIDECAR_SCHEMA:
                raise ValueError(f"unknown sidecar schema {self.sidecar.get('schema')!r}")
            if self.sidecar["checkpoint_sha256"] != self.checkpoint_sha256:
                raise ValueError("sidecar belongs to a different checkpoint (SHA-256 mismatch)")
            self.temperature = float(self.sidecar["temperature"])
            self.threshold = float(self.sidecar["threshold_logit"])
            o = self.sidecar["ood"]
            self.ood_method = o["method"]
            self.ood = MahalanobisOOD(np.array(o["means"]), np.array(o["precision"]), float(o.get("shrinkage", 0.0))) if o["method"] == "mahalanobis" else None
            self.energy_tau = float(o.get("energy_tau", 1.0))
            self.ood_p95 = o.get("p95_val")
        elif allow_uncalibrated:
            self.temperature, self.threshold, self.ood_method, self.ood, self.ood_p95, self.energy_tau = 1.0, 0.0, "mahalanobis", None, None, 1.0
            self.warnings.append("no sidecar: uncalibrated (temperature 1, threshold 0, no confidence, no ood_score)")
        else:
            raise FileNotFoundError(f"no sidecar {sp}; fit one with `python -m dfd.export.fit` or pass allow_uncalibrated=True")

    @property
    def calibrated(self) -> bool:
        return self.sidecar is not None

    def predict_pixels(self, px: np.ndarray) -> dict:
        t0 = time.perf_counter()
        emb, logit = embed_and_logit(self.model, pixels_to_tensor(px), self.device)
        emb, logit = emb[0].astype(np.float64), float(logit[0])
        p = float(sigmoid(logit / self.temperature))
        fake = logit > self.threshold
        conf = None
        ood = None
        if self.calibrated:
            conf = p if fake else 1.0 - p
            ood = float(self.ood.score(emb[None])[0]) if self.ood_method == "mahalanobis" else float(energy_score(np.array([logit]), self.energy_tau)[0])
        return {"embedding": [float(x) for x in emb], "logit": logit, "p_fake": p, "decision": "fake" if fake else "real", "confidence": conf,
                "threshold_logit": self.threshold, "temperature": self.temperature, "ood_score": ood, "ood_method": self.ood_method,
                "ood_p95_val": self.ood_p95, "model_time_s": time.perf_counter() - t0}

    def predict_video(self, path: str | Path, tmpdir: str | Path | None = None) -> dict:
        t0 = time.perf_counter()
        try:
            v = load_pixels(path, self.recipe, tmpdir)
            out = self.predict_pixels(v["pixels"])
        except (VideoError, ValueError) as e:
            return {"video": str(path), "status": "error", "error": str(e)}
        mt = out.pop("model_time_s")
        res = {"video": str(path), "status": "ok", **out, "model_version": self.model_version, "recipe": self.recipe, "source": v["source"],
               "warnings": list(self.warnings) + v["warnings"],
               "timing_s": {**{k: round(x, 4) for k, x in v["timing_s"].items()}, "model": round(mt, 4), "total": round(time.perf_counter() - t0, 4)}}
        return res

    def document(self, results: list[dict]) -> dict:
        return {"schema_version": SCHEMA_VERSION, "provenance": provenance(), "checkpoint": str(self.checkpoint), "checkpoint_sha256": self.checkpoint_sha256,
                "sidecar_sha256": self.sidecar_sha256, "calibrated": self.calibrated, "device": str(self.device), "recipe": self.recipe,
                "n_videos": len(results), "n_ok": sum(r["status"] == "ok" for r in results), "results": results}
