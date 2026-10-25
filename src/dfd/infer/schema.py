"""Output contract of `python -m dfd.infer` and its validator (no external schema library).

Top level: {"schema_version": "layer1.infer/2", "provenance": {ffmpeg, libavcodec, libx264, av, torch, open_clip, numpy, python, platform}, "checkpoint": str, "checkpoint_sha256": str, "sidecar_sha256": str | null,
            "calibrated": bool, "device": str, "recipe": "r1" | "r2", "n_videos": int, "n_ok": int, "results": [result, ...]}
result (status "ok"):
  video            str      path as given
  status           "ok"
  embedding        512 floats: mean over the 8 frames of the adapted backbone's frame embedding
  logit            float    video logit (mean of the per-frame head outputs), uncalibrated
  p_fake           float    sigmoid(logit / temperature) with the sidecar temperature (1.0 if uncalibrated)
  decision         "fake" | "real"   fake iff logit > threshold_logit (the sidecar's 95%-real-TPR operating point; 0.0 if uncalibrated)
  confidence       float    probability of the decided class under the calibrated p_fake (null if uncalibrated)
  threshold_logit  float
  temperature      float
  ood_score        float    unseen-content score (higher = further from the validation distribution); null if uncalibrated
  ood_method       str      "mahalanobis" (default) | "energy"
  ood_p95_val      float | null   95th percentile of the score on the pooled validation set (from the sidecar), a reference for "high"
  model_version    str      "<git hash>/<config hash>/<recipe>"
  recipe           "r1" | "r2"
  source           {width, height, fps, duration_s, codec, bitrate_bps, container, file_bytes}   audit only, never a model input
  warnings         [str]
  timing_s         {reencode, sample, model, total}
result (status "error"): {"video": str, "status": "error", "error": str}
"""
from __future__ import annotations

import math

SCHEMA_VERSION = "layer1.infer/2"   # /2: top-level "provenance" (ffmpeg, libx264, av, torch, open_clip, ...)
EMBED_DIM = 512
OK_FIELDS = ("video", "status", "embedding", "logit", "p_fake", "decision", "confidence", "threshold_logit", "temperature", "ood_score",
             "ood_method", "ood_p95_val", "model_version", "recipe", "source", "warnings", "timing_s")
SOURCE_FIELDS = ("width", "height", "fps", "duration_s", "codec", "bitrate_bps", "container", "file_bytes")


class SchemaError(ValueError):
    pass


def _num(x, name, nullable=False):
    if x is None and nullable:
        return
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise SchemaError(f"{name} must be a finite number, got {x!r}")


def validate_result(r: dict) -> None:
    if not isinstance(r, dict) or "video" not in r or "status" not in r:
        raise SchemaError("result needs 'video' and 'status'")
    if r["status"] == "error":
        if not isinstance(r.get("error"), str):
            raise SchemaError("error result needs an 'error' string")
        return
    if r["status"] != "ok":
        raise SchemaError(f"status must be 'ok' or 'error', got {r['status']!r}")
    missing = [k for k in OK_FIELDS if k not in r]
    if missing:
        raise SchemaError(f"missing fields {missing}")
    emb = r["embedding"]
    if not isinstance(emb, list) or len(emb) != EMBED_DIM:
        raise SchemaError(f"embedding must be a list of {EMBED_DIM} floats")
    for v in emb:
        _num(v, "embedding[i]")
    for k in ("logit", "threshold_logit", "temperature"):
        _num(r[k], k)
    if r["temperature"] <= 0:
        raise SchemaError("temperature must be > 0")
    _num(r["p_fake"], "p_fake")
    if not 0.0 <= r["p_fake"] <= 1.0:
        raise SchemaError("p_fake outside [0, 1]")
    if r["decision"] not in ("fake", "real"):
        raise SchemaError("decision must be 'fake' or 'real'")
    if (r["decision"] == "fake") != (r["logit"] > r["threshold_logit"]):
        raise SchemaError("decision inconsistent with logit and threshold_logit")
    _num(r["confidence"], "confidence", nullable=True)
    if r["confidence"] is not None and not 0.5 <= r["confidence"] <= 1.0 + 1e-9 and r["threshold_logit"] == 0.0:
        raise SchemaError("confidence outside [0.5, 1] for a zero threshold")
    _num(r["ood_score"], "ood_score", nullable=True)
    _num(r["ood_p95_val"], "ood_p95_val", nullable=True)
    if r["ood_method"] not in ("mahalanobis", "energy"):
        raise SchemaError("ood_method must be 'mahalanobis' or 'energy'")
    if not isinstance(r["model_version"], str) or r["model_version"].count("/") != 2:
        raise SchemaError("model_version must be '<git>/<config hash>/<recipe>'")
    if r["recipe"] not in ("r1", "r2"):
        raise SchemaError("recipe must be 'r1' or 'r2'")
    if not isinstance(r["source"], dict) or any(k not in r["source"] for k in SOURCE_FIELDS):
        raise SchemaError(f"source needs {SOURCE_FIELDS}")
    if not isinstance(r["warnings"], list) or not isinstance(r["timing_s"], dict):
        raise SchemaError("warnings must be a list and timing_s a dict")


def validate_document(d: dict) -> None:
    if d.get("schema_version") != SCHEMA_VERSION:
        raise SchemaError(f"schema_version must be {SCHEMA_VERSION!r}")
    for k in ("provenance", "checkpoint", "checkpoint_sha256", "calibrated", "device", "recipe", "n_videos", "n_ok", "results"):
        if k not in d:
            raise SchemaError(f"document missing {k!r}")
    from dfd.utils.provenance import check_provenance
    try:
        check_provenance(d["provenance"])
    except ValueError as e:
        raise SchemaError(str(e)) from e
    if d["n_videos"] != len(d["results"]) or d["n_ok"] != sum(r["status"] == "ok" for r in d["results"]):
        raise SchemaError("n_videos / n_ok do not match results")
    for r in d["results"]:
        validate_result(r)
