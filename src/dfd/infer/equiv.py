"""Equivalence of Layer 1 pixels and scores between two sources of the same video (m37 criteria, replacing the m34 40 dB PSNR gate).

* Same machine / same encoder build (the pixel master was built here with this ffmpeg+libx264): the pixels must be BITWISE equal.
* Different encoder builds: the pixels differ at the quantisation level, so the gate is on what the model sees:
    embedding cosine >= COS_MIN (0.995) and |logit shift| <= LOGIT_MAX (0.05). PSNR is reported, never a gate.
Measured in m34 between this machine and the Mac's masters (5 FF++ originals): PSNR 38.1-42.1 dB, cosine >= 0.998, logit shift <= 0.027.
"""
from __future__ import annotations

import numpy as np

from dfd.infer.video import psnr

COS_MIN = 0.995
LOGIT_MAX = 0.05


def compare(px_a: np.ndarray, px_b: np.ndarray, predictor=None) -> dict:
    """Pixel and (if a Predictor is given) score comparison of two [8,224,224,3] uint8 arrays."""
    r = {"bitwise_equal": bool(np.array_equal(px_a, px_b)), "psnr_db": psnr(px_a, px_b)}
    if predictor is not None:
        a, b = predictor.predict_pixels(px_a), predictor.predict_pixels(px_b)
        ea, eb = np.array(a["embedding"]), np.array(b["embedding"])
        r.update({"embedding_cosine": float(ea @ eb / (np.linalg.norm(ea) * np.linalg.norm(eb))), "logit_shift": abs(a["logit"] - b["logit"]),
                  "same_decision": a["decision"] == b["decision"]})
    return r


def passes(report: dict, same_build: bool) -> bool:
    """same_build=True: bitwise; False: cosine and logit-shift gates (needs the score fields). PSNR is never a gate."""
    if same_build:
        return report["bitwise_equal"]
    if "embedding_cosine" not in report:
        raise ValueError("the cross-build gate needs a predictor (embedding_cosine, logit_shift)")
    return report["embedding_cosine"] >= COS_MIN and report["logit_shift"] <= LOGIT_MAX
