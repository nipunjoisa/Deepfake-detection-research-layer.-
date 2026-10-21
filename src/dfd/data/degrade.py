"""Live degradations for cached clean frames (JPEG, blur, noise, resize down-up).

Every clip gets one integer seed. All random choices (which ops, their strengths,
the noise draws) come from a generator built from that seed, so the same seed on the
same input always gives the same output and the seed is all that needs logging.
Strengths are drawn once per clip and shared by its frames; noise differs per frame.
Parameter ranges are first-pass defaults for the throughput benchmark, not a ruling.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)  # DataLoader workers supply the parallelism

OPS = ("blur", "resize", "noise", "jpeg")  # applied in this order


@dataclass(frozen=True)
class DegradeConfig:
    p_blur: float = 0.5
    p_resize: float = 0.5
    p_noise: float = 0.5
    p_jpeg: float = 0.5
    blur_sigma: tuple[float, float] = (0.1, 3.0)
    resize_scale: tuple[float, float] = (0.25, 0.9)  # down factor before scaling back up
    noise_sigma: tuple[float, float] = (1.0, 25.0)  # on the 0-255 scale
    jpeg_quality: tuple[int, int] = (30, 95)
    min_ops: int = 0  # if fewer ops were drawn, add random missing ones (same seed => same result)

    @classmethod
    def always(cls) -> "DegradeConfig":
        """Every op on every clip: the worst case for CPU cost."""
        return cls(p_blur=1.0, p_resize=1.0, p_noise=1.0, p_jpeg=1.0)


_INTERP_DOWN = (cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC)
_INTERP_UP = (cv2.INTER_LINEAR, cv2.INTER_CUBIC)


def make_seed(base_seed: int, epoch: int, index: int) -> int:
    """Per-sample seed that depends on (base_seed, epoch, sample index)."""
    return int(np.random.SeedSequence([base_seed, epoch, index]).generate_state(1, dtype=np.uint32)[0])


def sample_params(seed: int, cfg: DegradeConfig) -> dict:
    """Deterministic parameter draw for one clip. Contains only JSON-friendly values."""
    rng = np.random.default_rng(seed)
    p = {"seed": int(seed)}

    def draw(op: str) -> None:
        if op == "blur":
            p["blur_sigma"] = float(rng.uniform(*cfg.blur_sigma))
        elif op == "resize":
            p["resize_scale"] = float(rng.uniform(*cfg.resize_scale))
            p["resize_down"] = int(rng.integers(len(_INTERP_DOWN)))
            p["resize_up"] = int(rng.integers(len(_INTERP_UP)))
        elif op == "noise":
            p["noise_sigma"] = float(rng.uniform(*cfg.noise_sigma))
        else:
            p["jpeg_quality"] = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))

    for op, prob in zip(OPS, (cfg.p_blur, cfg.p_resize, cfg.p_noise, cfg.p_jpeg)):
        if rng.random() < prob:
            draw(op)
    present = lambda op: {"blur": "blur_sigma", "resize": "resize_scale", "noise": "noise_sigma", "jpeg": "jpeg_quality"}[op] in p  # noqa: E731
    while sum(present(o) for o in OPS) < min(cfg.min_ops, len(OPS)):
        missing = [o for o in OPS if not present(o)]
        draw(missing[int(rng.integers(len(missing)))])
    return p


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)


def _resize(img: np.ndarray, scale: float, down: int, up: int) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=_INTERP_DOWN[down])
    return cv2.resize(small, (w, h), interpolation=_INTERP_UP[up])


def _noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = img.astype(np.float32) + rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def _jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)


def degrade_clip(frames: np.ndarray, seed: int, cfg: DegradeConfig | None = None) -> tuple[np.ndarray, dict]:
    """Degrade a clip of uint8 frames shaped (T, H, W, 3), RGB or BGR alike.

    Returns the degraded clip and the parameter dict (which includes the seed).
    """
    cfg = cfg or DegradeConfig()
    params = sample_params(seed, cfg)
    noise_rng = np.random.default_rng([seed, 1])  # separate stream, so noise draws never shift the parameters
    out = np.empty_like(frames)
    for t in range(frames.shape[0]):
        img = frames[t]
        if "blur_sigma" in params:
            img = _blur(img, params["blur_sigma"])
        if "resize_scale" in params:
            img = _resize(img, params["resize_scale"], params["resize_down"], params["resize_up"])
        if "noise_sigma" in params:
            img = _noise(img, params["noise_sigma"], noise_rng)
        if "jpeg_quality" in params:
            img = _jpeg(img, params["jpeg_quality"])
        out[t] = img
    return out, params


def params_to_json(params: dict) -> str:
    return json.dumps(params, sort_keys=True)


def config_to_dict(cfg: DegradeConfig) -> dict:
    return asdict(cfg)
