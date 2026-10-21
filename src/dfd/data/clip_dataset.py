"""Clip dataset over the r1 pixel master: 8 ordered full frames per video, CLIP-normalised, with live or fixed degradation.

One item = one video clip. A batch of N items is therefore N videos x 8 frames, i.e. a clip's 8 frames are always in the
same batch (grouped sampling by video). Item fields:
  pixels      float32 [8, 3, 224, 224], CLIP mean/std normalised
  label       float32, 1.0 = fake, 0.0 = real
  sample_id   manifest sample_id (str);  video_id  manifest video_id or the sample_id
  timestamps  float32 [8], seconds from stream start (NaN if unknown)
  seed        int, the per-sample degradation seed (0 for clean eval items)
  degradation str, JSON of what was applied: {"variant": ..., "seed": ..., "applied": bool, "params": {...}}

Training degradation (6A.3 Option 2): live on CPU in the DataLoader, applied to a sample with probability p (config);
the seed depends only on (base_seed, epoch, sha1(sample_id)), so it is the same on every machine and worker count.
Evaluation never degrades live: clean items are the master pixels untouched; fixed degraded copies are generated once
by `build_eval_copies` with a stored seed and then simply read back.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from dfd.data.degrade import DegradeConfig, degrade_clip, make_seed
from dfd.data.sampler import decode_pixels, encode_pixels

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
EVAL_VARIANTS = ("jpeg", "blur", "noise", "resize")


def eval_variant_cfg(name: str, strengths: dict | None = None) -> DegradeConfig:
    """One op, fixed strength (first-pass defaults, not a ruling; override via config)."""
    s = {"jpeg_quality": 50, "blur_sigma": 1.5, "noise_sigma": 10.0, "resize_scale": 0.5, **(strengths or {})}
    off = dict(p_blur=0.0, p_resize=0.0, p_noise=0.0, p_jpeg=0.0)
    if name == "jpeg":
        return DegradeConfig(**{**off, "p_jpeg": 1.0}, jpeg_quality=(int(s["jpeg_quality"]),) * 2)
    if name == "blur":
        return DegradeConfig(**{**off, "p_blur": 1.0}, blur_sigma=(float(s["blur_sigma"]),) * 2)
    if name == "noise":
        return DegradeConfig(**{**off, "p_noise": 1.0}, noise_sigma=(float(s["noise_sigma"]),) * 2)
    if name == "resize":
        return DegradeConfig(**{**off, "p_resize": 1.0}, resize_scale=(float(s["resize_scale"]),) * 2)
    raise ValueError(f"unknown eval variant {name!r}")


@dataclass
class TrainDegrade:
    """Live training degradation: apply to a sample with probability p; when applied, draw ops per `cfg`."""
    p: float = 0.5
    cfg: DegradeConfig = field(default_factory=lambda: DegradeConfig(min_ops=1))

    @classmethod
    def from_dict(cls, d: dict | None) -> "TrainDegrade | None":
        if not d or float(d.get("p", 0)) <= 0:
            return None
        ops = {k: v for k, v in d.items() if k != "p"}
        for k in ("blur_sigma", "resize_scale", "noise_sigma", "jpeg_quality"):
            if k in ops:
                ops[k] = tuple(ops[k])
        ops.setdefault("min_ops", 1)
        return cls(p=float(d["p"]), cfg=DegradeConfig(**ops))


def sample_hash(sample_id: str) -> str:
    return hashlib.sha1(sample_id.encode()).hexdigest()


def sample_int(sample_id: str) -> int:
    return int(sample_hash(sample_id)[:8], 16)


def variant_path(root: Path, recipe: str, variant: str, sample_id: str) -> Path:
    h = sample_hash(sample_id)
    return root / "eval_degraded" / recipe / variant / h[:2] / f"{h}.png"


def load_manifest(manifest: str | Path | pd.DataFrame, splits: list[str] | None = None, split_csv: str | Path | None = None,
                  split_column: str = "split", root: Path | None = None) -> pd.DataFrame:
    """Manifest rows for the given splits. If split_csv is given (columns sample_id and `split_column`), its values
    replace the manifest `split` (e.g. splits/genvidbench_r1_split_iid.csv.gz). Rows with a null label or pixel_path are dropped."""
    if isinstance(manifest, pd.DataFrame):
        df = manifest.copy()
    else:
        p = Path(manifest)
        if not p.is_absolute() and root is not None and not p.exists():
            p = root / p
        df = pd.read_parquet(p)
    if split_csv is not None:
        sp = pd.read_csv(split_csv)
        if "sample_id" not in sp.columns and "video_id" in sp.columns:   # split files keyed by video_id (= manifest sample_id)
            sp = sp.rename(columns={"video_id": "sample_id"})
        sp = sp[["sample_id", split_column]].rename(columns={split_column: "split"})
        df = df.drop(columns=["split"], errors="ignore").merge(sp, on="sample_id", how="inner")
    df = df[df.label.notna() & df.pixel_path.notna()]
    if splits is not None:
        df = df[df.split.isin(splits)]
    return df.reset_index(drop=True)


def filter_rows(df: pd.DataFrame, root: Path | None = None, exclusions: str | Path | None = None, drop_eval_only: bool = True,
                drop_blank: bool = False) -> tuple[pd.DataFrame, dict]:
    """Remove rows that must not be used. eval_only rows (6.7m, DF40 face-sized clips) and rows listed in an exclusions CSV
    (column sample_id; reports/data/exclusions.csv) are always removed when asked; videos with any constant frame
    (n_constant_frames > 0) only when drop_blank (training only: they stay in evaluation). Returns (df, counts)."""
    n0, counts = len(df), {}
    if drop_eval_only and "eval_only" in df.columns:
        m = df.eval_only.fillna(False).astype(bool)
        counts["eval_only"] = int(m.sum()); df = df[~m]
    if exclusions:
        p = Path(exclusions)
        if not p.is_absolute() and not p.exists() and root is not None:
            p = Path(root) / p
        if not p.exists():
            p = Path(__file__).resolve().parents[3] / str(exclusions)
        ex = set(pd.read_csv(p, usecols=["sample_id"]).sample_id)
        m = df.sample_id.isin(ex)
        counts["excluded"] = int(m.sum()); df = df[~m]
    if drop_blank and "n_constant_frames" in df.columns:
        m = df.n_constant_frames.fillna(0) > 0
        counts["blank_frame"] = int(m.sum()); df = df[~m]
    counts["kept"], counts["input"] = len(df), n0
    return df.reset_index(drop=True), counts


class ClipDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, root: Path, variant: str = "clean", train_degrade: TrainDegrade | None = None,
                 base_seed: int = 0, recipe: str = "r1"):
        self.df, self.root, self.variant, self.recipe = manifest.reset_index(drop=True), Path(root), variant, recipe
        self.train_degrade, self.base_seed, self.epoch = train_degrade, int(base_seed), 0
        if train_degrade is not None and variant != "clean":
            raise ValueError("live degradation is for training items only (variant must be 'clean')")
        self._ts = self.df.frame_timestamps.tolist()

    def __len__(self) -> int:
        return len(self.df)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _load(self, sample_id: str, pixel_path: str) -> np.ndarray:
        path = self.root / pixel_path if self.variant == "clean" else variant_path(self.root, self.recipe, self.variant, sample_id)
        return decode_pixels(path.read_bytes(), path.suffix.lstrip("."))

    def __getitem__(self, i: int) -> dict:
        return self.get(i, self.epoch)

    def get(self, i: int, epoch: int) -> dict:
        """Item i as seen in `epoch` (the epoch only changes the live-degradation seed)."""
        r = self.df.iloc[i]
        px = self._load(r.sample_id, r.pixel_path)
        seed, info = 0, {"variant": self.variant, "applied": False}
        if self.train_degrade is not None:
            seed = make_seed(self.base_seed, int(epoch), sample_int(r.sample_id))
            info.update(variant="train_live", seed=seed)
            if np.random.default_rng([seed, 7]).random() < self.train_degrade.p:
                px, params = degrade_clip(px, seed, self.train_degrade.cfg)
                info.update(applied=True, params=params)
        x = torch.from_numpy(np.ascontiguousarray(px)).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - CLIP_MEAN) / CLIP_STD
        ts = self._ts[i]
        ts = torch.tensor([float("nan") if t is None else t for t in ts], dtype=torch.float32) if ts is not None else torch.full((8,), float("nan"))
        vid = r.video_id if "video_id" in r and isinstance(r.video_id, str) else r.sample_id
        return {"pixels": x, "label": torch.tensor(1.0 if r.label == "fake" else 0.0), "sample_id": r.sample_id, "video_id": vid,
                "timestamps": ts, "seed": seed, "degradation": json.dumps(info, sort_keys=True)}


def build_eval_copies(manifest: pd.DataFrame, root: Path, variants: tuple[str, ...] = EVAL_VARIANTS, seed: int = 20261021,
                      strengths: dict | None = None, recipe: str = "r1") -> dict:
    """Generate the fixed degraded evaluation copies once. Each variant folder keeps `_meta.json` (seed, config) and
    `_params.jsonl` (per-sample seed and drawn parameters). Existing files are kept; a different stored seed is an error."""
    root = Path(root)
    report = {}
    for v in variants:
        cfg = eval_variant_cfg(v, strengths)
        vdir = root / "eval_degraded" / recipe / v
        vdir.mkdir(parents=True, exist_ok=True)
        meta_p = vdir / "_meta.json"
        meta = json.loads(json.dumps({"variant": v, "base_seed": int(seed), "cfg": asdict(cfg), "recipe": recipe}))  # tuples -> lists
        if meta_p.exists():
            old = json.loads(meta_p.read_text())
            if old["base_seed"] != meta["base_seed"] or old["cfg"] != meta["cfg"]:
                raise ValueError(f"{vdir} was generated with a different seed/config; refuse to overwrite")
        else:
            meta_p.write_text(json.dumps(meta, indent=1))
        made = 0
        with open(vdir / "_params.jsonl", "a") as plog:
            for r in manifest.itertuples():
                out = variant_path(root, recipe, v, r.sample_id)
                if out.exists():
                    continue
                s = make_seed(seed, 0, sample_int(r.sample_id))
                px = decode_pixels((root / r.pixel_path).read_bytes(), Path(r.pixel_path).suffix.lstrip("."))
                dpx, params = degrade_clip(px, s, cfg)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(encode_pixels(dpx, "png"))
                plog.write(json.dumps({"sample_id": r.sample_id, "seed": s, "params": params}) + "\n")
                made += 1
        report[v] = {"created": made, "dir": str(vdir)}
    return report
