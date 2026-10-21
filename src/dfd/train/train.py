"""Phase 2 training harness: config-driven, fp32, LayerNorm-only PEFT by default, BCE on mean-pooled clip logits.

    python -m dfd.train.train --config configs/train/smoke_local.yaml [--set train.max_steps=200 ...] [--resume auto]

What a run does (all under <data_root>/runs/<name>/): copies the config, writes one JSON line per step to log.jsonl
(loss, images/s, VRAM peak, seed, machine, git hash), one line per sample to samples.jsonl (seed and the degradation that
was applied), checkpoints (trainable parameters + optimizer + step) to ckpt_<step>.pt and last.pt, and evaluation results to
eval_<step>.json. Resume is exact because the batch order and the degradation seeds are pure functions of
(seed, epoch, step) and not of any running RNG state.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic cuBLAS; must precede CUDA use

import argparse  # noqa: E402
import copy  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from dfd.data.clip_dataset import ClipDataset, TrainDegrade, build_eval_copies, load_manifest  # noqa: E402
from dfd.models.classifier import build_classifier  # noqa: E402
from dfd.train.evaluate import evaluate  # noqa: E402
from dfd.utils.config import data_root, load_yaml  # noqa: E402

DEFAULTS = {
    "name": "run",
    "seed": 0,
    "deterministic": True,
    "machine": None,                     # label for the logs; default = hostname
    "data": {"manifest": "manifests/local_v1_slice.parquet", "split_csv": None, "split_column": "split",
             "train_splits": ["train"], "eval_splits": ["val", "test"], "recipe": "r1", "max_train": None},  # max_train: overfit/debug subset size
    "degrade": {"p": 0.5, "min_ops": 1},  # live training degradation; p = probability a sample is degraded
    "eval": {"variants": ["clean", "jpeg", "blur", "noise", "resize"], "seed": 20261021, "every": 0, "final": True,
             "max_per_split": None, "batch_clips": 4,
             "strengths": {"jpeg_quality": 50, "blur_sigma": 1.5, "noise_sigma": 10.0, "resize_scale": 0.5}},
    "model": {"contiguous_attn": True, "pretrained": "openai", "peft": "layernorm", "grad_checkpointing": False},
    "optim": {"lr": 1.0e-3, "weight_decay": 0.0, "betas": [0.9, 0.999], "grad_clip": None},
    "train": {"batch_clips": 4, "max_steps": 200, "ckpt_every": 100, "num_workers": 4, "runs_dir": "runs",
              "resume": None, "device": "auto"},
}


def deep_update(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def apply_overrides(cfg: dict, items: list[str]) -> dict:
    for it in items or []:
        key, val = it.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def git_info() -> str:
    repo = Path(__file__).resolve().parents[3]
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo, capture_output=True, text=True).stdout.strip())
        return h + ("+dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def vram_mib(device: torch.device) -> float | None:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    if device.type == "mps":
        return round(torch.mps.current_allocated_memory() / 2**20, 1)   # MPS has no peak counter: current allocation
    return None


class TrainStream(Dataset):
    """Item j of the stream is sample (j mod B) of step start + j // B. Epoch e uses permutation(seed, e); the last
    partial batch of an epoch is dropped. Everything is a pure function of (seed, j), so a resumed run sees exactly the
    batches (and degradation seeds) of an uninterrupted one."""

    def __init__(self, base: ClipDataset, batch_clips: int, seed: int, start_step: int, n_steps: int):
        self.base, self.B, self.seed, self.start, self.n = base, batch_clips, seed, start_step, n_steps
        self.spe = len(base) // batch_clips
        if self.spe < 1:
            raise ValueError(f"train split has {len(base)} clips, fewer than one batch of {batch_clips}")
        self._perms: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return self.n * self.B

    def _perm(self, epoch: int) -> np.ndarray:
        if epoch not in self._perms:
            self._perms = {epoch: np.random.default_rng([self.seed, epoch]).permutation(len(self.base))}
        return self._perms[epoch]

    def __getitem__(self, j: int) -> dict:
        step, pos = divmod(self.start * self.B + j, self.B)
        epoch, k = divmod(step, self.spe)
        item = self.base.get(int(self._perm(epoch)[k * self.B + pos]), epoch)
        item["step"], item["epoch"] = step, epoch
        return item


def save_checkpoint(path: Path, model, opt, step: int, cfg: dict, report: dict) -> None:
    trainable = {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}
    blob = {"step": step, "trainable": trainable, "optimizer": opt.state_dict(), "cfg": cfg, "git": git_info(),
            "peft": {k: v for k, v in report.items() if k != "trainable_names"}, "torch": torch.__version__}
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, model, opt, device: torch.device) -> int:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(blob["trainable"]) != names:
        raise ValueError(f"checkpoint trainable set differs from the model's ({len(blob['trainable'])} vs {len(names)} tensors)")
    params = dict(model.named_parameters())
    with torch.no_grad():
        for n, t in blob["trainable"].items():
            params[n].copy_(t.to(device))
    opt.load_state_dict(blob["optimizer"])
    for st in opt.state.values():
        for k, v in st.items():
            if torch.is_tensor(v):
                st[k] = v.to(device)
    return int(blob["step"])


def eval_subset(df, splits, max_per_split, seed):
    if not max_per_split:
        return df
    keep = []
    for sp in splits:
        sub = df[df.split == sp]
        keep.append(sub.sample(n=min(max_per_split, len(sub)), random_state=seed))
    import pandas as pd
    return pd.concat(keep).reset_index(drop=True)


def run_training(cfg: dict, resume: str | None = None) -> dict:
    cfg = deep_update(DEFAULTS, cfg)
    root = data_root()
    seed_everything(cfg["seed"], cfg["deterministic"])
    device = pick_device(cfg["train"]["device"])
    machine = cfg["machine"] or socket.gethostname()
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else device.type
    run_dir = root / cfg["train"]["runs_dir"] / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    d = cfg["data"]
    split_csv = (Path(d["split_csv"]) if Path(str(d["split_csv"])).is_absolute() else Path(__file__).resolve().parents[3] / d["split_csv"]) if d["split_csv"] else None
    all_df = load_manifest(d["manifest"], None, split_csv, d["split_column"], root)
    train_df = all_df[all_df.split.isin(d["train_splits"])].reset_index(drop=True)
    if d.get("max_train"):
        train_df = train_df.sample(n=min(int(d["max_train"]), len(train_df)), random_state=cfg["seed"]).reset_index(drop=True)
    eval_df = eval_subset(all_df[all_df.split.isin(d["eval_splits"])].reset_index(drop=True), d["eval_splits"], cfg["eval"]["max_per_split"], cfg["seed"])

    model, report = build_classifier(cfg["model"])
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg["optim"]
    opt = torch.optim.AdamW(params, lr=o["lr"], weight_decay=o["weight_decay"], betas=tuple(o["betas"]))

    start = 0
    resume = resume or cfg["train"]["resume"]
    ckpt = run_dir / "last.pt" if resume == "auto" else (Path(resume) if resume else None)
    if ckpt is not None and ckpt.exists():
        start = load_checkpoint(ckpt, model, opt, device)
        print(f"resumed from {ckpt} at step {start}", flush=True)

    t = cfg["train"]
    B, max_steps = t["batch_clips"], t["max_steps"]
    base = ClipDataset(train_df, root, train_degrade=TrainDegrade.from_dict(cfg["degrade"]), base_seed=cfg["seed"], recipe=d["recipe"])
    stream = TrainStream(base, B, cfg["seed"], start, max(max_steps - start, 0))
    nw = t["num_workers"]
    dl = DataLoader(stream, batch_size=B, shuffle=False, num_workers=nw, drop_last=True, persistent_workers=nw > 0,
                    prefetch_factor=4 if nw > 0 else None)

    ev = cfg["eval"]
    variants = ev["variants"]
    if (ev["final"] or ev["every"]) and len(eval_df):
        rep = build_eval_copies(eval_df, root, tuple(v for v in variants if v != "clean"), ev["seed"], ev["strengths"], d["recipe"])
        print("fixed eval copies:", {k: v["created"] for k, v in rep.items()}, flush=True)

    info = {"machine": machine, "device": gpu, "git": git_info(), "seed": cfg["seed"], "grad_ckpt": cfg["model"]["grad_checkpointing"],
            "batch_clips": B, "trainable": report["trainable"], "total": report["total"], "torch": torch.__version__}
    print(json.dumps(info), flush=True)
    log, slog = open(run_dir / "log.jsonl", "a"), open(run_dir / "samples.jsonl", "a")
    losses, ips, step_secs, vram = [], [], [], []
    it = iter(dl)
    eval_results = {}
    t_wall = time.perf_counter()
    for step in range(start, max_steps):
        tw = time.perf_counter()
        batch = next(it)
        t_wait = time.perf_counter() - tw
        x, y = batch["pixels"].to(device), batch["label"].to(device)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        if o["grad_clip"]:
            torch.nn.utils.clip_grad_norm_(params, o["grad_clip"])
        opt.step()
        lv = loss.item()
        sync(device)
        dt = time.perf_counter() - t0
        n_img = x.shape[0] * x.shape[1]
        losses.append(lv); ips.append(n_img / dt); step_secs.append(dt); vram.append(vram_mib(device))
        log.write(json.dumps({"step": step + 1, "epoch": int(batch["epoch"][0]), "loss": lv, "images_per_s": round(n_img / dt, 2),
                              "step_s": round(dt, 4), "data_wait_s": round(t_wait, 4), "vram_peak_mib": vram[-1], "lr": o["lr"],
                              **info}) + "\n")
        log.flush()
        for sid, sd, dg in zip(batch["sample_id"], batch["seed"].tolist(), batch["degradation"]):
            slog.write(json.dumps({"step": step + 1, "sample_id": sid, "seed": sd, "degradation": json.loads(dg)}) + "\n")
        slog.flush()
        done = step + 1
        if t["ckpt_every"] and (done % t["ckpt_every"] == 0 or done == max_steps):
            save_checkpoint(run_dir / f"ckpt_{done}.pt", model, opt, done, cfg, report)
            save_checkpoint(run_dir / "last.pt", model, opt, done, cfg, report)
        if ev["every"] and done % ev["every"] == 0 and done != max_steps and len(eval_df):
            eval_results[done] = evaluate(model, eval_df, root, d["eval_splits"], variants, device, ev["batch_clips"], nw, d["recipe"])
            (run_dir / f"eval_{done}.json").write_text(json.dumps(eval_results[done], indent=1))
    if ev["final"] and len(eval_df):
        eval_results[max_steps] = evaluate(model, eval_df, root, d["eval_splits"], variants, device, ev["batch_clips"], nw, d["recipe"])
        (run_dir / f"eval_{max_steps}.json").write_text(json.dumps(eval_results[max_steps], indent=1))
    log.close(); slog.close()
    warm = ips[5:] if len(ips) > 8 else ips
    return {"run_dir": str(run_dir), "start_step": start, "steps_run": len(losses), "losses": losses, "info": info,
            "images_per_s_median": statistics.median(warm) if warm else None, "step_s_median": statistics.median(step_secs) if step_secs else None,
            "vram_peak_mib_max": max([v for v in vram if v is not None], default=None), "wall_s": time.perf_counter() - t_wall,
            "eval": eval_results, "trainable_report": {k: v for k, v in report.items() if k != "trainable_names"}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.max_steps=50")
    ap.add_argument("--resume", default=None, help="'auto' = <run>/last.pt, or a checkpoint path")
    a = ap.parse_args()
    cfg = apply_overrides(load_yaml(a.config), a.set)
    out = run_training(cfg, a.resume)
    losses = out.pop("losses")
    out["loss_first5_mean"] = float(np.mean(losses[:5])) if losses else None
    out["loss_last20_mean"] = float(np.mean(losses[-20:])) if losses else None
    print(json.dumps({k: v for k, v in out.items() if k != "eval"}, indent=1))
    for sp, vs in out["eval"].get(max(out["eval"]) if out["eval"] else None, {}).items():
        for v, r in vs.items():
            print(f"eval {sp:5s} {v:7s} auc {r['auc']:.3f} bacc {r['balanced_accuracy']:.3f} n {r['n']}")


if __name__ == "__main__":
    main()
