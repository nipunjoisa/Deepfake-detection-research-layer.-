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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from dfd.data.clip_dataset import ClipDataset, TrainDegrade, build_eval_copies, filter_rows, load_manifest  # noqa: E402
from dfd.models.classifier import build_classifier  # noqa: E402
from dfd.train.evaluate import evaluate, predict, predict_fast  # noqa: E402
from dfd.train.metadata_ref import fit_metadata_model, metadata_auc  # noqa: E402
from dfd.train.sampling import BalancedStream, MixedStream, domain_key  # noqa: E402
from dfd.train.schedule import lr_factor  # noqa: E402
from dfd.utils.config import data_root, load_yaml  # noqa: E402

DEFAULTS = {
    "name": "run",
    "seed": 0,
    "deterministic": True,
    "machine": None,                     # label for the logs; default = hostname
    "data": {"manifest": "manifests/local_v1_slice.parquet", "split_csv": None, "split_column": "split",
             "train_splits": ["train"], "eval_splits": ["val", "test"], "recipe": "r1", "max_train": None,  # max_train: overfit/debug subset size
             "exclusions": None,                # CSV with sample_id (e.g. reports/data/exclusions.csv): removed everywhere
             "drop_eval_only": True,            # eval_only rows (6.7m, DF40 face-sized) never trained or validated on
             "drop_blank_from_train": False,    # videos with a constant frame: removed from TRAINING only, kept in evaluation
             "balanced": False,                 # generator- and class-balanced batches (dfd.train.sampling.BalancedStream)
             "train_domains": None,             # e.g. [face]: train only on that domain (scene = GenVidBench, face = FF++/DF40)
             "domain_mix": None},               # e.g. {scene: 5, face: 3}: fixed per-domain slots per batch (MixedStream)
    "degrade": {"p": 0.5, "min_ops": 1},  # live training degradation; p = probability a sample is degraded
    "eval": {"variants": ["clean", "jpeg", "blur", "noise", "resize"], "seed": 20261021, "every": 0, "final": True,
             "max_per_split": None, "batch_clips": 4,
             "strengths": {"jpeg_quality": 50, "blur_sigma": 1.5, "noise_sigma": 10.0, "resize_scale": 0.5},
             "val_split": "val",                # periodic evaluation / model selection uses only this split
             "val_subset": None,                # fixed seeded subset size for the clean periodic evaluation (None = all)
             "val_degraded_subset": None,       # fixed seeded subset (of the clean subset) for the degraded variants
             "metadata_reference": True,        # report a metadata-only GBT AUC next to every evaluated split
             "val_domains": None},              # e.g. {scene: 1500, face: 1000}: fixed per-domain val subsets; best = mean domain AUC
    "model": {"contiguous_attn": True, "pretrained": "openai", "peft": "layernorm", "grad_checkpointing": False},
    "optim": {"lr": 1.0e-3, "lr_backbone": None, "lr_head": None, "weight_decay": 0.0, "betas": [0.9, 0.999], "grad_clip": None,
              "schedule": {"kind": "constant", "warmup_steps": 0, "min_ratio": 0.0}},
    "train": {"batch_clips": 4, "max_steps": 200, "ckpt_every": 100, "num_workers": 4, "runs_dir": "runs",
              "resume": None, "device": "auto",
              "time_budget_s": None,            # with max_steps: auto, total steps are set after `probe_steps` from the measured rate
              "probe_steps": 100, "auto_cap": 100000,
              "eval_s_estimate": None,           # seconds per periodic evaluation used by the plan (None = measured)
              # max_seconds: stop after this wall time; pause_every/pause_s: sleep pause_s every pause_every steps (thermal tests)
              "max_seconds": None, "pause_every": 0, "pause_s": 0},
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
        v = yaml.safe_load(val)
        if isinstance(v, str):                      # YAML 1.1 reads "1e-3" as a string; numbers given on the command line should be numbers
            try:
                v = float(v)
            except ValueError:
                pass
        d[parts[-1]] = v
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


def val_eval(model, val_df, val_deg_df, root, variants, device, batch_clips, nw, recipe, meta_model) -> dict:
    """Periodic validation: clean AUC on the fixed val subset, degraded variants on the fixed degraded subset, plus the
    metadata-only reference AUC of the clean subset. Used for model selection (best.pt) - never on hold-out sets."""
    from dfd.train.metrics import auc, balanced_accuracy
    out = {}
    for v in variants:
        sub = val_df if v == "clean" else val_deg_df
        pr = predict_fast(model, ClipDataset(sub, root, variant=v, recipe=recipe), device, batch_clips, nw)
        out[v] = {"n": len(pr), "auc": auc(pr.label, pr.logit), "balanced_accuracy": balanced_accuracy(pr.label, pr.logit)}
    out["metadata_auc"] = metadata_auc(meta_model, val_df) if meta_model is not None else None
    doms = domain_key(val_df)
    if len(set(doms)) > 1:                                  # per-domain clean AUC; selection metric = their mean
        pr = predict_fast(model, ClipDataset(val_df, root, variant="clean", recipe=recipe), device, batch_clips, nw)
        pr = pr.merge(pd.DataFrame({"sample_id": val_df.sample_id, "dom": doms}), on="sample_id")
        out["domain_auc"] = {k: auc(g.label, g.logit) for k, g in pr.groupby("dom")}
        out["select_auc"] = float(np.mean(list(out["domain_auc"].values())))
    else:
        out["select_auc"] = out["clean"]["auc"]
    return out


def plan_total(cfg, step_secs, model, val_df, val_deg_df, root, device, nw, recipe, run_dir) -> int:
    """max_steps: auto. Total steps so that training plus the periodic evaluations fit in train.time_budget_s, from the
    measured median step time over the probe steps and a timed forward pass on val clips. Written to plan.json."""
    t, ev = cfg["train"], cfg["eval"]
    budget = float(t["time_budget_s"])
    step_s = statistics.median(step_secs[5:] if len(step_secs) > 10 else step_secs) + 0.02   # + data/log overhead
    probe = val_df.head(min(160, len(val_df)))           # large enough to amortise DataLoader worker start-up
    t0 = time.perf_counter()
    predict(model, ClipDataset(probe, root, recipe=recipe), device, ev["batch_clips"], nw)
    fwd_img_s = len(probe) * 8 / (time.perf_counter() - t0)
    n_deg_variants = len([v for v in ev["variants"] if v != "clean"])
    eval_s = (len(val_df) + n_deg_variants * len(val_deg_df)) * 8 / fwd_img_s
    if t.get("eval_s_estimate"):            # override when the probe is distorted (CPU contention, worker start-up)
        eval_s = float(t["eval_s_estimate"])
    elapsed = sum(step_secs)
    remain = budget - elapsed
    every = ev["every"] or 10**9
    n_more = int(remain / (step_s + eval_s / every))
    total = len(step_secs) + max(n_more, 0)
    total = min(total, int(t.get("auto_cap", 100000)))                                 # the training stream's length
    total = (total // every) * every if ev["every"] and total >= every else total      # end on an evaluation step
    plan = {"max_steps": int(total), "budget_s": budget, "probe_steps": len(step_secs), "median_step_s": round(step_s, 4),
            "train_img_s": round(cfg["train"]["batch_clips"] * 8 / step_s, 2), "eval_fwd_img_s": round(fwd_img_s, 2),
            "eval_s_each": round(eval_s, 1), "eval_s_source": "config" if t.get("eval_s_estimate") else "measured", "n_evals": int(total // every) if ev["every"] else 0,
            "projected_s": round(total * step_s + (total // every) * eval_s, 1), "time": time.strftime("%F %T")}
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=1))
    print("PLAN", json.dumps(plan), flush=True)
    return int(total)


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
    all_df, filt_counts = filter_rows(all_df, root, d.get("exclusions"), d.get("drop_eval_only", True), drop_blank=False)
    train_df = all_df[all_df.split.isin(d["train_splits"])].reset_index(drop=True)
    train_df, train_filt = filter_rows(train_df, root, None, False, drop_blank=bool(d.get("drop_blank_from_train")))
    if d.get("train_domains"):
        train_df = train_df[np.isin(domain_key(train_df), list(d["train_domains"]))].reset_index(drop=True)
    print(json.dumps({"filter_all": filt_counts, "filter_train": train_filt, "n_train": len(train_df)}), flush=True)
    if d.get("max_train"):
        train_df = train_df.sample(n=min(int(d["max_train"]), len(train_df)), random_state=cfg["seed"]).reset_index(drop=True)
    eval_df = eval_subset(all_df[all_df.split.isin(d["eval_splits"])].reset_index(drop=True), d["eval_splits"], cfg["eval"]["max_per_split"], cfg["seed"])
    evc = cfg["eval"]
    val_df = all_df[all_df.split == evc["val_split"]].reset_index(drop=True)
    if evc.get("val_domains"):
        parts = []
        for dname, n in evc["val_domains"].items():
            dv = val_df[domain_key(val_df) == dname]
            vseed = cfg["seed"] if evc.get("val_seed") is None else int(evc["val_seed"])      # val_seed pins the subsets across training seeds
            parts.append(dv.sample(n=min(int(n), len(dv)), random_state=vseed) if len(dv) > int(n) else dv)
        val_df = pd.concat(parts).reset_index(drop=True)
        print(json.dumps({"val_domains": {k: int((domain_key(val_df) == k).sum()) for k in evc["val_domains"]}}), flush=True)
    elif evc.get("val_subset") and len(val_df) > evc["val_subset"]:
        vseed = cfg["seed"] if evc.get("val_seed") is None else int(evc["val_seed"])     # val_seed pins the val subset across training seeds
        val_df = val_df.sample(n=int(evc["val_subset"]), random_state=vseed).reset_index(drop=True)
    (run_dir / "val_ids.json").write_text(json.dumps(sorted(val_df.sample_id.tolist())))     # the exact validation clips (checked across seeds)
    val_deg_df = val_df
    if evc.get("val_degraded_subset") and len(val_df) > evc["val_degraded_subset"]:
        val_deg_df = val_df.sample(n=int(evc["val_degraded_subset"]), random_state=cfg["seed"] + 1).reset_index(drop=True)
    meta_model = fit_metadata_model(train_df, cfg["seed"]) if evc.get("metadata_reference") else None

    model, report = build_classifier(cfg["model"])
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    o = cfg["optim"]
    head_ids = {id(p) for p in model.head.parameters()}
    groups = [{"params": [p for p in params if id(p) not in head_ids], "base_lr": float(o.get("lr_backbone") or o["lr"]), "name": "backbone"},
              {"params": [p for p in params if id(p) in head_ids], "base_lr": float(o.get("lr_head") or o["lr"]), "name": "head"}]
    for g in groups:
        g["lr"] = g["base_lr"]
    opt = torch.optim.AdamW(groups, lr=o["lr"], weight_decay=o["weight_decay"], betas=tuple(o["betas"]))
    sch = o.get("schedule") or {}

    start = 0
    resume = resume or cfg["train"]["resume"]
    ckpt = run_dir / "last.pt" if resume == "auto" else (Path(resume) if resume else None)
    if ckpt is not None and ckpt.exists():
        start = load_checkpoint(ckpt, model, opt, device)
        print(f"resumed from {ckpt} at step {start}", flush=True)

    t = cfg["train"]
    B, max_steps = t["batch_clips"], t["max_steps"]
    plan_p = run_dir / "plan.json"
    auto = max_steps == "auto"
    if auto and plan_p.exists():
        max_steps, auto = int(json.loads(plan_p.read_text())["max_steps"]), False   # resume keeps the planned total
    loop_end = int(t.get("auto_cap", 100000)) if auto else int(max_steps)
    base = ClipDataset(train_df, root, train_degrade=TrainDegrade.from_dict(cfg["degrade"]), base_seed=cfg["seed"], recipe=d["recipe"])
    if d.get("domain_mix"):
        stream = MixedStream(base, d["domain_mix"], cfg["seed"], start, max(loop_end - start, 0))
        assert stream.B == B, f"domain_mix slots ({stream.B}) must equal train.batch_clips ({B})"
    else:
        Stream = BalancedStream if d.get("balanced") else TrainStream
        stream = Stream(base, B, cfg["seed"], start, max(loop_end - start, 0))
    nw = t["num_workers"]
    dl = DataLoader(stream, batch_size=B, shuffle=False, num_workers=nw, drop_last=True, persistent_workers=nw > 0,
                    prefetch_factor=4 if nw > 0 else None)

    ev = cfg["eval"]
    variants = ev["variants"]
    if ev["final"] and len(eval_df):
        rep = build_eval_copies(eval_df, root, tuple(v for v in variants if v != "clean"), ev["seed"], ev["strengths"], d["recipe"])
        print("fixed eval copies:", {k: v["created"] for k, v in rep.items()}, flush=True)
    if ev["every"] and len(val_deg_df):
        rep = build_eval_copies(val_deg_df, root, tuple(v for v in variants if v != "clean"), ev["seed"], ev["strengths"], d["recipe"])
        print("fixed val copies:", {k: v["created"] for k, v in rep.items()}, "val clean", len(val_df), "val degraded", len(val_deg_df), flush=True)
    best_p = run_dir / "best.json"
    best = json.loads(best_p.read_text()) if best_p.exists() else {"val_auc": -1.0, "step": None}

    info = {"machine": machine, "device": gpu, "git": git_info(), "seed": cfg["seed"], "grad_ckpt": cfg["model"]["grad_checkpointing"],
            "batch_clips": B, "trainable": report["trainable"], "total": report["total"], "torch": torch.__version__}
    print(json.dumps(info), flush=True)
    log, slog = open(run_dir / "log.jsonl", "a"), open(run_dir / "samples.jsonl", "a")
    losses, ips, step_secs, vram = [], [], [], []
    it = iter(dl)
    eval_results = {}
    t_wall = time.perf_counter()
    step = start
    stop_at = int(t.get("stop_at") or 10**12)          # stop early but keep the schedule of max_steps (LR checks)
    while step < min(loop_end if auto else max_steps, stop_at):
        if t["max_seconds"] and time.perf_counter() - t_wall >= t["max_seconds"]:
            break
        if auto and step >= int(t.get("probe_steps", 100)):
            secs = step_secs
            if len(secs) < 10 and (run_dir / "log.jsonl").exists():   # resumed past the probe: use the logged step times
                logged = {}
                for line in (run_dir / "log.jsonl").read_text().splitlines():
                    e = json.loads(line)
                    if e["step"] <= step:
                        logged[e["step"]] = e["step_s"]
                secs = [logged[k] for k in sorted(logged)] + step_secs
            max_steps = plan_total(cfg, secs, model, val_df, val_deg_df, root, device, nw, d["recipe"], run_dir)
            auto = False
            if step >= max_steps:
                break
        total_for_lr = loop_end if auto else max_steps
        f = lr_factor(step, total_for_lr, int(sch.get("warmup_steps", 0)), float(sch.get("min_ratio", 0.0)), sch.get("kind", "constant"))
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * f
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
        aux = getattr(model, "peft_aux_loss", None)           # Effort regularisers / DevFD orthogonality + balancing (None for LayerNorm)
        aux_v = 0.0
        if aux is not None:
            a = aux(y)
            loss = loss + a
            aux_v = float(a.detach())                          # logged separately: "loss" is BCE + aux for these modes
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
                              "step_s": round(dt, 4), "data_wait_s": round(t_wait, 4), "vram_peak_mib": vram[-1],
                              "lr": {g["name"]: g["lr"] for g in opt.param_groups}, "n_fake": int(y.sum().item()), "t": round(time.time(), 3), "aux_loss": round(aux_v, 6),
                              **info}) + "\n")
        log.flush()
        for sid, sd, dg in zip(batch["sample_id"], batch["seed"].tolist(), batch["degradation"]):
            slog.write(json.dumps({"step": step + 1, "sample_id": sid, "seed": sd, "degradation": json.loads(dg)}) + "\n")
        slog.flush()
        done = step + 1
        step = done
        if t["pause_every"] and done % t["pause_every"] == 0:
            log.write(json.dumps({"event": "pause", "after_step": done, "seconds": t["pause_s"], "t": round(time.time(), 3)}) + "\n"); log.flush()
            time.sleep(t["pause_s"])
        is_last = (not auto) and (done == max_steps or done == stop_at)
        if ev["every"] and (done % ev["every"] == 0 or is_last) and len(val_df):
            te = time.perf_counter()
            r = val_eval(model, val_df, val_deg_df, root, variants, device, ev["batch_clips"], nw, d["recipe"], meta_model)
            r["step"], r["eval_s"] = done, round(time.perf_counter() - te, 1)
            eval_results[done] = r
            (run_dir / f"val_{done}.json").write_text(json.dumps(r, indent=1))
            print(json.dumps({"val_step": done, "auc_clean": r["clean"]["auc"], "select_auc": r["select_auc"], "domain_auc": r.get("domain_auc"), **{f"auc_{v}": r[v]["auc"] for v in variants if v != "clean"},
                              "metadata_auc": r.get("metadata_auc"), "eval_s": r["eval_s"]}), flush=True)
            if r["select_auc"] > best["val_auc"]:
                best = {"val_auc": r["select_auc"], "step": done, "domain_auc": r.get("domain_auc")}
                save_checkpoint(run_dir / "best.pt", model, opt, done, cfg, report)
                best_p.write_text(json.dumps(best))
        if t["ckpt_every"] and (done % t["ckpt_every"] == 0 or is_last):
            save_checkpoint(run_dir / f"ckpt_{done}.pt", model, opt, done, cfg, report)
            save_checkpoint(run_dir / "last.pt", model, opt, done, cfg, report)
    if ev["final"] and len(eval_df) and not ev["every"]:
        eval_results[max_steps] = evaluate(model, eval_df, root, d["eval_splits"], variants, device, ev["batch_clips"], nw, d["recipe"], meta_model)
        (run_dir / f"eval_{max_steps}.json").write_text(json.dumps(eval_results[max_steps], indent=1))
    log.close(); slog.close()
    warm = ips[5:] if len(ips) > 8 else ips
    return {"run_dir": str(run_dir), "start_step": start, "steps_run": len(losses), "losses": losses, "info": info,
            "images_per_s_median": statistics.median(warm) if warm else None, "step_s_median": statistics.median(step_secs) if step_secs else None,
            "vram_peak_mib_max": max([v for v in vram if v is not None], default=None), "wall_s": time.perf_counter() - t_wall,
            "eval": eval_results, "best": best, "max_steps": max_steps,
            "trainable_report": {k: v for k, v in report.items() if k != "trainable_names"}}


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
    last = out["eval"].get(max(out["eval"]) if out["eval"] else None, {})
    for sp, vs in last.items():
        if not isinstance(vs, dict):
            continue
        for v, r in vs.items():
            if isinstance(r, dict) and "auc" in r:
                print(f"eval {sp:5s} {v:7s} auc {r['auc']:.3f} bacc {r['balanced_accuracy']:.3f} n {r.get('n')}")
            elif v == "metadata_auc":
                print(f"eval {sp:5s} metadata-only reference auc {r:.3f}")


if __name__ == "__main__":
    main()
