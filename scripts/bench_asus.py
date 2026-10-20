"""ASUS throughput benchmarks. All numbers are PRELIMINARY; the GPU part uses SYNTHETIC input.

  python scripts/bench_asus.py cache   # throwaway pixel cache from local Celeb-DF v2 videos
  python scripts/bench_asus.py gpu     # CLIP ViT-B/16 LayerNorm-only training step, synthetic tensors
  python scripts/bench_asus.py cpu     # DataLoader samples/s with live degradations

Outputs go to <data_root>/scratch/bench/*.json (data_root from configs/paths.yaml), never into git.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CLIPS, FRAMES, SIDE = 200, 8, 224


def data_root() -> Path:
    for line in (REPO / "configs" / "paths.yaml").read_text().splitlines():
        if line.strip().startswith("data_root:"):
            return Path(line.split(":", 1)[1].strip())
    raise SystemExit("data_root missing in configs/paths.yaml")


def bench_dir() -> Path:
    d = data_root() / "scratch" / "bench"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------------------------------------------------------------- cache
def build_cache(celeb_root: Path) -> None:
    import cv2

    rng = np.random.default_rng(0)
    out = np.empty((CLIPS, FRAMES, SIDE, SIDE, 3), dtype=np.uint8)
    meta, skipped = [], []
    t0 = time.perf_counter()
    for sub in ("Celeb-real", "Celeb-synthesis"):
        files = sorted((celeb_root / sub).glob("*.mp4"))
        taken = 0
        for k in rng.permutation(len(files)):
            if taken == CLIPS // 2:
                break
            path = files[k]
            cap = cv2.VideoCapture(str(path))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frames = []
            if n >= 100:  # some files hold a single frame
                for f in np.linspace(0, n - 1, FRAMES, dtype=int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                    ok, bgr = cap.read()
                    if not ok:
                        break
                    frames.append(cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (SIDE, SIDE), interpolation=cv2.INTER_AREA))
            cap.release()
            if len(frames) != FRAMES:
                skipped.append({"video": path.name, "folder": sub, "frame_count": n})
                continue
            out[len(meta)] = np.stack(frames)
            meta.append({"video": path.name, "folder": sub, "frames": n})
            taken += 1
    assert len(meta) == CLIPS
    d = bench_dir()
    np.save(d / "celebdf_cache.npy", out)
    (d / "celebdf_cache.json").write_text(json.dumps({"used": meta, "skipped": skipped}))
    print(f"cache: {out.shape} {out.nbytes / 1e6:.1f} MB from {len(meta)} videos ({len(skipped)} skipped: {skipped}) in {time.perf_counter() - t0:.0f}s -> {d}")


# ---------------------------------------------------------------- gpu
def build_model(attn: str = "contiguous"):
    """Vision tower via dfd.models.build_backbone. Default attn='contiguous' (ContiguousMHA wrapper, adopted on CUDA after tests);
    attn='stock' builds plain open_clip attention for comparisons."""
    import torch

    from dfd.models import build_backbone, set_layernorm_trainable

    visual = build_backbone(contiguous_attn=(attn == "contiguous"), cache_dir=str(data_root() / "scratch" / "hf_cache"))
    total_visual = sum(p.numel() for p in visual.parameters())
    n_ln = set_layernorm_trainable(visual)
    head = torch.nn.Linear(512, 2)
    n_head = sum(p.numel() for p in head.parameters())
    counts = {"attn": attn, "visual_params": total_visual, "layernorm_trainable": n_ln, "head_trainable": n_head, "trainable_total": n_ln + n_head}
    return visual, head, counts


SLOW_STEP_SEC = 120.0
VRAM_MARGIN_MIB = 512


class Aborted(Exception):
    def __init__(self, reason: str, **info):
        super().__init__(reason)
        self.reason, self.info = reason, info


def is_oom(e: BaseException) -> bool:
    import torch

    return isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower()


def run_config(visual, head, batch: int, checkpointing: bool, precision: str, baseline_mib: float, total_mib: float) -> dict:
    """One training configuration. fp16 = autocast + GradScaler (the brief); fp32 = plain (added after fp16 proved slow here)."""
    import torch

    amp = precision == "fp16"
    visual.set_grad_checkpointing(checkpointing)
    params = [p for p in list(visual.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    x = torch.randn(batch * FRAMES, 3, SIDE, SIDE, device="cuda")
    y = torch.randint(0, 2, (batch,), device="cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    warmup, steps = 3, 20  # cut to 1 + 5 once a step proves slow (fp16 on this GPU)
    times: list[float] = []
    used_at_peak = 0.0
    i = 0
    while i < warmup + steps:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            emb = visual(x)
            logits = head(emb).view(batch, FRAMES, 2).float().mean(1)
            loss = torch.nn.functional.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        step_sec = time.perf_counter() - t0
        reserved = torch.cuda.max_memory_reserved() / 2**20
        if reserved + baseline_mib > total_mib:  # beyond physical VRAM: Windows spills to system RAM instead of failing
            raise Aborted("exceeds_vram", step_sec=round(step_sec, 1), peak_reserved_MiB=round(reserved, 1))
        if step_sec > SLOW_STEP_SEC:
            raise Aborted("step_too_slow", step_sec=round(step_sec, 1), peak_reserved_MiB=round(reserved, 1))
        if i == 0 and step_sec > 4.0:
            warmup, steps = 1, 5
        if i >= warmup:
            times.append(step_sec)
        if i == warmup + steps - 1:
            free, total = torch.cuda.mem_get_info()
            used_at_peak = (total - free) / 2**20
        i += 1
    sec = statistics.median(times)
    res = {
        "precision": precision,
        "batch_clips": batch,
        "images_per_step": batch * FRAMES,
        "grad_checkpointing": checkpointing,
        "timed_steps": len(times),
        "peak_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_reserved_MiB": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "device_used_MiB": round(used_at_peak, 1),
        "fits_with_0.5GB_margin": used_at_peak <= total_mib - VRAM_MARGIN_MIB,
        "sec_per_step_median": round(sec, 4),
        "sec_per_step_min": round(min(times), 4),
        "sec_per_step_max": round(max(times), 4),
        "images_per_sec": round(batch * FRAMES / sec, 1),
        "loss_finite": bool(torch.isfinite(loss).item()),
    }
    del x, y, emb, logits, loss, opt, scaler
    gc.collect()
    torch.cuda.empty_cache()
    return res


def gpu_one(precision: str, ckpt: bool, batch: int, attn: str = "contiguous") -> None:
    """One configuration in this (fresh) process; prints a single JSON line."""
    import torch

    free0, total0 = torch.cuda.mem_get_info()
    visual, head, counts = build_model(attn)
    visual.to("cuda")
    head.to("cuda")
    baseline = (total0 - free0) / 2**20
    base = {"attn": attn, "precision": precision, "batch_clips": batch, "images_per_step": batch * FRAMES, "grad_checkpointing": ckpt, "baseline_used_MiB": round(baseline, 1)}
    try:
        r = run_config(visual, head, batch, ckpt, precision, baseline, total0 / 2**20)
        r["baseline_used_MiB"] = round(baseline, 1)
        r["attn"] = attn
    except Aborted as e:
        r = {**base, "ABORTED": e.reason, **e.info}
    except Exception as e:  # noqa: BLE001
        if not is_oom(e):
            raise
        r = {**base, "OOM": True}
    print("RESULT " + json.dumps(r), flush=True)


def gpu_bench(attn: str = "contiguous", precisions: tuple = ("fp16", "fp32"), tag: str = "") -> None:
    """Sweep: every configuration runs in its own process, so an over-subscribed run cannot slow the next one."""
    import subprocess
    import sys

    results = []
    for precision in precisions:
        for ckpt in (False, True):
            for batch in (1, 2, 4, 8, 16):
                cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "gpu-one", "--precision", precision, "--batch", str(batch), "--attn", attn] + (["--ckpt"] if ckpt else [])
                out = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"})
                line = [ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")]
                if not line:
                    raise RuntimeError(out.stderr[-2000:])
                r = json.loads(line[0][7:])
                print(json.dumps(r), flush=True)
                results.append(r)
                (bench_dir() / f"gpu_results_partial{tag}.json").write_text(json.dumps(results, indent=1))
                if r.get("ABORTED") or r.get("OOM"):
                    break  # stop this sweep at the first failure
    (bench_dir() / f"gpu_results{tag}.json").write_text(json.dumps({"results": results}, indent=1))

# ---------------------------------------------------------------- cpu
class ClipCache:
    """Minimal Dataset over the throwaway cache; degradation optional."""

    def __init__(self, path: Path, cfg, base_seed: int = 0):
        self.path, self.cfg, self.base_seed, self.epoch = path, cfg, base_seed, 0
        self.arr = None
        self.n = np.load(path, mmap_mode="r").shape[0]

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        import torch

        from dfd.data.degrade import degrade_clip, make_seed

        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        clip = np.array(self.arr[i])
        seed = make_seed(self.base_seed, self.epoch, i)
        if self.cfg is not None:
            clip, _ = degrade_clip(clip, seed, self.cfg)
        return torch.from_numpy(clip), seed


def cpu_bench() -> None:
    import torch
    from torch.utils.data import DataLoader

    from dfd.data.degrade import DegradeConfig, config_to_dict, degrade_clip

    path = bench_dir() / "celebdf_cache.npy"
    cores = os.cpu_count()
    print(f"logical cores: {cores}; cache {path}")
    out = {"logical_cores": cores, "configs": {}}
    cfgs = {"load_only": None, "default_p0.5": DegradeConfig(), "all_four_ops": DegradeConfig.always()}
    for name, cfg in cfgs.items():
        out["configs"][name] = {"cfg": config_to_dict(cfg) if cfg else None, "workers": {}}
        for w in (0, 2, 4):
            ds = ClipCache(path, cfg)
            dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=w, persistent_workers=w > 0, prefetch_factor=4 if w else None)
            rates = []
            for epoch in range(4):  # epoch 0 warms workers and the page cache
                ds.epoch = epoch  # persistent workers keep their own copy: seeds repeat per epoch here, which is fine for throughput
                t0 = time.perf_counter()
                n = 0
                for xb, _ in dl:
                    n += xb.shape[0]
                dt = time.perf_counter() - t0
                if epoch > 0:
                    rates.append(n / dt)
            clips = statistics.median(rates)
            out["configs"][name]["workers"][w] = {"clips_per_sec": round(clips, 1), "frames_per_sec": round(clips * FRAMES, 1)}
            print(name, "workers", w, out["configs"][name]["workers"][w])
            del dl
    # per-op cost in the main process (all four ops, one clip = 8 frames)
    import cv2

    from dfd.data import degrade as dg

    arr = np.load(path, mmap_mode="r")
    clips = [np.array(arr[i]) for i in range(40)]
    cfg = DegradeConfig.always()
    op_ms = {}
    for op, fn in (
        ("blur", lambda c, p: [dg._blur(f, p["blur_sigma"]) for f in c]),
        ("resize", lambda c, p: [dg._resize(f, p["resize_scale"], p["resize_down"], p["resize_up"]) for f in c]),
        ("noise", lambda c, p: [dg._noise(f, p["noise_sigma"], np.random.default_rng(1)) for f in c]),
        ("jpeg", lambda c, p: [dg._jpeg(f, p["jpeg_quality"]) for f in c]),
    ):
        t0 = time.perf_counter()
        for i, c in enumerate(clips):
            fn(c, dg.sample_params(i, cfg))
        op_ms[op] = round((time.perf_counter() - t0) / len(clips) * 1000, 2)
    t0 = time.perf_counter()
    for i, c in enumerate(clips):
        degrade_clip(c, i, cfg)
    op_ms["all_four_total"] = round((time.perf_counter() - t0) / len(clips) * 1000, 2)
    out["ms_per_clip_single_process"] = op_ms
    print("ms per 8-frame clip, single process:", op_ms)
    (bench_dir() / "cpu_results.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["cache", "gpu", "gpu-one", "cpu"])
    ap.add_argument("--precision", default="fp16")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--attn", default="contiguous", choices=["stock", "contiguous"], help="contiguous = wrapper (default); stock = plain open_clip, for comparisons")
    ap.add_argument("--precisions", default="fp16,fp32")
    ap.add_argument("--tag", default="")
    ap.add_argument("--celeb-root", default=r"C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\Celeb-DF-v2")
    a = ap.parse_args()
    if a.what == "cache":
        build_cache(Path(a.celeb_root))
    elif a.what == "gpu":
        gpu_bench(a.attn, tuple(a.precisions.split(",")), a.tag)
    elif a.what == "gpu-one":
        gpu_one(a.precision, a.ckpt, a.batch, a.attn)
    else:
        cpu_bench()
