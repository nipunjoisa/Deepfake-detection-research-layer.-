"""PRELIMINARY MPS benchmarks, SYNTHETIC input: stock open_clip attention vs ContiguousMHA (dfd.models.clip_backbone).

Protocol = reports/m2-mps-train-bench.md: ViT-B-16-quickgelu, OpenAI weights, fp32, each configuration in a fresh
process, 3 warm-up steps, median of 20 timed steps, torch.mps.synchronize() around each step.
  train:   LayerNorm + Linear(512,2) trainable, 8 frames/clip, logits averaged per clip, CE, AdamW lr 1e-4;
           clips 1, 2, 4, 8; grad checkpointing off/on.
  forward: eval + no_grad, 8/16/32/64 images (stock takes PyTorch's fused MHA fast path here).
python scripts/bench_mps_attn.py sweep --out results.json      # both attn variants, both modes
python scripts/bench_mps_attn.py one --mode train --attn contiguous --batch 4 [--ckpt]
"""
import argparse, json, os, statistics, subprocess, sys, time, warnings

FRAMES, SIDE = 8, 224


def one(mode, attn, batch, ckpt, warmup=3, steps=20):
    import torch
    from dfd.models.clip_backbone import build_visual, set_layernorm_trainable
    warnings.simplefilter("always")
    with warnings.catch_warnings(record=True) as w:
        dev = torch.device("mps")
        visual = build_visual(contiguous_attn=(attn == "contiguous")).to(dev)
        torch.manual_seed(0)
        if mode == "train":
            n_train = set_layernorm_trainable(visual)
            head = torch.nn.Linear(512, 2).to(dev)
            visual.set_grad_checkpointing(ckpt)
            visual.train()
            params = [p for p in list(visual.parameters()) + list(head.parameters()) if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1e-4)
            x = torch.randn(batch * FRAMES, 3, SIDE, SIDE, device=dev)
            y = torch.randint(0, 2, (batch,), device=dev)
        else:
            visual.eval(); n_train = 0
            x = torch.randn(batch, 3, SIDE, SIDE, device=dev)
        times, cur_max, drv_max = [], 0, 0
        for i in range(warmup + steps):
            torch.mps.synchronize(); t0 = time.perf_counter()
            if mode == "train":
                logits = head(visual(x)).view(batch, FRAMES, 2).mean(1)
                loss = torch.nn.functional.cross_entropy(logits, y)
                cur_max = max(cur_max, torch.mps.current_allocated_memory())
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            else:
                with torch.no_grad():
                    out = visual(x)
                cur_max = max(cur_max, torch.mps.current_allocated_memory())
            torch.mps.synchronize(); dt = time.perf_counter() - t0
            drv_max = max(drv_max, torch.mps.driver_allocated_memory())
            if i >= warmup:
                times.append(dt)
    sec = statistics.median(times)
    imgs = batch * FRAMES if mode == "train" else batch
    return {"mode": mode, "attn": attn, "batch": batch, "images": imgs, "ckpt": ckpt, "trainable": n_train,
            "sec_median": round(sec, 4), "sec_min": round(min(times), 4), "sec_max": round(max(times), 4),
            "img_per_s": round(imgs / sec, 1), "cur_alloc_MiB_max": round(cur_max / 2**20, 1),
            "driver_MiB_max": round(drv_max / 2**20, 1),
            "warnings": sorted({f"{x.category.__name__}: {x.message}" for x in w})}


def sweep(out):
    res = []
    configs = [("forward", b, False) for b in (8, 16, 32, 64)] + \
              [("train", b, c) for c in (False, True) for b in (1, 2, 4, 8)]
    for rep in ("A", "B"):
        for attn in ("stock", "contiguous"):
            for mode, b, c in configs:
                cmd = [sys.executable, "-u", __file__, "one", "--mode", mode, "--attn", attn, "--batch", str(b)] + (["--ckpt"] if c else [])
                p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "HF_HUB_OFFLINE": "1"})
                line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
                r = json.loads(line[0][7:]) if line else {"mode": mode, "attn": attn, "batch": b, "ckpt": c, "FAILED": p.stderr[-800:]}
                r["sweep"] = rep
                print(json.dumps(r), flush=True); res.append(r)
                json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--mode", default="train"); ap.add_argument("--attn", default="contiguous")
    ap.add_argument("--batch", type=int, default=1); ap.add_argument("--ckpt", action="store_true"); ap.add_argument("--out", default="bench_mps_attn.json")
    a = ap.parse_args()
    if a.cmd == "one":
        print("RESULT " + json.dumps(one(a.mode, a.attn, a.batch, a.ckpt)), flush=True)
    else:
        sweep(a.out)
