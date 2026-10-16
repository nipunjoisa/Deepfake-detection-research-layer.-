"""PRELIMINARY forward-only throughput benchmark: CLIP ViT-B/16 image tower, fp32, on MPS.

Synthetic 224x224 inputs and randomly initialised weights (no download); throughput does not depend on
weight values. Peak memory is the max of torch.mps.current_allocated_memory() sampled after every module
forward (a hook-based estimate of the activation high-water mark, not an allocator-reported peak).

Usage: python scripts/bench_mps_forward.py [--batches 8 16 32 64] [--warmup 3] [--iters 10]
"""
import argparse
import time

import open_clip
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()

    assert torch.backends.mps.is_available(), "MPS not available"
    dev = torch.device("mps")
    model = open_clip.create_model("ViT-B-16", pretrained=None).visual.to(dev).eval()
    n_params = sum(p.numel() for p in model.parameters())

    peak = [0]

    def sample(*_):
        peak[0] = max(peak[0], torch.mps.current_allocated_memory())

    for m in model.modules():
        m.register_forward_hook(sample)

    torch.mps.synchronize()
    weights_mb = torch.mps.current_allocated_memory() / 2**20
    print(f"torch {torch.__version__}  open_clip {open_clip.__version__}  visual params {n_params/1e6:.1f}M  "
          f"weights resident {weights_mb:.0f} MiB")
    print("PRELIMINARY (synthetic tensors, random weights, fp32, MPS)")
    print(f"{'batch':>5} {'img/s':>8} {'ms/batch':>9} {'peak alloc MiB':>15} {'driver MiB':>11}")

    torch.manual_seed(0)
    with torch.no_grad():
        for bs in args.batches:
            x = torch.randn(bs, 3, 224, 224, device=dev)
            for _ in range(args.warmup):
                model(x)
            torch.mps.synchronize()
            torch.mps.empty_cache()
            peak[0] = 0
            t0 = time.perf_counter()
            for _ in range(args.iters):
                out = model(x)
            torch.mps.synchronize()
            dt = time.perf_counter() - t0
            assert out.shape == (bs, 512) and torch.isfinite(out).all()
            print(f"{bs:>5} {bs*args.iters/dt:>8.1f} {dt/args.iters*1e3:>9.1f} {peak[0]/2**20:>15.0f} "
                  f"{torch.mps.driver_allocated_memory()/2**20:>11.0f}")
            del x, out
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
