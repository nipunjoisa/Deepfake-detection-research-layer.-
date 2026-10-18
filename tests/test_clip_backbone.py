"""ContiguousMHA must reproduce stock open_clip ViT-B/16 (fp32) up to floating-point reordering.

Tolerance (fp32): both paths compute the same sums in a different order (fused GEMM + SDPA vs MHA's batched
path). fp32 has a unit roundoff of 6e-8; a 768-long dot product accumulates about sqrt(768)*6e-8 ~ 2e-6 relative
error per GEMM, and 12 residual blocks with LayerNorm can amplify it by roughly one to two orders of magnitude.
So we require max |diff| <= 1e-4 on embeddings (values O(1), measured norm ~ 10) and on head logits, and
relative error <= 1e-3 on LayerNorm gradients (gradients are small and pass back through all 12 blocks).
The measured differences are printed with `pytest -s` and recorded in reports/m3-attn-layout.md.

Weights: OpenAI ViT-B/16 from the open_clip cache under $DFD_DATA_ROOT/scratch/hf_cache (skipped if absent).
Real frames: $DFD_DATA_ROOT/scratch/test_fixtures/frames8.npy, (8, 224, 224, 3) uint8 (skipped if absent).
"""
import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from dfd.models.clip_backbone import ContiguousMHA, build_visual, default_cache_dir, set_layernorm_trainable

CACHE = Path(default_cache_dir())
FIXTURE = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data")) / "scratch" / "test_fixtures" / "frames8.npy"
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])

pytestmark = pytest.mark.skipif(not any(CACHE.rglob("open_clip_model.safetensors")), reason="OpenAI ViT-B/16 weights not cached")


@pytest.fixture(scope="module")
def models():
    stock = build_visual(contiguous_attn=False)
    fast = copy.deepcopy(stock)
    from dfd.models.clip_backbone import patch_attention
    assert patch_attention(fast) == 12
    torch.manual_seed(0)
    head = torch.nn.Linear(512, 2)
    return stock, fast, head


def inputs(kind):
    if kind == "random":
        g = torch.Generator().manual_seed(0)
        return torch.randn(8, 3, 224, 224, generator=g)
    frames = np.load(FIXTURE)
    assert frames.shape == (8, 224, 224, 3) and frames.dtype == np.uint8
    x = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN) / STD


def test_patched_params_shared(models):
    _, fast, _ = models
    blk = fast.transformer.resblocks[0]
    assert isinstance(blk.attn, ContiguousMHA)
    assert {k for k, _ in fast.state_dict().items()} == {k for k, _ in models[0].state_dict().items()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["random", "real"])
def test_forward_matches(models, device, kind):
    if kind == "real" and not FIXTURE.exists():
        pytest.skip("no real-frame fixture")
    stock, fast, head = (m.to(device).train() for m in models)  # train mode: stock takes the non-fast MHA path
    x = inputs(kind).to(device)
    with torch.no_grad():
        e0, e1 = stock(x), fast(x)
        l0, l1 = head(e0), head(e1)
    de, dl = (e0 - e1).abs().max().item(), (l0 - l1).abs().max().item()
    print(f"\n[{device} {kind}] emb max|diff|={de:.3e} (max|emb|={e0.abs().max().item():.3f}) logits max|diff|={dl:.3e}")
    assert de <= 1e-4 and dl <= 1e-4


@pytest.mark.parametrize("device", DEVICES)
def test_layernorm_grads_match(models, device):
    stock, fast, head = (m.to(device).train() for m in models)
    for m in (stock, fast):
        set_layernorm_trainable(m)
    x = inputs("random").to(device)
    y = torch.tensor([0, 1], device=device)
    grads = []
    for m in (stock, fast):
        m.zero_grad(set_to_none=True)
        logits = head(m(x)).view(2, 4, 2).mean(1)
        torch.nn.functional.cross_entropy(logits, y).backward()
        grads.append({n: p.grad.detach().clone() for n, p in m.named_parameters() if p.requires_grad})
    assert grads[0].keys() == grads[1].keys() and len(grads[0]) == 52  # ln_pre + 12 x (ln_1, ln_2) + ln_post = 26 LayerNorms x (weight, bias)
    worst = max(((grads[0][k] - grads[1][k]).norm() / grads[0][k].norm().clamp_min(1e-12)).item() for k in grads[0])
    print(f"\n[{device}] LayerNorm grads worst relative error={worst:.3e}")
    assert worst <= 1e-3
