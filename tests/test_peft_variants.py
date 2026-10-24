"""Effort/SVD and DevFD PEFT variants: equivalence at initialisation, exact trainable sets, regularisers, routing."""
import copy

import pytest
import torch
import torch.nn.functional as F

from dfd.models.classifier import VideoClassifier, build_classifier
from dfd.models.clip_backbone import build_visual
from dfd.models.peft import PEFT_MODES, apply_peft
from dfd.models.peft.devfd import DevFDLinear
from dfd.models.peft.effort_svd import EffortMHA, SVDResidualLinear

TOL = 1e-5


@pytest.fixture(scope="module")
def visual0():
    torch.manual_seed(0)
    return build_visual(pretrained=None).eval()          # random init: no download in the unit tests


def _clf(visual0, mode, **kw):
    bb = copy.deepcopy(visual0)
    m = VideoClassifier(bb)
    rep = apply_peft(m, bb, m.head, mode=mode, **kw)
    return m.eval(), rep


@pytest.fixture(scope="module")
def x_img():
    torch.manual_seed(1)
    return torch.randn(3, 3, 224, 224)


def test_modes_registered():
    assert set(PEFT_MODES) == {"layernorm", "effort_svd", "devfd"}


# ---------------------------------------------------------------- Effort / SVD
def test_effort_output_equals_unmodified_at_init(visual0, x_img):
    m, _ = _clf(visual0, "effort_svd")
    with torch.no_grad():
        ref, out = visual0(x_img), m.backbone(x_img)
    assert (ref - out).abs().max().item() < TOL, (ref - out).abs().max().item()


def test_effort_output_equals_unmodified_pretrained_weights():
    try:
        v = build_visual(pretrained="openai").eval()
    except Exception as e:                                   # offline machine without the cached weights
        pytest.skip(f"pretrained weights unavailable: {e}")
    m = VideoClassifier(copy.deepcopy(v))
    apply_peft(m, m.backbone, m.head, mode="effort_svd")
    torch.manual_seed(2)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert (v(x) - m.backbone(x)).abs().max().item() < TOL


def test_effort_trainable_set_and_counts(visual0):
    m, rep = _clf(visual0, "effort_svd")
    got = {n for n, p in m.named_parameters() if p.requires_grad}
    expect = {f"backbone.transformer.resblocks.{i}.attn.{p}.{f}"
              for i in range(12) for p in ("q_proj", "k_proj", "v_proj", "out_proj") for f in ("U_residual", "S_residual", "V_residual")}
    expect |= {"head.weight", "head.bias"}
    assert got == expect == set(rep["trainable_names"])
    assert rep["residual_trainable"] == 12 * 4 * (768 + 768 + 1) == 73_776
    assert rep["head_trainable"] == 513 and rep["trainable"] == 74_289 and rep["other_trainable"] == 0
    assert rep["n_adapted_matrices"] == 48 and rep["rank_main"] == 767 and rep["residual_rank"] == 1
    assert rep["total"] > rep["trainable"] + 80_000_000


def test_effort_main_plus_residual_is_original_weight():
    torch.manual_seed(0)
    w, b = torch.randn(64, 64), torch.randn(64)
    for k in (1, 3):
        lin = SVDResidualLinear(w, b, residual_rank=k)
        assert (lin.effective_weight() - w).abs().max() < 1e-6
        # the frozen part has rank n - k and the residual is the smallest-singular-value part
        s_all = torch.linalg.svdvals(w.double())
        assert torch.allclose(lin.S_residual.double(), s_all[-k:], atol=1e-5)
        assert torch.linalg.matrix_rank(lin.weight_main.double(), atol=1e-4).item() == 64 - k


def test_effort_frozen_parameters_do_not_move(visual0, x_img):
    m, _ = _clf(visual0, "effort_svd")
    m.train()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
    loss = F.binary_cross_entropy_with_logits(m(x_img.unsqueeze(0)), torch.tensor([1.0]))
    assert loss.item() == pytest.approx(0.6931, abs=1e-3)
    loss.backward()
    assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
    # at init the head is zero, so only the head gets a gradient on step 1; take a second step to move the residual factors
    opt.step()
    opt.zero_grad()
    F.binary_cross_entropy_with_logits(m(x_img.unsqueeze(0)), torch.tensor([1.0])).backward()
    opt.step()
    changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert changed and changed <= trainable
    assert any("U_residual" in n or "S_residual" in n or "V_residual" in n for n in changed)


def test_effort_regularisers(visual0):
    m, rep = _clf(visual0, "effort_svd", lam_orth=1.0, lam_ksv=1.0)
    assert rep["lam_orth"] == 1.0 and m.peft_aux_loss is not None
    mats = [mod for mod in m.modules() if isinstance(mod, SVDResidualLinear)]
    assert len(mats) == 48
    assert m.peft_aux_loss(None).item() < 1e-2                               # orthogonal and norm-preserving at init
    with torch.no_grad():
        mats[0].S_residual.add_(1.0)
        mats[1].U_residual.add_(0.05 * torch.randn_like(mats[1].U_residual))
    assert mats[0].keep_sv_loss().item() > 1e-2 and mats[1].orthogonal_loss().item() > 1e-3
    loss = m.peft_aux_loss(None)
    loss.backward()
    assert mats[0].S_residual.grad is not None and mats[2].weight_main.grad is None
    m_off, _ = _clf(visual0, "effort_svd")
    assert m_off.peft_aux_loss is None                                       # default lambdas are 0: official code trains with CE only


def test_effort_attention_matches_contiguous(visual0):
    torch.manual_seed(3)
    attn0 = visual0.transformer.resblocks[0].attn
    eff = EffortMHA(attn0)
    x = torch.randn(2, 197, 768)
    with torch.no_grad():
        assert (attn0(x, x, x)[0] - eff(x, x, x)[0]).abs().max() < TOL


# ---------------------------------------------------------------- DevFD
def test_devfd_output_equals_unmodified_at_init(visual0, x_img):
    m, _ = _clf(visual0, "devfd")
    with torch.no_grad():
        assert (visual0(x_img) - m.backbone(x_img)).abs().max().item() < TOL


def test_devfd_trainable_set_and_counts(visual0):
    m, rep = _clf(visual0, "devfd")                                          # n_fake=1 (2 experts), rank 8
    got = {n for n, p in m.named_parameters() if p.requires_grad}
    expect = {f"backbone.transformer.resblocks.{i}.mlp.{l}.{f}" for i in range(12) for l in ("c_fc", "c_proj") for f in ("A", "B")}
    expect |= {"head.weight", "head.bias"}
    assert got == expect == set(rep["trainable_names"])
    assert rep["lora_trainable"] == 12 * 2 * 2 * (8 * 768 + 3072 * 8) == 1_474_560
    assert rep["trainable"] == 1_475_073 and rep["other_trainable"] == 0 and rep["adapted_linears"] == 24
    _, rep3 = _clf(visual0, "devfd", n_fake=2, rank=4)
    assert rep3["lora_trainable"] == 12 * 2 * 3 * (4 * 768 + 3072 * 4)


def test_devfd_efficient_forward_matches_naive_reference():
    torch.manual_seed(4)
    base = torch.nn.Linear(16, 24)
    lin = DevFDLinear(base, n_fake=2, rank=3).train()
    with torch.no_grad():
        lin.B.normal_(0, 0.5)
    x = torch.randn(5, 7, 16)
    out = lin(x)
    o = torch.stack([(x @ lin.A[k].T) @ lin.B[k].T for k in range(3)], dim=-2)          # (5, 7, E, 24)
    omega = o.norm(dim=-1)
    w = 3 * torch.softmax(omega, dim=-1)
    ref = base(x) + (w.unsqueeze(-1) * o).sum(-2)
    assert (out - ref).abs().max() < 1e-5
    resp = lin.response_matrix()
    assert resp.shape == (3, 5) and torch.allclose(resp.sum(0), torch.ones(5), atol=1e-5)


def test_devfd_aux_losses_and_gradients(visual0):
    m, rep = _clf(visual0, "devfd", n_fake=2, rank=4)
    m.train()
    lins = [mod for mod in m.modules() if isinstance(mod, DevFDLinear)]
    with torch.no_grad():
        for l in lins:
            l.B.normal_(0, 0.02)
    torch.manual_seed(5)
    x = torch.randn(2, 2, 3, 224, 224)                                          # 2 clips x 2 frames
    y = torch.tensor([0.0, 1.0])
    logits = m(x)
    ls = m.devfd_losses(y)
    assert ls["orth"].item() > 0 and ls["llb"].item() > 0 and torch.isfinite(ls["llb"])
    (F.binary_cross_entropy_with_logits(logits, y) + m.peft_aux_loss(y)).backward()
    assert lins[0].A.grad is not None and lins[0].base.weight.grad is None
    # developmental mode: Fake-LoRA 1 is frozen (no gradient on its slice), Real-LoRA and Fake-LoRA 2 train
    m.zero_grad()
    m.devfd_set_active_fake(2)
    (F.binary_cross_entropy_with_logits(m(x), y) + m.peft_aux_loss(y)).backward()
    g = lins[0].B.grad
    assert g[1].abs().max() == 0 and g[0].abs().max() > 0 and g[2].abs().max() > 0


def test_devfd_orth_loss_zero_without_earlier_fake_expert(visual0):
    m, _ = _clf(visual0, "devfd")                                               # n_fake = 1
    m.train()
    with torch.no_grad():
        m(torch.randn(2, 1, 3, 224, 224))
    assert m.devfd_losses(torch.tensor([0.0, 1.0]))["orth"].item() == 0.0


def test_build_classifier_passes_peft_kwargs():
    model, rep = build_classifier({"pretrained": None, "peft": "effort_svd", "peft_kwargs": {"residual_rank": 2}})
    assert rep["residual_trainable"] == 48 * (2 * (768 + 768) + 2) == 147_552
    assert rep["residual_rank"] == 2 and rep["rank_main"] == 766


def test_devfd_blocks_option_for_capacity_matching(visual0, x_img):
    m, rep = _clf(visual0, "devfd", rank=1, blocks=[7, 8, 9, 10, 11])
    assert rep["lora_trainable"] == 5 * 2 * 2 * 1 * (768 + 3072) == 76_800 and rep["trainable"] == 77_313 and rep["adapted_linears"] == 10
    got = {n for n, p in m.named_parameters() if p.requires_grad}
    assert all(any(f"resblocks.{i}." in n for i in range(7, 12)) for n in got if "mlp" in n)
    with torch.no_grad():
        assert (visual0(x_img) - m.backbone(x_img)).abs().max().item() < TOL
