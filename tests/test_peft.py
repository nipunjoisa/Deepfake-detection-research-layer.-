import copy

import pytest
import torch
import torch.nn as nn

from dfd.models.classifier import VideoClassifier, build_classifier
from dfd.models.peft import PEFT_MODES, apply_peft


@pytest.fixture(scope="module")
def built():
    model, rep = build_classifier({"pretrained": None})        # random init: no weight download in the unit tests
    return model, rep


def test_trainable_params_are_exactly_layernorm_plus_head(built):
    model, rep = built
    expect = {f"backbone.{n}.{k}" for n, m in model.backbone.named_modules() if isinstance(m, nn.LayerNorm) for k in ("weight", "bias")}
    expect |= {"head.weight", "head.bias"}
    got = {n for n, p in model.named_parameters() if p.requires_grad}
    assert got == set(rep["trainable_names"]) == expect
    assert rep["layernorm_trainable"] == 39_936 and rep["head_trainable"] == 513 and rep["other_trainable"] == 0
    assert rep["trainable"] == 40_449 and rep["total"] == 86_192_640 + 513
    assert len(got) == 26 * 2 + 2                               # ln_pre + 12 x (ln_1, ln_2) + ln_post, weight and bias, + head


def test_frozen_params_unchanged_after_one_optimizer_step(built):
    model, _ = built
    model = copy.deepcopy(model).train()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.1)
    x = torch.randn(1, 8, 3, 224, 224)
    loss = nn.functional.binary_cross_entropy_with_logits(model(x), torch.tensor([1.0]))
    assert loss.item() == pytest.approx(0.6931, abs=1e-3)       # zero-initialised head: ln 2
    loss.backward()
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert changed and changed <= trainable                     # nothing frozen moved
    assert "head.weight" in changed and any(n.startswith("backbone.ln_post") for n in changed)


def test_forward_shape_and_mean_pooling(built):
    model, _ = built
    model = copy.deepcopy(model).eval()
    with torch.no_grad():
        model.head.weight.normal_(); model.head.bias.fill_(0.5)
        x = torch.randn(2, 8, 3, 224, 224)
        out = model(x)
        per_frame = model.head(model.backbone(x.flatten(0, 1))).view(2, 8)
    assert out.shape == (2,) and torch.allclose(out, per_frame.mean(1), atol=1e-5)


def test_stub_modes_raise_not_implemented(built):
    model, _ = built
    for mode in ("effort_svd", "devfd"):
        with pytest.raises(NotImplementedError):
            apply_peft(model, model.backbone, model.head, mode=mode)
    with pytest.raises(ValueError):
        apply_peft(model, model.backbone, model.head, mode="full")
    assert set(PEFT_MODES) == {"layernorm", "effort_svd", "devfd"}
