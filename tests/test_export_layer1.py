"""Layer 1 export: calibration, OOD scores, model version, and an end-to-end export from a tiny checkpoint."""
import json

import numpy as np
import pytest
import torch

from dfd.export.layer1 import (Layer1Config, MahalanobisOOD, binary_nll, config_hash, energy_score, expected_calibration_error,
                               fit_layer1_export, fit_temperature, model_version, sigmoid)


# ---------------------------------------------------------------- calibration
def _synthetic(n=4000, true_temp=3.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 3.0, n)                                  # logits of an over-confident model
    y = (rng.random(n) < sigmoid(z / true_temp)).astype(float)  # the truth is softer by `true_temp`
    return z, y


def test_temperature_recovers_known_overconfidence():
    z, y = _synthetic()
    r = fit_temperature(z, y)
    assert 2.4 < r["temperature"] < 3.7
    assert r["ece_after"] < r["ece_before"] and r["nll_after"] < r["nll_before"]
    assert r["ece_before"] > 0.1 and r["ece_after"] < 0.05


def test_temperature_leaves_a_calibrated_model_alone():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2.0, 6000)
    y = (rng.random(6000) < sigmoid(z)).astype(float)
    assert 0.85 < fit_temperature(z, y)["temperature"] < 1.2


def test_fit_temperature_rejects_tiny_or_one_class_sets():
    with pytest.raises(ValueError):
        fit_temperature(np.zeros(5), np.array([0, 1, 0, 1, 0.0]))
    with pytest.raises(ValueError):
        fit_temperature(np.random.randn(50), np.ones(50))


def test_ece_basics():
    assert expected_calibration_error([0.99, 0.01, 0.99, 0.01], [1, 0, 1, 0]) == pytest.approx(0.01)
    assert expected_calibration_error([0.99, 0.99, 0.99, 0.99], [1, 0, 1, 0]) == pytest.approx(0.49)
    assert binary_nll([0.0], [1.0]) == pytest.approx(np.log(2))


# ---------------------------------------------------------------- OOD scores
def test_energy_score_is_minus_logsumexp_and_monotone():
    z = np.array([-4.0, 0.0, 2.0])
    assert np.allclose(energy_score(z), -np.log(1 + np.exp(z)))
    assert np.all(np.diff(energy_score(np.linspace(-5, 5, 20))) < 0)      # larger logit -> lower energy


def test_mahalanobis_separates_shifted_data_and_is_zero_at_class_mean():
    rng = np.random.default_rng(0)
    d = 32
    mu = rng.normal(0, 1, (2, d)) * 2
    lab = np.repeat([0, 1], 300)
    fit = mu[lab] + rng.normal(0, 1, (600, d))
    m = MahalanobisOOD.fit(fit, lab)
    seen = mu[rng.integers(0, 2, 300)] + rng.normal(0, 1, (300, d))
    unseen = mu[rng.integers(0, 2, 300)] + rng.normal(0, 1, (300, d)) + 3.0       # shifted domain
    assert m.score(unseen).mean() > 2 * m.score(seen).mean()
    assert m.score(unseen).mean() > m.score(fit).mean()
    assert m.score(mu[:1])[0] < m.score(seen).mean()


# ---------------------------------------------------------------- version
def test_model_version_format_and_sensitivity():
    cfg = {"name": "a", "model": {"peft": "layernorm"}, "data": {"recipe": "r1"}, "optim": {"lr": 1e-3}, "seed": 0, "train": {"batch_clips": 4, "max_steps": 10}}
    v = model_version(cfg, "abc1234+dirty")
    git, ch, rec = v.split("/")
    assert git == "abc1234+dirty" and rec == "r1" and len(ch) == 8
    assert config_hash({**cfg, "name": "b", "train": {"batch_clips": 4, "max_steps": 999}}) == ch            # run bookkeeping ignored
    assert config_hash({**cfg, "model": {"peft": "effort_svd"}}) != ch
    assert model_version(cfg, None).startswith("unknown/")


# ---------------------------------------------------------------- end to end with a tiny checkpoint
def _batches(n, seed, T=2):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, n, 4):
        k = min(4, n - i)
        out.append({"pixels": torch.randn(k, T, 3, 224, 224, generator=g), "label": torch.tensor([float(j % 2) for j in range(i, i + k)]),
                    "sample_id": [f"s{j}" for j in range(i, i + k)], "video_id": [f"v{j}" for j in range(i, i + k)]})
    return out


@pytest.fixture(scope="module")
def tiny_ckpt(tmp_path_factory):
    from dfd.models.classifier import build_classifier

    torch.manual_seed(0)
    cfg = {"model": {"contiguous_attn": True, "pretrained": None, "peft": "layernorm", "grad_checkpointing": False},
           "data": {"recipe": "r1"}, "optim": {"lr": 1e-3}, "seed": 0, "train": {"batch_clips": 4}}
    model, rep = build_classifier(cfg["model"])
    with torch.no_grad():
        model.head.weight.normal_(0, 0.5)                    # a non-zero head so logits vary
        model.head.bias.fill_(0.1)
    blob = {"step": 7, "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, "cfg": cfg, "git": "abc1234",
            "peft": {k: v for k, v in rep.items() if k != "trainable_names"}}
    path = tmp_path_factory.mktemp("ck") / "tiny.pt"
    torch.save(blob, path)
    return path


def test_export_end_to_end_mahalanobis_and_energy(tiny_ckpt, tmp_path):
    torch.manual_seed(0)                                     # random-init frozen weights are not in the checkpoint: same seed, same build
    cfg = Layer1Config(device="cpu", min_calibration_videos=8)
    calib, val, test = _batches(12, 1), _batches(12, 2), _batches(8, 3)
    ex = fit_layer1_export(tiny_ckpt, calib, val, cfg)
    assert ex.version.startswith("abc1234/") and ex.version.endswith("/r1")
    assert ex.temperature > 0 and {"ece_before", "ece_after", "temperature", "n"} <= set(ex.calibration) and ex.calibration["n"] == 12
    rows = ex.export(test)
    assert len(rows) == 8
    r = rows[0]
    assert r["embedding"].shape == (512,) and r["decision"] in ("real", "fake") and 0.5 <= r["confidence"] <= 1.0
    assert (r["decision"] == "fake") == (r["p_fake"] >= 0.5) and r["ood_method"] == "mahalanobis" and r["model_version"] == ex.version
    assert abs(r["p_fake"] - 1 / (1 + np.exp(-r["logit"] / ex.temperature))) < 1e-6
    assert all(np.isfinite(x["ood_score"]) and x["ood_score"] >= 0 for x in rows)
    # logits and embeddings agree with the model's own forward (same arithmetic as training)
    from dfd.export.layer1 import embed_and_logit
    b = test[0]
    with torch.no_grad():
        ref = ex.model(b["pixels"].to(ex.device)).cpu().numpy()
    _, lg = embed_and_logit(ex.model, b["pixels"], ex.device)
    assert np.allclose(ref, lg, atol=1e-5)
    # saved state is plain JSON and carries the temperature
    ex.save(tmp_path / "state.json")
    st = json.loads((tmp_path / "state.json").read_text())
    assert st["temperature"] == ex.temperature and st["model_version"] == ex.version and len(st["ood"]["means"]) == 2
    # energy variant needs no OOD-fit set
    ex2 = fit_layer1_export(tiny_ckpt, calib, None, Layer1Config(device="cpu", min_calibration_videos=8, ood_method="energy"))
    rows2 = ex2.export(test)
    assert rows2[0]["ood_method"] == "energy" and np.isclose(rows2[0]["ood_score"], energy_score(rows2[0]["logit"]))
    with pytest.raises(ValueError):
        fit_layer1_export(tiny_ckpt, calib, None, Layer1Config(device="cpu", min_calibration_videos=8))      # mahalanobis needs ood_fit
    with pytest.raises(ValueError):
        fit_layer1_export(tiny_ckpt, calib, val, Layer1Config(device="cpu", ood_method="nope"))
