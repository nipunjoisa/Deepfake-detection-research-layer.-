"""dfd.export.fit: equal-weight pooled fitting of temperature, 95%-real-TPR threshold and Mahalanobis statistics."""
import json
from pathlib import Path

import numpy as np
import pytest

from dfd.export.fit import (DatasetEmb, WeightedMahalanobis, dataset_weights, fit_from_arrays, shrunk_covariance, threshold_at_real_tpr,
                            weighted_ece, weighted_quantile)

SMOKE_CKPT = Path("C:/dfd-data/r2_subset/runs/m25_smoke20/best.pt")
SLICE_EMB = Path("C:/dfd-data/scratch/m20/slice_frozen_embeddings.npz")
SLICE_MAN = Path("C:/dfd-data/manifests/local_v1_slice.parquet")


def sig(x):
    return 1 / (1 + np.exp(-x))


def make(name, n, scale, soft, seed, d=16, shift=0.0):
    """Logits z ~ N(0, scale); labels ~ Bernoulli(sigmoid(z / soft)) (soft > 1: the model is over-confident); embeddings carry the label."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, scale, n)
    y = (rng.random(n) < sig(z / soft)).astype(float)
    mu = rng.normal(0, 1, (2, d))
    emb = mu[y.astype(int)] + rng.normal(0, 1, (n, d)) + shift
    return DatasetEmb(name, emb, z, y, [f"{name}:{i}" for i in range(n)])


def test_equal_weight_per_dataset():
    ds = [make("a", 4000, 2, 1, 0), make("b", 400, 2, 3, 1), make("c", 100, 2, 1, 2)]
    ws = dataset_weights(ds)
    assert [round(float(w.sum()), 10) for w in ws] == [round(1 / 3, 10)] * 3
    assert np.isclose(sum(w.sum() for w in ws), 1.0)


def test_temperature_threshold_and_report():
    ds = [make("big_calibrated", 4000, 2, 1, 0), make("small_overconfident", 400, 2, 3, 1)]
    fit = fit_from_arrays(ds)
    from scipy.optimize import minimize_scalar
    z, y = np.concatenate([d.logit for d in ds]), np.concatenate([d.label for d in ds])
    unweighted = float(np.exp(minimize_scalar(lambda lt: float(np.mean(np.logaddexp(0, z / np.exp(lt)) - y * z / np.exp(lt))), bounds=(-3, 4), method="bounded").x))
    assert unweighted < 1.5 and fit["temperature"] > unweighted + 0.3          # the small dataset is not drowned by the large one
    w = np.concatenate(dataset_weights(ds))
    real = y < 0.5
    frac = w[real][z[real] <= fit["threshold_logit"]].sum() / w[real].sum()
    assert 0.95 <= frac < 0.955
    r = fit["report"]
    assert set(r) == {"big_calibrated", "small_overconfident", "pooled (equal weight per dataset)"}
    assert r["small_overconfident"]["ece_after"] < r["small_overconfident"]["ece_before"]
    assert abs(r["pooled (equal weight per dataset)"]["fpr_real_after"] - 0.05) < 0.006      # pooled weighted FPR at the 95%-TPR threshold
    for k in ("ece_before", "ece_after", "fpr_real_before", "fpr_real_after", "tpr_fake_after", "n", "n_real"):
        assert k in r["big_calibrated"]
    assert [d["n"] for d in fit["datasets"]] == [4000, 400] and all(len(d["ids_sha256"]) == 64 for d in fit["datasets"])


def test_weighted_quantile_and_threshold_basic():
    x = np.arange(1.0, 11.0)
    w = np.ones(10)
    assert weighted_quantile(x, w, 0.95) == 10.0 and weighted_quantile(x, w, 0.5) == 5.0
    assert threshold_at_real_tpr(np.r_[x, 100.0], np.r_[np.zeros(10), 1.0], np.ones(11), 0.9) == 9.0
    assert weighted_ece([0.99, 0.01], [1, 0], [1, 1]) == pytest.approx(0.01)


def test_shrinkage_matches_sklearn_for_equal_weights():
    from sklearn.covariance import LedoitWolf
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (120, 40)) @ rng.normal(0, 1, (40, 40))
    x -= x.mean(0)
    cov, alpha = shrunk_covariance(x, np.full(120, 1 / 120))
    lw = LedoitWolf(assume_centered=True).fit(x)
    assert alpha == pytest.approx(lw.shrinkage_, rel=0.02)
    assert np.linalg.norm(cov - lw.covariance_) / np.linalg.norm(lw.covariance_) < 0.01


def test_mahalanobis_unseen_exceeds_fit_in_512_dims():
    rng = np.random.default_rng(1)
    d, n = 512, 600                                               # n barely above d: needs the shrinkage
    mu = rng.normal(0, 1, (2, d))
    lab = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    fit = mu[lab.astype(int)] + rng.normal(0, 1, (n, d))
    m = WeightedMahalanobis.fit(fit, lab, np.full(n, 1 / n))
    assert 0 < m.shrinkage < 1
    seen = mu[rng.integers(0, 2, 300)] + rng.normal(0, 1, (300, d))
    unseen = mu[rng.integers(0, 2, 300)] + rng.normal(0, 1, (300, d)) + 0.5
    assert np.median(m.score(unseen)) > np.median(m.score(seen)) > np.median(m.score(fit))   # held-out seen > in-sample: over-fit is real
    assert (m.score(unseen) > np.quantile(m.score(seen), 0.95)).mean() > 0.9


def test_energy_method_and_errors():
    ds = [make("a", 500, 2, 1, 0), make("b", 500, 2, 1, 1)]
    f = fit_from_arrays(ds, ood_method="energy")
    assert f["ood"]["method"] == "energy" and "means" not in f["ood"]
    with pytest.raises(ValueError):
        fit_from_arrays(ds, ood_method="nope")
    with pytest.raises(ValueError):
        fit_from_arrays([DatasetEmb("one_class", np.zeros((5, 4)), np.zeros(5), np.zeros(5), list("abcde"))])


@pytest.mark.skipif(not (SLICE_EMB.exists() and SLICE_MAN.exists()), reason="stand-in slice embeddings not available")
def test_stand_in_slice_two_datasets():
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    df = pd.read_parquet(SLICE_MAN)
    df = df[df.pixel_path.notna()].reset_index(drop=True)
    emb = np.load(SLICE_EMB, allow_pickle=True)["emb"]
    assert len(emb) == len(df)
    y = (df.label == "fake").to_numpy().astype(float)
    grp = df.sample_id.str.split("/").str[0]
    cdf, ff = grp.str.startswith("localv1:cdf").to_numpy(), grp.str.startswith("localv1:ff").to_numpy()
    tr = (df.split == "train").to_numpy()
    head = LogisticRegression(C=100.0, max_iter=5000).fit(emb[tr & (cdf | ff)], y[tr & (cdf | ff)])
    logit = emb @ head.coef_[0] + head.intercept_[0]
    va = (df.split == "val").to_numpy()
    ds = [DatasetEmb(n, emb[m & va], logit[m & va], y[m & va], df.sample_id[m & va].tolist()) for n, m in (("celebdf", cdf), ("ffpp", ff))]
    fit = fit_from_arrays(ds)
    r = fit["report"]
    assert fit["temperature"] > 1.5                                # an over-fitted linear probe on 512-d is over-confident
    assert r["pooled (equal weight per dataset)"]["ece_after"] < r["pooled (equal weight per dataset)"]["ece_before"]
    assert r["celebdf"]["n"] > 150 and r["ffpp"]["n"] > 25            # the slice has few FF++ validation videos (equal weight per dataset matters here)
    assert abs(r["pooled (equal weight per dataset)"]["fpr_real_after"] - 0.05) < 0.01


@pytest.mark.skipif(not (SMOKE_CKPT.exists() and SLICE_MAN.exists()), reason="smoke checkpoint or slice not available")
def test_fit_sidecar_end_to_end_with_smoke_checkpoint(tmp_path):
    from dfd.export.fit import main
    out = tmp_path / "side.json"
    main(["--checkpoint", str(SMOKE_CKPT), "--recipe", "r1", "--device", "cpu", "--out", str(out),
          "--dataset", "name=celebdf,manifest=manifests/local_v1_slice.parquet,split=val,prefix=localv1:cdf,max=24",
          "--dataset", "name=ffpp,manifest=manifests/local_v1_slice.parquet,split=val,prefix=localv1:ff,max=24"])
    s = json.loads(out.read_text())
    assert s["schema"] == "layer1.sidecar/1" and len(s["checkpoint_sha256"]) == 64 and s["temperature"] > 0
    assert len(s["ood"]["means"]) == 2 and len(s["ood"]["precision"]) == 512 and s["ood"]["p95_val"] > 0
    assert [d["name"] for d in s["datasets"]] == ["celebdf", "ffpp"] and all(d["n"] == 24 for d in s["datasets"])


@pytest.mark.skipif(not SMOKE_CKPT.exists(), reason="smoke checkpoint not available")
def test_sidecar_records_provenance(tmp_path):
    from dfd.export.fit import fit_sidecar
    rng = np.random.default_rng(0)
    y = (rng.random(100) < 0.5).astype(float)
    side = fit_sidecar(SMOKE_CKPT, [DatasetEmb("a", rng.normal(0, 1, (100, 512)), rng.normal(0, 1, 100) + y, y, [str(i) for i in range(100)])], recipe="r2", out=tmp_path / "s.json")
    p = json.loads((tmp_path / "s.json").read_text())["provenance"]
    assert side["provenance"] == p and p["torch"] and p["av"] and p["open_clip"] and "ffmpeg" in p and "libx264" in p
