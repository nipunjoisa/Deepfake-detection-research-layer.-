import numpy as np

from dfd.eval.paired import paired_bootstrap


def _data(k=80, per=6, seed=0, gap=0.5):
    rng = np.random.default_rng(seed)
    cl = np.repeat(np.arange(k), per)
    y = np.tile([0, 1], len(cl) // 2)
    shared = rng.normal(0, 1, k)[cl]                      # clip difficulty shared by both models
    a = y * (1.0 + gap) + shared + rng.normal(0, 0.7, len(cl))
    b = y * 1.0 + shared + rng.normal(0, 0.7, len(cl))
    return y, a, b, cl


def test_better_model_has_positive_delta_and_stable_sign():
    y, a, b, cl = _data(gap=1.0)
    r = paired_bootstrap(y, a, b, cl, n=300, seed=1)
    assert r["delta"] > 0 and r["delta_ci95"][0] > 0 and r["sign_flip_frac"] < 0.02 and r["n_clusters"] == 80


def test_identical_models_delta_zero_and_ci_straddles_zero():
    y, a, _, cl = _data()
    r = paired_bootstrap(y, a, a.copy(), cl, n=100, seed=1)
    assert r["delta"] == 0 and r["delta_ci95"] == [0.0, 0.0]


def test_noise_level_difference_is_not_significant():
    y, a, b, cl = _data(k=12, per=4, gap=0.0, seed=3)           # small sample: a chance difference is not distinguishable from zero
    r = paired_bootstrap(y, a, b, cl, n=400, seed=2)
    assert abs(r["delta"]) < 0.1 and r["delta_ci95"][0] < 0 < r["delta_ci95"][1] and r["sign_flip_frac"] > 0.05


def test_deterministic_antisymmetric_and_length_check():
    y, a, b, cl = _data()
    r1, r2 = paired_bootstrap(y, a, b, cl, n=80, seed=5), paired_bootstrap(y, a, b, cl, n=80, seed=5)
    assert r1 == r2
    rev = paired_bootstrap(y, b, a, cl, n=80, seed=5)
    assert abs(rev["delta"] + r1["delta"]) < 1e-12 and abs(rev["delta_ci95"][0] + r1["delta_ci95"][1]) < 1e-12
    try:
        paired_bootstrap(y[:-1], a, b, cl)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_pairing_beats_independent_bootstrap_when_difficulty_is_shared():
    y, a, b, cl = _data(gap=0.3, seed=4)
    r = paired_bootstrap(y, a, b, cl, n=300, seed=1)
    from dfd.eval.bootstrap import cluster_bootstrap
    wa = cluster_bootstrap(y, a, cl, n=300, seed=1)["auc_ci95"]
    assert (r["delta_ci95"][1] - r["delta_ci95"][0]) < 2 * (wa[1] - wa[0])
