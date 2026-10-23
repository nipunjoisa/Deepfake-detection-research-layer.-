import numpy as np

from dfd.eval.bootstrap import cluster_bootstrap


def test_cluster_bootstrap_wider_than_naive_for_correlated_clusters():
    rng = np.random.default_rng(0)
    k = 60
    cl = np.repeat(np.arange(k), 10)
    y = np.tile([0, 1], len(cl) // 2)
    hard = rng.normal(0, 1.0, k)[cl]                    # cluster-level detectability of the fakes (correlated within a cluster)
    s = y * (0.8 + hard) + rng.normal(0, 0.5, len(cl))
    r = cluster_bootstrap(y, s, cl, n=300, seed=1)
    naive = cluster_bootstrap(y, s, np.arange(len(cl)), n=300, seed=1)
    w_c = r["auc_ci95"][1] - r["auc_ci95"][0]
    w_n = naive["auc_ci95"][1] - naive["auc_ci95"][0]
    assert r["n_clusters"] == k and r["n_valid"] == 300 and w_c > w_n


def test_deterministic_and_one_class_skipped():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.2, 0.8, 0.9]); c = np.array([0, 0, 1, 1])
    a = cluster_bootstrap(y, s, c, n=50, seed=3)
    assert a == cluster_bootstrap(y, s, c, n=50, seed=3)
    assert a["n_valid"] < 50                             # draws of a single cluster contain one class and are skipped
