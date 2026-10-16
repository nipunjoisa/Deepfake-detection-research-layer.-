import numpy as np

from dfd.data.degrade import DegradeConfig, degrade_clip, make_seed, sample_params


def _clip(seed: int = 0, t: int = 3, size: int = 64) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (t, size, size, 3), dtype=np.uint8)


def test_same_seed_same_output():
    clip = _clip()
    a, pa = degrade_clip(clip, seed=123, cfg=DegradeConfig.always())
    b, pb = degrade_clip(clip, seed=123, cfg=DegradeConfig.always())
    assert np.array_equal(a, b)
    assert pa == pb


def test_different_seed_differs():
    clip = _clip()
    a, _ = degrade_clip(clip, seed=1, cfg=DegradeConfig.always())
    b, _ = degrade_clip(clip, seed=2, cfg=DegradeConfig.always())
    assert not np.array_equal(a, b)


def test_params_depend_only_on_seed_and_ranges_hold():
    cfg = DegradeConfig.always()
    for seed in range(50):
        p = sample_params(seed, cfg)
        assert p == sample_params(seed, cfg)
        assert 0.1 <= p["blur_sigma"] <= 3.0
        assert 0.25 <= p["resize_scale"] <= 0.9
        assert 1.0 <= p["noise_sigma"] <= 25.0
        assert 30 <= p["jpeg_quality"] <= 95


def test_input_not_modified_and_shape_dtype_kept():
    clip = _clip()
    before = clip.copy()
    out, _ = degrade_clip(clip, seed=7, cfg=DegradeConfig.always())
    assert np.array_equal(clip, before)
    assert out.shape == clip.shape and out.dtype == np.uint8


def test_make_seed_varies_with_epoch_and_index():
    assert make_seed(0, 0, 5) == make_seed(0, 0, 5)
    assert make_seed(0, 0, 5) != make_seed(0, 1, 5)
    assert make_seed(0, 0, 5) != make_seed(0, 0, 6)
