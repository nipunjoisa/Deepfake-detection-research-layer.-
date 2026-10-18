"""Sampler: index rule, ordering/timestamps, stretch resize, determinism, backend agreement, lossless codecs."""
import subprocess

import numpy as np
import pytest

from dfd.data.sampler import decode_pixels, encode_pixels, probe, sample_video, uniform_indices


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """3 s, 25 fps, 320x180 (16:9) H.264 test pattern with a frame counter burned in."""
    p = tmp_path_factory.mktemp("v") / "t.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=25:duration=3",
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", "-g", "50", str(p)], check=True)
    return p


def test_uniform_indices():
    assert uniform_indices(16).tolist() == [0, 2, 4, 6, 8, 10, 12, 15]
    assert uniform_indices(8).tolist() == list(range(8))
    assert uniform_indices(3).tolist() == [0, 0, 0, 0, 1, 1, 1, 2]        # < 8 frames: indices repeat (non-decreasing, not strictly increasing)
    with pytest.raises(ValueError):
        uniform_indices(0)


def test_probe(clip):
    m = probe(clip)
    assert (m["width"], m["height"], m["codec"], m["frame_rate"], m["nb_packets"]) == (320, 180, "h264", 25.0, 75)


@pytest.mark.parametrize("backend", ["pyav", "ffmpeg"])
def test_sample(clip, backend):
    r = sample_video(clip, backend)
    assert r["pixels"].shape == (8, 224, 224, 3) and r["pixels"].dtype == np.uint8
    assert r["frame_indices"] == np.linspace(0, 74, 8, dtype=int).tolist()
    ts = r["frame_timestamps"]
    assert all(a < b for a, b in zip(ts, ts[1:]))
    assert ts == pytest.approx([i / 25 for i in r["frame_indices"]], abs=1e-6)   # constant 25 fps
    assert r["n_decoded"] == 75


def test_backends_identical_and_deterministic(clip):
    a, b, c = sample_video(clip, "pyav"), sample_video(clip, "pyav"), sample_video(clip, "ffmpeg")
    assert np.array_equal(a["pixels"], b["pixels"])
    assert np.array_equal(a["pixels"], c["pixels"])


def test_stretch_not_crop(tmp_path):
    """A 2:1 frame with a red left border column band must keep the band at the left edge after stretch."""
    p = tmp_path / "band.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:size=448x224:rate=10:duration=1",
                    "-vf", "drawbox=x=0:y=0:w=56:h=224:color=red:t=fill", "-pix_fmt", "yuv444p", "-c:v", "libx264", "-qp", "0", str(p)], check=True)
    px = sample_video(p)["pixels"][0].astype(int)
    assert px[112, 5, 0] > 200 and px[112, 5, 2] < 60          # left edge still red (a centre crop would lose it)
    assert px[112, 200, 2] > 200                               # right side blue
    assert 25 <= np.argmax(px[112, :, 2] > 128) <= 31          # band 56/448 of width -> ~28 px of 224


@pytest.mark.parametrize("codec", ["raw", "deflate", "png"])
def test_codecs_lossless(codec):
    x = np.random.default_rng(0).integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
    assert np.array_equal(decode_pixels(encode_pixels(x, codec), codec), x)
