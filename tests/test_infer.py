"""dfd.infer: recipe equivalence with the stored pixel masters, schema, determinism, CPU/GPU agreement, CLI, error handling."""
import copy
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dfd.data.sampler import decode_pixels, probe
from dfd.export.fit import DatasetEmb, fit_sidecar
from dfd.infer.__main__ import main as cli_main
from dfd.infer.predict import Predictor
from dfd.infer.schema import SchemaError, validate_document, validate_result
from dfd.infer.video import load_pixels, n2_reencode, psnr

SMOKE_CKPT = Path("C:/dfd-data/r2_subset/runs/m25_smoke20/best.pt")
R2_MAN = Path("C:/dfd-data/r2_subset/manifests/n2_lan.parquet")
R2_ROOT = Path("C:/dfd-data/r2_subset")
V1 = Path("C:/Users/nipun/Desktop/Nipun/projects/Deepfake detection project")
SLICE_MAN = Path("C:/dfd-data/manifests/local_v1_slice.parquet")
SLICE_ROOT = Path("C:/dfd-data")

needs_ckpt = pytest.mark.skipif(not SMOKE_CKPT.exists(), reason="smoke checkpoint not available")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")


def make_video(path: Path, w, h, fps, secs):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate={fps}", "-t", str(secs), "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    d = tmp_path_factory.mktemp("vids")
    return [make_video(d / "land.mp4", 320, 240, 30, 2), make_video(d / "portrait.mp4", 240, 320, 25, 3), make_video(d / "odd.mp4", 322, 242, 24, 2)]


@pytest.fixture(scope="module")
def sidecar(tmp_path_factory):
    """A real sidecar for the smoke checkpoint, fitted by dfd.export.fit on synthetic embeddings (the logits are random: only the plumbing is tested)."""
    rng = np.random.default_rng(0)
    ds = []
    for name, n in (("setA", 300), ("setB", 100)):
        y = (rng.random(n) < 0.5).astype(float)
        ds.append(DatasetEmb(name, rng.normal(0, 1, (n, 512)) + y[:, None] * 0.3, rng.normal(0, 1, n) + y, y, [f"{name}:{i}" for i in range(n)]))
    p = tmp_path_factory.mktemp("side") / "smoke.layer1.json"
    fit_sidecar(SMOKE_CKPT, ds, recipe="r2", out=p)
    return p


@pytest.fixture(scope="module")
def predictor(sidecar):
    return Predictor(SMOKE_CKPT, "auto", "r2", sidecar)


def strip(r):
    r = copy.deepcopy(r)
    r.pop("timing_s", None)
    return r


# ------------------------------------------------------------------ recipe / frames
@needs_ffmpeg
def test_n2_reencode_geometry(videos, tmp_path):
    for v, (w, h) in zip(videos, [(320, 240), (240, 320), (322, 242)]):
        out = tmp_path / f"{v.stem}_n2.mp4"
        n2_reencode(v, out)
        m = probe(out)
        assert min(m["width"], m["height"]) == 256 and m["width"] % 2 == 0 and m["height"] % 2 == 0
        assert abs(m["width"] / m["height"] - w / h) < 0.01                   # aspect kept
        assert m["codec"] == "h264" and m["pix_fmt"] == "yuv420p" and abs(m["frame_rate"] - 24) < 0.01


@needs_ffmpeg
def test_load_pixels_shapes_and_r1_vs_r2(videos):
    a = load_pixels(videos[0], "r2")
    b = load_pixels(videos[0], "r1")
    assert a["pixels"].shape == b["pixels"].shape == (8, 224, 224, 3) and a["pixels"].dtype == np.uint8
    assert all(x < y for x, y in zip(a["frame_timestamps"], a["frame_timestamps"][1:]))
    assert a["timing_s"]["reencode"] > 0 and b["timing_s"]["reencode"] == 0
    assert psnr(a["pixels"], b["pixels"]) > 20                              # same content, different encode


def _stored_master(root: Path, rel: str) -> np.ndarray:
    return decode_pixels((root / rel).read_bytes(), "png")


@needs_ckpt
@pytest.mark.skipif(not (R2_MAN.exists() and V1.exists()), reason="FF++ originals or the r2 package not available")
def test_equivalence_r2_ffpp_originals_vs_mac_master_cross_build(predictor):
    """The Mac-built master comes from another ffmpeg/x264 build: pixels differ at the quantisation level (m34: PSNR 38.1-42.1 dB, reported,
    NOT a gate). Gate (m37): same frame indices, embedding cosine >= 0.995 and logit shift <= 0.05 (measured: >= 0.998 and <= 0.027)."""
    from dfd.infer.equiv import compare, passes
    m = pd.read_parquet(R2_MAN)
    f = m[m.source_dataset == "ffpp"].set_index("member_path")
    reports = []
    for vid in ("071", "008", "033", "035", "101"):
        rel = f"original_sequences/youtube/c23/videos/{vid}.mp4"
        src = V1 / "data" / rel
        if rel not in f.index or not src.exists():
            continue
        v = load_pixels(src, "r2")
        master = _stored_master(R2_ROOT, f.loc[rel, "pixel_path"])
        assert v["frame_indices"] == [int(i) for i in f.loc[rel, "frame_indices"]] and v["n_decoded"] == int(f.loc[rel, "n_frames_decoded"])
        r = compare(v["pixels"], master, predictor)
        assert r["psnr_db"] > 30                                   # reported, loose sanity only
        assert passes(r, same_build=False), r
        reports.append(r)
    assert len(reports) == 5, f"only {len(reports)} videos had both source and stored master"


@needs_ffmpeg
def test_same_machine_master_is_bitwise_identical(videos, tmp_path):
    """A pixel master built on THIS machine (independent code path: ffmpeg re-encode + sample_video + PNG round trip, as scripts/build_n2.py) must be
    reproduced bit for bit by the tool."""
    import subprocess
    from dfd.data.sampler import encode_pixels, sample_video
    from dfd.infer.equiv import compare, passes
    from dfd.infer.video import VF, X264
    for v in videos:
        enc = tmp_path / f"{v.stem}_n2.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(v), "-map", "0:v:0", "-an", "-vf", VF, *X264, str(enc)], check=True)
        master = decode_pixels(encode_pixels(sample_video(enc, "pyav")["pixels"], "png"), "png")
        r = compare(load_pixels(v, "r2")["pixels"], master)
        assert r["bitwise_equal"] and r["psnr_db"] == float("inf")
        assert passes(r, same_build=True)
        assert not passes({**r, "bitwise_equal": False}, same_build=True)


def test_equivalence_gate_logic():
    from dfd.infer.equiv import COS_MIN, LOGIT_MAX, passes
    ok = {"bitwise_equal": False, "psnr_db": 38.0, "embedding_cosine": 0.998, "logit_shift": 0.027}
    assert passes(ok, same_build=False) and (COS_MIN, LOGIT_MAX) == (0.995, 0.05)
    assert not passes({**ok, "embedding_cosine": 0.99}, same_build=False) and not passes({**ok, "logit_shift": 0.06}, same_build=False)
    assert passes({**ok, "psnr_db": 20.0}, same_build=False)             # PSNR is reported, never a gate
    with pytest.raises(ValueError):
        passes({"bitwise_equal": False, "psnr_db": 40.0}, same_build=False)

@pytest.mark.skipif(not (SLICE_MAN.exists() and V1.exists()), reason="stand-in slice not available")
def test_equivalence_r1_stand_in_slice_vs_stored_master():
    m = pd.read_parquet(SLICE_MAN)
    got = []
    for tag, folder in (("cdf_real", "Celeb-DF-v2/Celeb-real"), ("cdf_syn", "Celeb-DF-v2/Celeb-synthesis"), ("ff_df", "data/manipulated_sequences/Deepfakes/c23/videos"),
                        ("ff_orig", "data/original_sequences/youtube/c23/videos"), ("cdf_yt", "Celeb-DF-v2/YouTube-real")):
        row = m[m.sample_id.str.startswith(f"localv1:{tag}/")].iloc[0]
        src = V1 / folder / row.sample_id.split("/", 1)[1]
        if not src.exists():
            continue
        got.append(psnr(load_pixels(src, "r1")["pixels"], _stored_master(SLICE_ROOT, row.pixel_path)))
    assert len(got) == 5 and min(got) > 40, got


# ------------------------------------------------------------------ predictor
@needs_ckpt
@needs_ffmpeg
def test_schema_and_fields(predictor, videos):
    r = predictor.predict_video(videos[0])
    validate_result(r)
    assert len(r["embedding"]) == 512 and r["decision"] in ("fake", "real") and r["recipe"] == "r2"
    assert r["model_version"].count("/") == 2 and r["model_version"].endswith("/r2")
    assert r["source"]["width"] == 320 and r["source"]["height"] == 240 and r["source"]["codec"] == "h264"
    assert r["ood_score"] is not None and r["confidence"] is not None
    doc = predictor.document([r, predictor.predict_video(videos[1])])
    validate_document(doc)
    bad = dict(r, decision="real", logit=r["threshold_logit"] + 1.0)
    with pytest.raises(SchemaError):
        validate_result(bad)
    with pytest.raises(SchemaError):
        validate_result({**r, "embedding": r["embedding"][:10]})


@needs_ckpt
@needs_ffmpeg
def test_determinism_same_video_twice(predictor, videos):
    a, b = predictor.predict_video(videos[2]), predictor.predict_video(videos[2])
    assert strip(a) == strip(b)
    # and across a fresh predictor instance
    c = Predictor(SMOKE_CKPT, "auto", "r2", predictor.sidecar_path if hasattr(predictor, "sidecar_path") else None, allow_uncalibrated=True).predict_video(videos[2])
    assert c["embedding"] == a["embedding"] and c["logit"] == a["logit"]


@needs_ckpt
@needs_ffmpeg
@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cpu_and_gpu_agree(sidecar, videos):
    g = Predictor(SMOKE_CKPT, "cuda", "r2", sidecar).predict_video(videos[0])
    c = Predictor(SMOKE_CKPT, "cpu", "r2", sidecar).predict_video(videos[0])
    assert np.abs(np.array(g["embedding"]) - np.array(c["embedding"])).max() < 1e-3
    assert abs(g["logit"] - c["logit"]) < 1e-3 and abs(g["ood_score"] - c["ood_score"]) < 1e-2 * max(1.0, abs(c["ood_score"]))
    assert g["decision"] == c["decision"] or abs(g["logit"] - g["threshold_logit"]) < 1e-3


@needs_ckpt
def test_sidecar_checks(sidecar, tmp_path):
    side = json.loads(sidecar.read_text())
    side["checkpoint_sha256"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(side))
    with pytest.raises(ValueError, match="different checkpoint"):
        Predictor(SMOKE_CKPT, "cpu", "r2", bad)
    with pytest.raises(FileNotFoundError):
        Predictor(SMOKE_CKPT, "cpu", "r2", tmp_path / "missing.json")


@needs_ckpt
@needs_ffmpeg
def test_uncalibrated_mode_and_errors(videos, tmp_path):
    p = Predictor(SMOKE_CKPT, "cpu", "r2", tmp_path / "none.json", allow_uncalibrated=True)
    r = p.predict_video(videos[0])
    validate_result(r)
    assert r["confidence"] is None and r["ood_score"] is None and r["temperature"] == 1.0 and r["threshold_logit"] == 0.0
    assert any("uncalibrated" in w for w in r["warnings"])
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video")
    e = p.predict_video(junk)
    assert e["status"] == "error" and isinstance(e["error"], str)
    assert p.predict_video(tmp_path / "nothing.mp4")["status"] == "error"


@needs_ckpt
@needs_ffmpeg
def test_cli_folder_mode(sidecar, videos, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    for v in videos:
        shutil.copy(v, folder / v.name)
    (folder / "broken.mp4").write_bytes(b"garbage")
    out, log = tmp_path / "out.json", tmp_path / "log.txt"
    rc = cli_main([str(folder), "--checkpoint", str(SMOKE_CKPT), "--sidecar", str(sidecar), "--out", str(out), "--device", "cpu", "--log", str(log)])
    assert rc == 1                                                          # one broken file: reported, not fatal
    d = json.loads(out.read_text())
    validate_document(d)
    assert d["n_videos"] == 4 and d["n_ok"] == 3 and d["calibrated"] is True and len(d["checkpoint_sha256"]) == 64
    assert d["schema_version"] == "layer1.infer/2" and d["provenance"]["libx264"].startswith("core ") and d["provenance"]["av"] and d["provenance"]["open_clip"]
    assert [r["status"] for r in d["results"]] == ["error", "ok", "ok", "ok"]          # sorted: broken, land, odd, portrait
    assert log.read_text().count("ERROR") == 1 and "done: 3/4 ok" in log.read_text()
    assert cli_main([str(tmp_path / "empty_nothing"), "--checkpoint", str(SMOKE_CKPT), "--out", str(tmp_path / "x.json")]) == 2
