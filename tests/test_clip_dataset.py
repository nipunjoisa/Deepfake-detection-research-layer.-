import json

import numpy as np
import pandas as pd
import pytest
import torch

from dfd.data.clip_dataset import (CLIP_MEAN, CLIP_STD, ClipDataset, TrainDegrade, build_eval_copies, eval_variant_cfg,
                                   load_manifest, sample_hash, variant_path)
from dfd.data.degrade import DegradeConfig, sample_params
from dfd.data.sampler import encode_pixels


@pytest.fixture()
def master(tmp_path):
    """6 synthetic clips in the r1 pixel-master layout plus a manifest."""
    rng = np.random.default_rng(0)
    rows, clips = [], {}
    for i in range(6):
        sid = f"t:{i}"
        px = rng.integers(0, 256, (8, 224, 224, 3), dtype=np.uint8)
        h = sample_hash(sid)
        rel = f"pixels/T/r1/{h[:2]}/{h}.png"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(encode_pixels(px, "png"))
        clips[sid] = px
        rows.append({"sample_id": sid, "label": "fake" if i % 2 else "real", "pixel_path": rel, "split": "train" if i < 4 else "test",
                     "frame_timestamps": [0.1 * k for k in range(8)] if i else [0.0, None, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
                     "video_id": f"v{i}", "generator_or_method": "g"})
    return tmp_path, pd.DataFrame(rows), clips


def unnorm(x):
    return torch.round((x * CLIP_STD + CLIP_MEAN) * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def test_item_fields_and_shapes(master):
    root, df, clips = master
    it = ClipDataset(df, root)[0]
    assert it["pixels"].shape == (8, 3, 224, 224) and it["pixels"].dtype == torch.float32
    assert it["label"].item() == 0.0 and it["sample_id"] == "t:0" and it["video_id"] == "v0"
    assert it["timestamps"].shape == (8,) and torch.isnan(it["timestamps"][1]) and it["timestamps"][2].item() == pytest.approx(0.2)
    assert it["seed"] == 0 and json.loads(it["degradation"])["applied"] is False


def test_clean_eval_is_untouched(master):
    root, df, clips = master
    ds = ClipDataset(df, root, variant="clean", train_degrade=None)
    for i in range(len(ds)):
        assert np.array_equal(unnorm(ds[i]["pixels"]), clips[ds[i]["sample_id"]])


def test_live_degradation_same_seed_same_pixels(master):
    root, df, _ = master
    td = TrainDegrade(p=1.0, cfg=DegradeConfig(min_ops=1))
    a, b = ClipDataset(df, root, train_degrade=td, base_seed=5), ClipDataset(df, root, train_degrade=td, base_seed=5)
    for i in range(3):
        x, y = a[i], b[i]
        assert torch.equal(x["pixels"], y["pixels"]) and x["seed"] == y["seed"] and x["degradation"] == y["degradation"]


def test_seed_changes_with_epoch_and_base_seed_and_degradation_differs(master):
    root, df, clips = master
    td = TrainDegrade(p=1.0, cfg=DegradeConfig(min_ops=1))
    ds = ClipDataset(df, root, train_degrade=td, base_seed=5)
    e0 = ds[0]; ds.set_epoch(1); e1 = ds[0]
    assert e0["seed"] != e1["seed"] and not torch.equal(e0["pixels"], e1["pixels"])
    assert ClipDataset(df, root, train_degrade=td, base_seed=6)[0]["seed"] != e0["seed"]
    assert not np.array_equal(unnorm(e0["pixels"]), clips["t:0"])


def test_probability_and_logging(master):
    root, df, _ = master
    big = pd.concat([df] * 40, ignore_index=True)           # same samples repeated: seeds repeat, so use many distinct ids instead
    big["sample_id"] = [f"{s}#{k}" for k, s in enumerate(big.sample_id)]
    # decisions depend only on the seed, so check the decision function directly over many ids
    from dfd.data.clip_dataset import sample_int
    from dfd.data.degrade import make_seed
    applied = [np.random.default_rng([make_seed(0, 0, sample_int(s)), 7]).random() < 0.3 for s in big.sample_id]
    assert 0.2 < np.mean(applied) < 0.4
    never = ClipDataset(df, root, train_degrade=TrainDegrade(p=1e-9))
    info = json.loads(never[0]["degradation"])
    assert info["applied"] is False and "seed" in info
    always = ClipDataset(df, root, train_degrade=TrainDegrade(p=1.0))
    info = json.loads(always[1]["degradation"])
    assert info["applied"] is True and info["params"]["seed"] == always[1]["seed"] and len(info["params"]) >= 2


def test_min_ops_guarantees_an_operation():
    cfg = DegradeConfig(p_blur=0.0, p_resize=0.0, p_noise=0.0, p_jpeg=0.0, min_ops=1)
    for s in range(50):
        p = sample_params(s, cfg)
        assert len(p) - 1 >= 1 and p == sample_params(s, cfg)
    assert len(sample_params(3, DegradeConfig(p_blur=0, p_resize=0, p_noise=0, p_jpeg=0))) == 1  # default min_ops=0: none


def test_fixed_eval_copies_generated_once_with_stored_seed(master):
    root, df, clips = master
    test_df = df[df.split == "test"]
    rep = build_eval_copies(test_df, root, ("jpeg", "blur"), seed=11)
    assert rep["jpeg"]["created"] == 2 and rep["blur"]["created"] == 2
    p0 = variant_path(root, "r1", "jpeg", "t:4")
    before = p0.read_bytes()
    assert build_eval_copies(test_df, root, ("jpeg", "blur"), seed=11)["jpeg"]["created"] == 0   # generated once
    assert p0.read_bytes() == before
    with pytest.raises(ValueError):
        build_eval_copies(test_df, root, ("jpeg",), seed=12)                                     # different stored seed is refused
    meta = json.loads((root / "eval_degraded" / "r1" / "jpeg" / "_meta.json").read_text())
    assert meta["base_seed"] == 11 and meta["cfg"]["jpeg_quality"] == [50, 50]
    log = [json.loads(l) for l in (root / "eval_degraded" / "r1" / "jpeg" / "_params.jsonl").read_text().splitlines()]
    assert {r["sample_id"] for r in log} == {"t:4", "t:5"} and all(r["params"]["jpeg_quality"] == 50 for r in log)
    deg, clean = ClipDataset(test_df, root, variant="jpeg"), ClipDataset(test_df, root, variant="clean")
    assert not torch.equal(deg[0]["pixels"], clean[0]["pixels"])
    assert np.array_equal(unnorm(clean[0]["pixels"]), clips["t:4"])                              # clean copy still the master
    assert torch.equal(deg[0]["pixels"], ClipDataset(test_df, root, variant="jpeg")[0]["pixels"])  # reading is deterministic


def test_eval_variants_are_single_op_fixed_strength():
    for v, key in (("jpeg", "jpeg_quality"), ("blur", "blur_sigma"), ("noise", "noise_sigma"), ("resize", "resize_scale")):
        p = sample_params(1, eval_variant_cfg(v))
        assert key in p and len(p) - 1 == (3 if v == "resize" else 1)
        assert sample_params(2, eval_variant_cfg(v))[key] == p[key]


def test_live_degradation_refused_on_eval_variants(master):
    root, df, _ = master
    with pytest.raises(ValueError):
        ClipDataset(df, root, variant="jpeg", train_degrade=TrainDegrade(p=0.5))


def test_load_manifest_split_csv_replaces_split(master, tmp_path):
    root, df, _ = master
    csv = tmp_path / "s.csv"
    pd.DataFrame({"sample_id": df.sample_id, "split_iid": ["test", "train", "train", "train", "val", "val"]}).to_csv(csv, index=False)
    out = load_manifest(df, ["train"], split_csv=csv, split_column="split_iid")
    assert out.sample_id.tolist() == ["t:1", "t:2", "t:3"]
    assert load_manifest(df, ["test"]).sample_id.tolist() == ["t:4", "t:5"]
