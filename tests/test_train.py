import json

import numpy as np
import pandas as pd
import pytest

from dfd.data.clip_dataset import ClipDataset, TrainDegrade, sample_hash
from dfd.data.sampler import encode_pixels
from dfd.train.metrics import auc, balanced_accuracy
from dfd.train.train import TrainStream, apply_overrides, deep_update, run_training


def test_auc_matches_bruteforce_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = np.round(rng.normal(size=200) + y, 1)           # rounding creates ties
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
    assert auc(y, s) == pytest.approx(brute, abs=1e-12)
    assert np.isnan(auc([1, 1], [0.1, 0.2]))


def test_balanced_accuracy():
    assert balanced_accuracy([1, 1, 1, 0], [1, 1, -1, -1]) == pytest.approx(0.5 * (2 / 3 + 1.0))
    assert balanced_accuracy([0, 1], [-5, 5]) == 1.0


def test_overrides_and_deep_update():
    cfg = apply_overrides({"train": {"max_steps": 5}}, ["train.max_steps=7", "model.grad_checkpointing=true", "eval.variants=[clean,jpeg]"])
    assert cfg["train"]["max_steps"] == 7 and cfg["model"]["grad_checkpointing"] is True and cfg["eval"]["variants"] == ["clean", "jpeg"]
    assert deep_update({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


@pytest.fixture()
def tiny_root(tmp_path, monkeypatch):
    monkeypatch.setenv("DFD_DATA_ROOT", str(tmp_path))
    rng = np.random.default_rng(1)
    rows = []
    for i in range(8):
        sid = f"t:{i}"
        h = sample_hash(sid)
        rel = f"pixels/T/r1/{h[:2]}/{h}.png"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(encode_pixels(rng.integers(0, 256, (8, 224, 224, 3), dtype=np.uint8), "png"))
        rows.append({"sample_id": sid, "label": "fake" if i % 2 else "real", "pixel_path": rel, "split": (["train"] * 5 + ["val", "test", "test"])[i],
                     "frame_timestamps": [0.1 * k for k in range(8)], "video_id": f"v{i}", "generator_or_method": "g1" if i % 2 else "real"})
    (tmp_path / "manifests").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "manifests" / "m.parquet")
    return tmp_path


def cfg(name, steps, **over):
    c = {"name": name, "seed": 3, "data": {"manifest": "manifests/m.parquet", "eval_splits": ["val", "test"]},
         "degrade": {"p": 1.0, "min_ops": 1}, "model": {"pretrained": None},
         "eval": {"final": False, "every": 0}, "train": {"batch_clips": 1, "max_steps": steps, "ckpt_every": 2, "num_workers": 0, "device": "cpu"}}
    return deep_update(c, over)


def test_train_stream_is_a_pure_function_of_step(tiny_root):
    from dfd.data.clip_dataset import load_manifest
    df = load_manifest("manifests/m.parquet", ["train"], root=tiny_root)
    base = ClipDataset(df, tiny_root, train_degrade=TrainDegrade(p=1.0), base_seed=3)
    full = TrainStream(base, 2, 3, 0, 6)
    resumed = TrainStream(base, 2, 3, 3, 3)             # starts at step 3
    a = [(full[j]["sample_id"], full[j]["seed"], full[j]["epoch"]) for j in range(6, 12)]
    b = [(resumed[j]["sample_id"], resumed[j]["seed"], resumed[j]["epoch"]) for j in range(6)]
    assert a == b
    assert {full[j]["epoch"] for j in range(12)} == {0, 1, 2}   # 6 clips... 5 train clips // 2 = 2 steps per epoch, 12 samples = 3 epochs
    ep0 = [full[j]["sample_id"] for j in range(4)]
    assert len(set(ep0)) == 4                                    # no repeats inside an epoch


def test_run_logs_checkpoints_and_exact_resume(tiny_root):
    full = run_training(cfg("full", 4))
    assert len(full["losses"]) == 4 and full["losses"][0] == pytest.approx(0.6931, abs=1e-3)   # zero head: ln 2
    run = tiny_root / "runs" / "full"
    logs = [json.loads(l) for l in (run / "log.jsonl").read_text().splitlines()]
    assert [l["step"] for l in logs] == [1, 2, 3, 4]
    for k in ("loss", "images_per_s", "vram_peak_mib", "seed", "machine", "git", "device", "trainable"):
        assert k in logs[0]
    assert logs[0]["trainable"] == 40_449 and logs[0]["seed"] == 3
    samples = [json.loads(l) for l in (run / "samples.jsonl").read_text().splitlines()]
    assert len(samples) == 4 and all(s["degradation"]["applied"] and s["degradation"]["seed"] == s["seed"] for s in samples)
    assert (run / "ckpt_2.pt").exists() and (run / "ckpt_4.pt").exists() and (run / "last.pt").exists()
    # two-stage run: 2 steps, then resume to 4; the losses of steps 3-4 must match the uninterrupted run
    run_training(cfg("split", 2))
    res = run_training(cfg("split", 4), resume="auto")
    assert res["start_step"] == 2 and len(res["losses"]) == 2
    assert res["losses"] == pytest.approx(full["losses"][2:], abs=1e-5)
    # same seeds in the sample log across the two runs
    s2 = [json.loads(l) for l in (tiny_root / "runs" / "split" / "samples.jsonl").read_text().splitlines()]
    assert [(s["sample_id"], s["seed"]) for s in s2] == [(s["sample_id"], s["seed"]) for s in samples]


def test_evaluate_runs_on_fixed_copies_and_reports_per_split(tiny_root):
    out = run_training(cfg("ev", 1, eval={"final": True, "variants": ["clean", "jpeg"], "max_per_split": 2, "batch_clips": 2}))
    ev = out["eval"][1]
    assert set(ev) == {"val", "test"} and set(ev["test"]) == {"clean", "jpeg"}
    r = ev["test"]["clean"]
    assert r["n"] == 2 and {"auc", "balanced_accuracy", "n_real", "n_fake", "recall_by_generator"} <= set(r)
    assert (tiny_root / "eval_degraded" / "r1" / "jpeg" / "_meta.json").exists()
