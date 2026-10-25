"""Prompt 20 harness fixes: (a) filtering, (b) warmup+cosine LR, (c) role split files keyed by video_id,
(d) generator- and class-balanced sampling, (e) metadata-only reference AUC in the evaluation output."""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from dfd.data.clip_dataset import ClipDataset, filter_rows, load_manifest, sample_hash
from dfd.data.sampler import encode_pixels
from dfd.train.metadata_ref import fit_metadata_model, metadata_auc
from dfd.train.sampling import BalancedStream
from dfd.train.schedule import lr_factor
from dfd.train.train import deep_update, run_training


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("DFD_DATA_ROOT", str(tmp_path))
    rng = np.random.default_rng(2)
    rows = []
    gens = ["g1", "g1", "g2", "g3"]
    for i in range(24):
        sid = f"p:{i}"
        h = sample_hash(sid)
        rel = f"pixels/T/r1/{h[:2]}/{h}.png"
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(encode_pixels(rng.integers(0, 256, (8, 224, 224, 3), dtype=np.uint8), "png"))
        fake = i % 4 != 0                                            # 75% fake, like GenVidBench
        rows.append({"sample_id": sid, "label": "fake" if fake else "real", "pixel_path": rel, "frame_timestamps": [0.1 * k for k in range(8)],
                     "generator_or_method": gens[i % 4] if fake else "realsrc", "eval_only": i == 23, "n_constant_frames": 1 if i == 4 else 0,
                     "frame_rate": 8.0 if fake else 30.0, "height": 320 if fake else 720, "width": 512 if fake else 1280,
                     "duration_sec": 2.0 if fake else 10.0 + i, "video_bitrate_bps": 1e6, "codec": "h264"})
    (tmp_path / "manifests").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "manifests" / "m.parquet")
    roles = ["train"] * 16 + ["val"] * 4 + ["test_seen"] * 2 + ["test_holdout"] * 2
    pd.DataFrame({"video_id": [r["sample_id"] for r in rows], "role": roles}).to_csv(tmp_path / "split.csv", index=False)
    pd.DataFrame({"sample_id": ["p:8"], "reason": ["zero_byte"]}).to_csv(tmp_path / "excl.csv", index=False)
    return tmp_path


# (a) filtering -------------------------------------------------------------------------------------------------------
def test_filter_rows_eval_only_exclusions_and_blank(root):
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    out, c = filter_rows(df, root, "excl.csv", drop_eval_only=True, drop_blank=False)
    assert "p:23" not in set(out.sample_id) and "p:8" not in set(out.sample_id) and "p:4" in set(out.sample_id)
    assert c == {"eval_only": 1, "excluded": 1, "kept": 22, "input": 24}
    tr, c2 = filter_rows(out, root, None, drop_eval_only=False, drop_blank=True)
    assert "p:4" not in set(tr.sample_id) and c2["blank_frame"] == 1


def test_training_drops_blank_but_evaluation_keeps_it(root, capsys):
    cfg = {"name": "a", "seed": 0, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
           "train_splits": ["train"], "eval_splits": ["val"], "exclusions": str(root / "excl.csv"), "drop_blank_from_train": True},
           "degrade": {"p": 0.0}, "model": {"pretrained": None}, "eval": {"final": False, "every": 0},
           "train": {"batch_clips": 2, "max_steps": 1, "ckpt_every": 0, "num_workers": 0, "device": "cpu"}}
    run_training(cfg)
    line = [json.loads(l) for l in capsys.readouterr().out.splitlines() if l.startswith('{"filter_all"')][0]
    assert line["filter_all"]["eval_only"] == 1 and line["filter_all"]["excluded"] == 1
    assert line["filter_train"]["blank_frame"] == 1            # p:4 is a train row with a constant frame


# (b) schedule ---------------------------------------------------------------------------------------------------------
def test_warmup_then_cosine():
    assert lr_factor(0, 1000, 100) == pytest.approx(0.01)
    assert lr_factor(99, 1000, 100) == pytest.approx(1.0)
    assert lr_factor(100, 1000, 100) == pytest.approx(1.0)
    assert lr_factor(550, 1000, 100) == pytest.approx(0.5)
    assert lr_factor(1000, 1000, 100) == pytest.approx(0.0)
    assert lr_factor(1000, 1000, 100, min_ratio=0.1) == pytest.approx(0.1)
    assert lr_factor(5, 1000, 0, kind="constant") == 1.0


def test_run_logs_per_group_learning_rates(root):
    cfg = {"name": "b", "seed": 0, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
           "train_splits": ["train"], "eval_splits": ["val"]}, "degrade": {"p": 0.0}, "model": {"pretrained": None},
           "optim": {"lr_backbone": 1e-4, "lr_head": 1e-3, "schedule": {"kind": "cosine", "warmup_steps": 2}},
           "eval": {"final": False, "every": 0}, "train": {"batch_clips": 2, "max_steps": 4, "ckpt_every": 0, "num_workers": 0, "device": "cpu"}}
    run_training(cfg)
    logs = [json.loads(l) for l in (root / "runs" / "b" / "log.jsonl").read_text().splitlines()]
    assert logs[0]["lr"]["backbone"] == pytest.approx(0.5e-4) and logs[0]["lr"]["head"] == pytest.approx(0.5e-3)
    assert logs[1]["lr"]["head"] == pytest.approx(1e-3)
    assert logs[3]["lr"]["head"] < logs[2]["lr"]["head"]


# (c) role split file keyed by video_id -----------------------------------------------------------------------------------
def test_role_split_csv(root):
    df = load_manifest("manifests/m.parquet", None, root / "split.csv", "role", root)
    assert Counter(df.split) == {"train": 16, "val": 4, "test_seen": 2, "test_holdout": 2}


# (d) balanced sampling --------------------------------------------------------------------------------------------------
def test_balanced_stream(root):
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    base = ClipDataset(df, root, base_seed=0)
    s = BalancedStream(base, 8, seed=5, start_step=0, n_steps=400)
    idx = [[s.index_of(step, k) for k in range(8)] for step in range(400)]
    labels = df.label.values
    assert all(sum(labels[i] == "fake" for i in b) == 4 for b in idx)          # exactly half fake in every batch
    gens = Counter(df.generator_or_method.values[i] for b in idx for i in b[4:])
    assert set(gens) == {"g1", "g2", "g3"}
    assert max(gens.values()) / min(gens.values()) < 1.15                       # g1 has 2x the clips of g2/g3 but equal draws
    resumed = BalancedStream(base, 8, seed=5, start_step=100, n_steps=10)
    assert [resumed[j]["sample_id"] for j in range(8)] == [base.df.sample_id[i] for i in idx[100]]


# (e) metadata reference -------------------------------------------------------------------------------------------------
def test_metadata_reference_auc_and_in_eval_output(root):
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    m = fit_metadata_model(df.iloc[:16], seed=0)
    assert metadata_auc(m, df.iloc[16:]) == pytest.approx(1.0)              # fps/size separate the classes perfectly here
    cfg = {"name": "e", "seed": 0, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
           "train_splits": ["train"], "eval_splits": ["val"]}, "degrade": {"p": 0.0}, "model": {"pretrained": None},
           "eval": {"final": True, "every": 0, "variants": ["clean"]},
           "train": {"batch_clips": 2, "max_steps": 1, "ckpt_every": 0, "num_workers": 0, "device": "cpu"}}
    out = run_training(cfg)
    assert out["eval"][1]["val"]["metadata_auc"] == pytest.approx(1.0)


def test_periodic_val_selects_best_and_auto_steps(root):
    cfg = {"name": "f", "seed": 0, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
           "train_splits": ["train"], "eval_splits": ["val"], "balanced": True}, "degrade": {"p": 0.0}, "model": {"pretrained": None},
           "eval": {"final": False, "every": 2, "variants": ["clean"], "val_subset": 4},
           "train": {"batch_clips": 2, "max_steps": "auto", "time_budget_s": 1e9, "probe_steps": 2, "auto_cap": 6, "ckpt_every": 2,
                     "num_workers": 0, "device": "cpu"}}
    out = run_training(cfg)
    run = root / "runs" / "f"
    plan = json.loads((run / "plan.json").read_text())
    assert plan["max_steps"] >= 2 and (run / "best.pt").exists() and json.loads((run / "best.json").read_text())["step"] is not None


def test_mixed_stream_domains_balance_and_resume(root):
    from dfd.train.sampling import MixedStream, domain_key
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    df["source_dataset"] = ["GenVidBench" if i < 12 else "DF40" for i in range(len(df))]   # both domains have reals (i % 4 == 0)
    base = ClipDataset(df, root, base_seed=0)
    s = MixedStream(base, {"scene": 5, "face": 3}, seed=1, start_step=0, n_steps=600)
    dom = domain_key(df)
    idx = [[s.index_of(st, k) for k in range(8)] for st in range(600)]
    assert all(dom[i] == "scene" for b in idx for i in b[:5]) and all(dom[i] == "face" for b in idx for i in b[5:])
    fake = np.mean([df.label.values[i] == "fake" for b in idx for i in b])
    assert 0.45 < fake < 0.55
    r = MixedStream(base, {"scene": 5, "face": 3}, seed=1, start_step=200, n_steps=5)
    assert [r[j]["sample_id"] for j in range(8)] == [df.sample_id.values[i] for i in idx[200]]


def test_val_domains_subsets_and_mixed_training(root):
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    df["source_dataset"] = ["GenVidBench" if i < 8 or i in (16, 17) else "DF40" for i in range(len(df))]
    df.loc[18, "label"] = "real"                                  # val: scene {16 real, 17 fake}, face {18 real, 19 fake}
    df.to_parquet(root / "manifests" / "m.parquet")
    cfg = {"name": "g", "seed": 0, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
           "train_splits": ["train"], "eval_splits": ["val"], "domain_mix": {"scene": 1, "face": 1}}, "degrade": {"p": 0.0},
           "model": {"pretrained": None}, "eval": {"final": False, "every": 2, "variants": ["clean"], "val_domains": {"scene": 2, "face": 2}},
           "train": {"batch_clips": 2, "max_steps": 2, "ckpt_every": 0, "num_workers": 0, "device": "cpu"}}
    run_training(cfg)
    best = json.loads((root / "runs" / "g" / "best.json").read_text())
    assert (root / "runs" / "g" / "best.pt").exists() and set(best["domain_auc"]) == {"scene", "face"}


def test_three_domain_mix_cocovideo_key_and_resume(root):
    from dfd.train.sampling import MixedStream, domain_key
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    df["source_dataset"] = ["GenVidBench" if i < 8 else "cocovideo" if i < 16 else "DF40" for i in range(len(df))]
    df["label"] = ["real" if i % 4 == 0 else "fake" for i in range(len(df))]
    df["generator_or_method"] = [None if l == "real" else f"g{i % 3}" for i, l in enumerate(df.label)]
    base = ClipDataset(df, root, base_seed=0)
    dom = domain_key(df)
    assert set(dom) == {"scene", "coco", "face"} and (dom[:8] == "scene").all() and (dom[8:16] == "coco").all()
    mix = {"scene": 3, "coco": 3, "face": 2}
    s = MixedStream(base, mix, seed=1, start_step=0, n_steps=600)
    idx = [[s.index_of(st, k) for k in range(8)] for st in range(600)]
    assert s.B == 8 and all([dom[i] for i in b] == ["scene"] * 3 + ["coco"] * 3 + ["face"] * 2 for b in idx)
    assert 0.45 < np.mean([df.label.values[i] == "fake" for b in idx for i in b]) < 0.55
    r = MixedStream(base, mix, seed=1, start_step=100, n_steps=3)
    assert [r[j]["sample_id"] for j in range(8)] == [df.sample_id.values[i] for i in idx[100]]


def test_val_seed_pins_domain_subsets_across_training_seeds(root):
    df = pd.read_parquet(root / "manifests" / "m.parquet")
    df["source_dataset"] = ["GenVidBench" if i < 8 or i in (16, 17) else "DF40" for i in range(len(df))]
    df.loc[18, "label"] = "real"
    df.to_parquet(root / "manifests" / "m.parquet")

    def run(name, seed, val_seed):
        cfg = {"name": name, "seed": seed, "data": {"manifest": "manifests/m.parquet", "split_csv": str(root / "split.csv"), "split_column": "role",
               "train_splits": ["train"], "eval_splits": ["val"], "domain_mix": {"scene": 1, "face": 1}}, "degrade": {"p": 0.0},
               "model": {"pretrained": None}, "eval": {"final": False, "every": 2, "variants": ["clean"], "val_seed": val_seed, "val_domains": {"scene": 1, "face": 1}},
               "train": {"batch_clips": 2, "max_steps": 2, "ckpt_every": 0, "num_workers": 0, "device": "cpu"}}
        run_training(cfg)
        return json.loads((root / "runs" / name / "val_2.json").read_text())
    run("vs_a", 0, 0); run("vs_b", 5, 0)                 # different training seeds, same val_seed -> the very same validation clips
    ids = lambda n: json.loads((root / "runs" / n / "val_ids.json").read_text())
    assert ids("vs_a") == ids("vs_b") and len(ids("vs_a")) == 2
