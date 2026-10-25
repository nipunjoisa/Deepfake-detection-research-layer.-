"""scripts/freeze_layer1.py: manifest hashes, model card content, nothing licensed written into the repo output."""
import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import freeze_layer1 as F  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CKPT = Path("C:/dfd-data/r2_subset/runs/m25_smoke20/best.pt")
EVAL = REPO / "reports" / "data" / "m25_eval_m25_ln.json"
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason="smoke checkpoint not available")


def freeze(tmp_path, reports, sidecar=None):
    ns = Namespace(checkpoint=str(CKPT), name="t", config=None, sidecar=sidecar, eval_report=[str(r) for r in reports],
                   repo_out=str(tmp_path / "repo_out"), freeze_dir=str(tmp_path / "frozen"))
    assert F.build(ns) == 0
    return tmp_path / "repo_out", tmp_path / "frozen"


def test_manifest_hashes_and_card_with_results(tmp_path):
    out, frozen = freeze(tmp_path, [EVAL])
    m = json.loads((out / "layer1_manifest.json").read_text())
    assert m["schema"] == "layer1.freeze/1" and m["recipe"] == "r2" and m["checkpoint"]["stored_in_git"] is False
    assert m["checkpoint"]["sha256"] == F.sha256(CKPT) == F.sha256(frozen / CKPT.name)
    from dfd.export.layer1 import config_hash
    import torch
    assert m["config"]["config_hash"] == config_hash(torch.load(CKPT, map_location="cpu", weights_only=False)["cfg"])
    assert m["evaluation_reports"][0]["sha256"] == F.sha256(EVAL) and m["seeds"]["train_seed"] == 0
    assert m["data"]["manifest"] and m["data"]["split_file"] and len(m["git"]["commit"]) == 40
    assert not list(out.glob("*.pt")) and not list(out.glob("*.npz"))             # nothing licensed in the repo-side output
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    for needle in ("Intended use", "GenVidBench", "CoCoVideo", "DF40", "FaceForensics++", "DF26", "evaluation only", "No-redistribution notice", "Known limitations",
                   "Metadata shortcuts", "Thresholds do not transfer", "Single face source", "libx264 CRF 23", "a_test_seen_3k"):
        assert needle in card, needle
    assert "<<TBD" not in card.split("## Measured results")[1].split("## Known limitations")[0]


def test_placeholders_when_no_results_and_no_sidecar(tmp_path):
    out, _ = freeze(tmp_path, [])
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert card.count("<<TBD") == 2                                  # measured results and calibration
    m = json.loads((out / "layer1_manifest.json").read_text())
    assert m["sidecar"] is None and m["evaluation_reports"] == []


def test_sidecar_is_copied_and_summarised(tmp_path):
    import numpy as np
    from dfd.export.fit import DatasetEmb, fit_sidecar
    rng = np.random.default_rng(0)
    y = (rng.random(200) < 0.5).astype(float)
    ds = [DatasetEmb("setA", rng.normal(0, 1, (200, 512)), rng.normal(0, 1, 200) + y, y, [str(i) for i in range(200)])]
    side = tmp_path / "x.layer1.json"
    fit_sidecar(CKPT, ds, recipe="r2", out=side)
    out, frozen = freeze(tmp_path, [EVAL], sidecar=str(side))
    m = json.loads((out / "layer1_manifest.json").read_text())
    assert m["sidecar"]["sha256"] == F.sha256(frozen / (CKPT.name + ".layer1.json")) and m["sidecar"]["checkpoint_sha256"] == m["checkpoint"]["sha256"]
    assert "Temperature" in (out / "MODEL_CARD.md").read_text(encoding="utf-8")


def test_manifest_provenance_and_card_limitation(tmp_path):
    out, _ = freeze(tmp_path, [])
    m = json.loads((out / "layer1_manifest.json").read_text())
    p = m["provenance"]
    assert p["torch"] and p["av"] and p["open_clip"] and "ffmpeg" in p and "libx264" in p
    card = (out / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Different encoder builds shift scores slightly" in card and "cosine at least 0.998" in card and "logit shift at most 0.027" in card
    assert "Encoder provenance of this freeze" in card and str(p["torch"]) in card
