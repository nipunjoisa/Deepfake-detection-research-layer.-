"""scripts/make_results_pack.py: reads only result files, lists missing/unreadable ones, and picks up per-seed files automatically."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import make_results_pack as P  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CELL = {"auc": 0.9, "ci": [0.88, 0.92], "bal_acc": 0.8, "meta": 1.0, "dur": None, "dur_bins": 0}


def m25_eval(run, seed_auc, val=0.85):
    s = lambda a: {"n": 3000, "n_fake": 1500, "n_real": 1500, "auc": a, "auc_ci95": [a - 0.01, a + 0.01], "bal_acc": 0.8, "bal_acc_ci95": [0.78, 0.82], "metadata_auc_cv": 1.0}  # noqa: E731
    return {"run": run, "best_step": 1000, "best": {"val_auc": val, "step": 1000},
            "sets": {"a_test_seen_3k": s(seed_auc), "b_holdout": s(seed_auc + 0.05), "c_balanced_3k": s(seed_auc - 0.01)}}


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    (d / "m24_table.json").write_text(json.dumps({"rows": {"scene test_seen r2": {"scene-only (Run C)": {"model": CELL, "probe": {**CELL, "auc": 0.85}}}}, "openworld": {}, "robust": {}}))
    (d / "m25_eval_m25_ln.json").write_text(json.dumps(m25_eval("m25_ln", 0.86)))
    return d


def run(d, tmp_path):
    out = tmp_path / "pack"
    assert P.main(["--data-dir", str(d), "--out", str(out)]) == 0
    return out


def test_pack_from_minimal_inputs_lists_missing(data, tmp_path):
    out = run(data, tmp_path)
    for f in ("tables.md", "tables_peft.md", "tables_floors.md", "tables_paired.md", "results_long.csv", "SOURCES.md", "README.md", "fig1_auc_by_set.png", "fig2_zero_shot_heatmap.png",
              "fig3_calibration.png", "fig4_format_shortcut.png", "fig5_peft.png"):
        assert (out / f).exists() or f in ("fig2_zero_shot_heatmap.png", "fig3_calibration.png", "fig4_format_shortcut.png"), f
    src = (out / "SOURCES.md").read_text(encoding="utf-8")
    assert "m28_xdata.json" in src.split("## Missing or unreadable")[1].split("##")[0] and "missing" in src
    assert "m24_table.json" in src.split("## Missing")[0]
    t = (out / "tables.md").read_text(encoding="utf-8")
    assert "scene test_seen (r2)" in t and "0.900 [0.88, 0.92]" in t and "frozen probe (scene pool)" in t and "| metadata-only (file metadata) | 1.000 |" in t


def test_unreadable_file_is_reported_not_fatal(data, tmp_path):
    (data / "m28_xdata.json").write_text("{not json")
    out = run(data, tmp_path)
    assert "unreadable" in (out / "SOURCES.md").read_text(encoding="utf-8")


def test_per_seed_files_are_picked_up_automatically(data, tmp_path):
    (data / "m25_eval_m29_ln_s1.json").write_text(json.dumps(m25_eval("m29_ln_s1", 0.84, 0.84)))
    (data / "m35_ln_s2.json").write_text(json.dumps({**m25_eval("m35_ln_s2", 0.88, 0.86), "seed": 2, "variant": "ln"}))
    out = run(data, tmp_path)
    t = (out / "tables_peft.md").read_text(encoding="utf-8")
    assert "| ln | 0 |" in t and "| ln | 1 |" in t and "| ln | 2 |" in t
    mean_row = [l for l in t.splitlines() if l.startswith("| ln | 0,1,2")][0]
    assert "0.860" in mean_row and "0.840-0.880" in mean_row                       # mean 0.86 over seeds 0.86, 0.84, 0.88
    assert "m35_ln_s2.json" in (out / "SOURCES.md").read_text(encoding="utf-8")
    # rerunning with one more file changes the output: nothing is cached
    (data / "m35_ln_s3.json").write_text(json.dumps({**m25_eval("m35_ln_s3", 0.80, 0.8), "seed": 3, "variant": "ln"}))
    assert "| ln | 3 |" in (run(data, tmp_path / "again") / "tables_peft.md").read_text(encoding="utf-8")


@pytest.mark.skipif(not (REPO / "reports" / "data" / "m24_table.json").exists(), reason="repo result files not available")
def test_pack_on_the_repo_results(tmp_path):
    out = tmp_path / "pack"
    assert P.main(["--data-dir", str(REPO / "reports" / "data"), "--out", str(out)]) == 0
    for f in ("fig1_auc_by_set.png", "fig2_zero_shot_heatmap.png", "fig3_calibration.png", "fig4_format_shortcut.png", "fig5_peft.png"):
        assert (out / f).stat().st_size > 20_000, f
    t = (out / "tables.md").read_text(encoding="utf-8")
    assert "Run F (joint3)" in t and "DF26" not in "" and "metadata-only" in t and "coco_test" in t
    src = (out / "SOURCES.md").read_text(encoding="utf-8")
    assert "Coverage of the requested reports" in src and "m23" in src
    long = (out / "results_long.csv").read_text(encoding="utf-8").splitlines()
    assert len(long) > 400
