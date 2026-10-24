"""P26 step 9: side-by-side table for scene-only (Run C), face-only (Run D) and joint (Run E), each next to the frozen-CLIP probe
trained on the matching pool. PRELIMINARY (single seed).

python scripts/m24_table.py  ->  reports/data/m24_table.json, reports/data/m24_table.md
Inputs (all produced earlier, nothing is re-scored on the GPU):
  runs/<run>/eval_p24.json, runs/<run>/eval_face.json, runs/<run>/preds/*.parquet (for duration-stratified AUC on scene sets)
  reports/data/eval_scene_probe_<pool>.json, reports/data/eval_face_probe_<pool>.json
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.eval.duration_strat import duration_stratified_auc  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
MODELS = [("scene-only (Run C)", "p24_C_r2_mora", "scene"), ("face-only (Run D)", "p26_D_face", "face"), ("joint (Run E)", "p26_E_joint", "joint"), ("scene-only lr1e-3 (Run C2)", "p26_C2_scene_lr1e-3", "scene")]
# (row label, key in eval_p24.json, key in eval_scene_probe_<pool>.json, preds file, manifest for durations)
SCENE = [("scene test_seen r2", "a_test_seen_n2", "test_seen_n2", "a_test_seen_n2", "n2"),
         ("scene hold-out Mora r2", "b_holdout_n2", "holdout_n2", "b_holdout_n2", "n2"),
         ("scene hold-out Mora r1", "b_holdout_r1", "holdout_r1", "b_holdout_r1", "r1"),
         ("scene sub3k r2", "c_sub3k_n2", "sub3k_n2", "c_sub3k_n2", "n2"),
         ("scene sub3k r1", "c_sub3k_r1", "sub3k_r1", "c_sub3k_r1", "r1")]
FACE = [("face test_seen r2", "a_test_seen_r2"), ("face hold-out simswap r2", "b_holdout_r2"), ("face hold-out simswap r1", "b_holdout_r1"),
        ("face all-data secondary r2", "c_all_secondary_r2"), ("face all-data secondary r1", "c_all_secondary_r1"), ("face overall r2", "overall_r2")]


def load(p):
    return json.loads(Path(p).read_text()) if Path(p).exists() else None


def cell(d):
    if not d or "auc" not in d:
        return None
    ci = d.get("auc_ci95_cluster") or d.get("auc_ci95")
    return {"auc": d["auc"], "ci": ci, "bal_acc": d.get("bal_acc"), "meta": d.get("metadata_only_auc", d.get("metadata_auc_cv")),
            "dur": d.get("duration_strat_auc"), "dur_bins": d.get("duration_bins_used")}


def main():
    dur = pd.concat([pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "duration_sec"]).assign(m="n2"),
                     pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet", columns=["sample_id", "duration_sec"]).assign(m="r1")])
    out = {"rows": {}, "openworld": {}, "robust": {}}
    for name, run, pool in MODELS:
        ps, pf = load(REPO / "reports" / "data" / f"eval_scene_probe_{pool}.json"), load(REPO / "reports" / "data" / f"eval_face_probe_{pool}.json")
        es, ef = load(ROOT / "runs" / run / "eval_p24.json"), load(ROOT / "runs" / run / "eval_face.json")
        for label, mk, pk, pred, man in SCENE:
            m = cell(es["sets"].get(mk)) if es else None
            if m:
                pr = pd.read_parquet(ROOT / "runs" / run / "preds" / f"{pred}.parquet").merge(dur[dur.m == man], on="sample_id")
                ds = duration_stratified_auc(pr.label.values, pr.logit.values, pr.duration_sec.values)
                m["dur"], m["dur_bins"] = ds["weighted_auc"], ds["n_bins_used"]
            out["rows"].setdefault(label, {})[name] = {"model": m, "probe": cell(ps["sets"].get(pk)) if ps else None}
        for label, k in FACE:
            out["rows"].setdefault(label, {})[name] = {"model": cell(ef["sets"].get(k)) if ef else None, "probe": cell(pf["sets"].get(k)) if pf else None}
        if es:
            ow = es["sets"]["d_openworld"]
            out["openworld"][name] = {"threshold": ow["threshold_logit_95pct_real_tpr_on_val"], **{t: {"vript_fpr": ow[t]["vript_test_false_positive_rate_at_thr"],
                                      **{g: [v["detection_rate_at_thr"], v["auc_vs_vript_test"]] for g, v in ow[t]["per_generator"].items()}} for t in ("n2", "r1")}}
            out["robust"][name] = {"scene": {v: es["sets"][f"e_robust_{v}"]["auc"] for v in ("clean", "jpeg", "blur", "noise", "resize")}}
        if ef:
            out["robust"].setdefault(name, {})["face"] = {"clean": ef["sets"]["b_holdout_r2"]["auc"],
                                                          **{v: ef["sets"][f"robust_{v}_b_holdout_r2"]["auc"] for v in ("jpeg", "blur", "noise", "resize") if f"robust_{v}_b_holdout_r2" in ef["sets"]}}
    (REPO / "reports" / "data" / "m24_table.json").write_text(json.dumps(out, indent=1, default=float))

    f = lambda c: "–" if not c else f"{c['auc']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]"
    g = lambda c: "–" if not c or c.get("meta") is None else f"{c['meta']:.3f}"
    h = lambda c: "–" if not c or c.get("dur") is None or c["dur"] != c["dur"] else f"{c['dur']:.3f} ({c['dur_bins']})"
    lines = ["| set | " + " | ".join(f"{n} | probe ({p} pool)" for n, _, p in MODELS) + " | metadata-only | dur-strat C / D / E / C2 |",
             "|---|" + "---|" * (2 * len(MODELS) + 2)]
    for label, row in out["rows"].items():
        c = [row.get(n, {}) for n, _, _ in MODELS]
        meta = next((g(x.get("model") or x.get("probe")) for x in c if (x.get("model") or x.get("probe"))), "–")
        lines.append(f"| {label} | " + " | ".join(f"{f(x.get('model'))} | {f(x.get('probe'))}" for x in c) + f" | {meta} | " + " / ".join(h(x.get("model")) for x in c) + " |")
    lines += ["", "Open world (threshold = 95% real TPR on the run's scene val; detection rate / AUC vs test Vript reals; r2):", "",
              "| model | Vript FPR | Sora | Kling | OpenSora (2,000) |", "|---|---|---|---|---|"]
    for n, o in out["openworld"].items():
        t = o["n2"]
        lines.append(f"| {n} | {t['vript_fpr']:.3f} | " + " | ".join(f"{t[k][0]:.3f} / {t[k][1]:.3f}" for k in ("Sora", "Kling", "OpenSora")) + " |")
    lines += ["", "Robustness (AUC on fixed degraded copies; scene = balanced 500 test_seen r2, face = face hold-out r2):", "",
              "| model | set | clean | jpeg | blur | noise | resize |", "|---|---|---|---|---|---|---|"]
    for n, r in out["robust"].items():
        for s, v in r.items():
            lines.append(f"| {n} | {s} | " + " | ".join(f"{v[k]:.3f}" if k in v else "–" for k in ("clean", "jpeg", "blur", "noise", "resize")) + " |")
    (REPO / "reports" / "data" / "m24_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
