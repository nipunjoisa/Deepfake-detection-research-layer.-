"""P38 step 5: 12,000-step run vs the 6,000-step runs (seed 0 = Run G; three-seed mean and range from m35) -> reports/data/m36_tables.md. PRELIMINARY."""
import json, os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data")); RD = REPO / "reports/data"
J = lambda p: json.loads(Path(p).read_text())
core = J(ROOT / "runs/p36_long_s0/eval_core.json")["sets"]; x = J(RD / "m36_xdata.json"); xl = x["models"]["Layer1 long 12k"]["sets"]
agg = J(RD / "m35_agg.json"); pair = {r["set"]: r for r in J(RD / "m36_paired.json")}; cal = J(RD / "m36_calibration.json")
fm = lambda d: f"{d['auc']:.3f} [{(d.get('auc_ci95') or d.get('auc_ci95_cluster'))[0]:.2f}, {(d.get('auc_ci95') or d.get('auc_ci95_cluster'))[1]:.2f}]"
def dl(label):
    r = pair.get(label)
    if not r: return "–"
    lo, hi = r["delta_ci95"]; return f"{r['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] ({'12k' if lo > 0 else '6k' if hi < 0 else 'noise'})"
L = ["| set | 6k seed 0 (Run G) | 6k, 3 seeds: mean (range) | 12k seed 0 | 12k − 6k seed 0, paired Δ [95% CI] | 12k vs the 6k seed range |", "|---|---|---|---|---|---|"]
def row(label, key6, cell12, plabel):
    a = agg[key6]; v12 = cell12["auc"]
    side = "above the range" if v12 > a["max"] else "below the range" if v12 < a["min"] else "inside the range"
    L.append(f"| {label} | {a['auc'][0]:.3f} | {a['mean']:.3f} ({a['min']:.3f} to {a['max']:.3f}) | {fm(cell12)} | {dl(plabel)} | {side} |")
row("GenVidBench test_seen r2", "GenVidBench test_seen r2", core["a_test_seen_n2"], "scene test_seen r2")
row("GenVidBench Mora hold-out r2", "GenVidBench Mora hold-out r2", core["b_holdout_n2"], "scene Mora hold-out r2")
row("GenVidBench Mora hold-out r1", "GenVidBench Mora hold-out r1", core["b_holdout_r1"], "scene Mora hold-out r1")
for lab, key, pl in (("CoCoVideo test r2 (seen)", "r2|coco_test", "CoCoVideo test r2"), ("CoCoVideo Jimeng r2", "r2|coco_holdout", "CoCoVideo Jimeng hold-out r2"), ("CoCoVideo Jimeng r1", "r1|coco_holdout", "CoCoVideo Jimeng hold-out r1")):
    row(lab, {"r2|coco_test": "CoCoVideo test r2 (seen)", "r2|coco_holdout": "CoCoVideo Jimeng hold-out r2", "r1|coco_holdout": "CoCoVideo Jimeng hold-out r1"}[key], xl[key], pl)
OPEN = ["HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"]; CL = ["Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"]
for g in OPEN: row(f"DF26 {g} r2", f"DF26 {g} r2", xl[f"r2|df26_{g}"], f"DF26 {g} r2")
row("DF26 open-weight pooled r2", "DF26 open-weight pooled r2", xl["r2|df26_open"], "DF26 open-weight pooled r2"); row("DF26 open-weight pooled r1", "DF26 open-weight pooled r1", xl["r1|df26_open"], "DF26 open-weight pooled r1")
for g in CL: row(f"DF26 {g} r2", f"DF26 {g} r2", xl[f"r2|df26_{g}"], f"DF26 {g} r2")
row("DF26 closed-source pooled r2", "DF26 closed-source pooled r2", xl["r2|df26_closed"], "DF26 closed-source pooled r2"); row("DF26 closed-source pooled r1", "DF26 closed-source pooled r1", xl["r1|df26_closed"], "DF26 closed-source pooled r1")
row("face test_seen r2", "face test_seen r2", core["face_a_test_seen_r2"], "face test_seen r2"); row("face simswap hold-out r2", "face simswap hold-out r2", core["face_b_holdout_r2"], "face simswap hold-out r2")
L += ["", "Robustness (AUC, 500 balanced GenVidBench test_seen videos, r2): 6k seeds 0 / 1 / 2 | 12k:", "", "| variant | 6k seed 0 | 6k seed 1 | 6k seed 2 | 12k |", "|---|---|---|---|---|"]
for v in ("clean", "jpeg", "blur", "noise", "resize"):
    a = agg["robust_" + v]; L.append(f"| {v} | " + " | ".join(f"{t:.3f}" for t in a) + f" | {core['e_robust_' + v]['auc']:.3f} |")
L += ["", "Calibration (r2; FPR on reals at the dataset's own 95%-real-TPR threshold / at the scene threshold / ECE), 6k seed 0 | 12k:", "", "| set | 6k seed 0 | 12k |", "|---|---|---|"]
for lab in cal["L"]["sets"]:
    if " r2" not in lab or lab not in cal["G"]["sets"]: continue
    d = [cal[r]["sets"][lab] for r in ("G", "L")]; own = lambda t: {"scene": "scene", "coco": "coco", "face": "face"}.get(t["own_dataset"], "scene")
    L.append(f"| {lab} ({d[1]['own_dataset'].split(' ')[0]}) | " + " | ".join(f"{t['fpr_' + own(t) + '_thr']:.2f} / {t['fpr_scene_thr']:.2f} / {t['ece']:.2f}" for t in d) + " |")
L += ["", "Thresholds (scene / coco / face): " + "; ".join(f"{r}: " + " / ".join(f"{v:.2f}" for v in cal[r]["thresholds_val_95pct_real_tpr"].values()) for r in cal)]
(RD / "m36_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
