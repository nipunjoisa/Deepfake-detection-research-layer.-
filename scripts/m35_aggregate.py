"""P38 step 3: three-seed aggregation of the final configuration (seed 0 = Run G, seeds 1 and 2 = p34_L1_s1/s2) -> reports/data/m35_tables.md, m35_agg.json. PRELIMINARY."""
import json, os
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
J = lambda p: json.loads(Path(p).read_text())
RD = REPO / "reports/data"
RUN = {0: "p33_G_effort", 1: "p34_L1_s1", 2: "p34_L1_s2"}
core = {s: J(ROOT / "runs" / RUN[s] / "eval_core.json")["sets"] for s in RUN}
xd = {0: J(RD / "m33_xdata.json"), 1: J(RD / "m35_xdata_s1.json"), 2: J(RD / "m35_xdata_s2.json")}
xm = {0: "Run G (joint3, Effort)", 1: "Layer1 seed 1", 2: "Layer1 seed 2"}
cal = {0: J(RD / "m33_calibration.json")["G"], 1: J(RD / "m35_calibration_s1.json")["S1"], 2: J(RD / "m35_calibration_s2.json")["S2"]}
probe_x = xd[0]["probes"]["joint3"]["sets"]; sp, fp = J(RD / "eval_scene_probe_joint3.json")["sets"], J(RD / "eval_face_probe_joint3.json")["sets"]
meta_x = xd[0]["metadata_only_auc"]
OPEN = ["HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"]; CL = ["Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"]
rows = []   # (label, [auc per seed], [ci per seed], probe auc, metadata auc, calibration key or None)
def add_core(label, key, probe, meta, calkey):
    rows.append((label, [core[s][key]["auc"] for s in RUN], [core[s][key].get("auc_ci95") or core[s][key].get("auc_ci95_cluster") for s in RUN], probe, meta, calkey))
def add_x(label, key, calkey=None):
    rows.append((label, [xd[s]["models"][xm[s]]["sets"][key]["auc"] for s in RUN], [xd[s]["models"][xm[s]]["sets"][key]["auc_ci95"] for s in RUN], probe_x[key]["auc"], meta_x[key], calkey))
add_core("GenVidBench test_seen r2", "a_test_seen_n2", sp["test_seen_n2"]["auc"], sp["test_seen_n2"]["metadata_only_auc"], "scene test_seen r2")
add_core("GenVidBench Mora hold-out r2", "b_holdout_n2", sp["holdout_n2"]["auc"], sp["holdout_n2"]["metadata_only_auc"], "scene Mora hold-out r2")
add_core("GenVidBench Mora hold-out r1", "b_holdout_r1", sp["holdout_r1"]["auc"], sp["holdout_r1"]["metadata_only_auc"], None)
add_x("CoCoVideo test r2 (seen)", "r2|coco_test", "CoCoVideo test r2"); add_x("CoCoVideo Jimeng hold-out r2", "r2|coco_holdout", "CoCoVideo Jimeng hold-out r2"); add_x("CoCoVideo Jimeng hold-out r1", "r1|coco_holdout")
for g in OPEN: add_x(f"DF26 {g} r2", f"r2|df26_{g}", f"DF26 {g} r2")
add_x("DF26 open-weight pooled r2", "r2|df26_open", "DF26 open-weight pooled r2"); add_x("DF26 open-weight pooled r1", "r1|df26_open")
for g in CL: add_x(f"DF26 {g} r2", f"r2|df26_{g}", f"DF26 {g} r2")
add_x("DF26 closed-source pooled r2", "r2|df26_closed", "DF26 closed-source pooled r2"); add_x("DF26 closed-source pooled r1", "r1|df26_closed")
add_core("face test_seen r2", "face_a_test_seen_r2", fp["a_test_seen_r2"]["auc"], fp["a_test_seen_r2"]["metadata_only_auc"], "face test_seen r2")
add_core("face simswap hold-out r2", "face_b_holdout_r2", fp["b_holdout_r2"]["auc"], fp["b_holdout_r2"]["metadata_only_auc"], "face simswap hold-out r2")
L = ["| set | seed 0 (Run G) | seed 1 | seed 2 | mean | min to max | spread | joint-pool probe | metadata-only |", "|---|---|---|---|---|---|---|---|---|"]
agg = {}
for lab, a, ci, pr, me, ck in rows:
    a = np.array(a); agg[lab] = {"auc": a.tolist(), "mean": float(a.mean()), "min": float(a.min()), "max": float(a.max()), "probe": pr, "meta": me}
    L.append(f"| {lab} | " + " | ".join(f"{v:.3f} [{c[0]:.2f}, {c[1]:.2f}]" for v, c in zip(a, ci)) + f" | **{a.mean():.3f}** | {a.min():.3f} to {a.max():.3f} | {a.max()-a.min():.3f} | {pr:.3f} | {me:.3f} |")
L += ["", "Robustness (AUC, 500 balanced GenVidBench test_seen videos, r2):", "", "| variant | seed 0 | seed 1 | seed 2 | mean | spread |", "|---|---|---|---|---|---|"]
for v in ("clean", "jpeg", "blur", "noise", "resize"):
    a = np.array([core[s]["e_robust_" + v]["auc"] for s in RUN]); agg["robust_" + v] = a.tolist()
    L.append(f"| {v} | " + " | ".join(f"{x:.3f}" for x in a) + f" | {a.mean():.3f} | {a.max()-a.min():.3f} |")
L += ["", "Calibration per seed: false-positive rate on reals at the dataset's own 95%-real-TPR threshold (DF26: the GenVidBench scene threshold) / at the scene threshold / ECE (r2):", "",
      "| set (own dataset) | seed 0 | seed 1 | seed 2 |", "|---|---|---|---|"]
own = lambda x: {"scene": "scene", "coco": "coco", "face": "face"}.get(x["own_dataset"], "scene")
for lab, a, ci, pr, me, ck in rows:
    if ck is None or ck not in cal[0]["sets"]: continue
    L.append(f"| {ck} ({cal[0]['sets'][ck]['own_dataset'].split(' ')[0]}) | " + " | ".join(f"{cal[s]['sets'][ck]['fpr_' + own(cal[s]['sets'][ck]) + '_thr']:.2f} / {cal[s]['sets'][ck]['fpr_scene_thr']:.2f} / {cal[s]['sets'][ck]['ece']:.2f}" for s in RUN) + " |")
L += ["", "Thresholds (scene / coco / face): " + "; ".join(f"seed {s}: " + " / ".join(f"{v:.2f}" for v in cal[s]["thresholds_val_95pct_real_tpr"].values()) for s in RUN)]
va = {s: J(ROOT / "runs" / RUN[s] / "best.json") for s in RUN}
L += ["", "Validation AUC at the best checkpoint (mean of three | GenVidBench / CoCoVideo / face): " + "; ".join(f"seed {s}: {v['val_auc']:.4f} (step {v['step']}) | {v['domain_auc']['scene']:.3f} / {v['domain_auc']['coco']:.3f} / {v['domain_auc']['face']:.3f}" for s, v in va.items())]
(RD / "m35_tables.md").write_text("\n".join(L) + "\n"); (RD / "m35_agg.json").write_text(json.dumps(agg, indent=1)); print("\n".join(L))
