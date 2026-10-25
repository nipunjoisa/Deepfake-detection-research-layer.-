"""P37 step 3: Run F vs Run G side-by-side (+ joint-pool probe) and paired deltas -> reports/data/m33_tables.md. Nothing is re-scored. PRELIMINARY."""
import json, os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]; ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
J = lambda p: json.loads((REPO / "reports/data" / p).read_text())
F_p24 = json.loads((ROOT / "runs/p32_F_joint3/eval_p24.json").read_text())["sets"]; G_core = json.loads((ROOT / "runs/p33_G_effort/eval_core.json").read_text())["sets"]
F_face = json.loads((ROOT / "runs/p32_F_joint3/eval_face.json").read_text())["sets"]
x31, x33 = J("m31_xdata.json"), J("m33_xdata.json"); sp, fp = J("eval_scene_probe_joint3.json")["sets"], J("eval_face_probe_joint3.json")["sets"]
cal = J("m33_calibration.json"); pair = {(r["set"]): r for r in J("m33_paired.json")}
fm = lambda d: "–" if not d or d.get("auc") is None else f"{d['auc']:.3f} [{(d.get('auc_ci95_cluster') or d['auc_ci95'])[0]:.2f}, {(d.get('auc_ci95_cluster') or d['auc_ci95'])[1]:.2f}]"
def dl(label):
    r = pair.get(label)
    if not r: return "–"
    lo, hi = r["delta_ci95"]; v = "G" if lo > 0 else "F" if hi < 0 else "noise"
    return f"{r['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] ({v})"
L = ["| set | Run F (LayerNorm) | Run G (Effort) | G − F paired Δ AUC [95% CI] | joint-pool probe | metadata-only | n fake / real |", "|---|---|---|---|---|---|---|"]
def row(label, f, g, pl, probe, meta, n):
    L.append(f"| {label} | {fm(f)} | {fm(g)} | {dl(pl)} | {fm(probe)} | {meta:.3f} | {n} |")
gv = lambda k: G_core[k]
for lab, ek, pk, pl, rec in (("GenVidBench test_seen r2", "a_test_seen_n2", "test_seen_n2", "scene test_seen r2", "r2"), ("GenVidBench Mora hold-out r2", "b_holdout_n2", "holdout_n2", "scene Mora hold-out r2", "r2"), ("GenVidBench Mora hold-out r1", "b_holdout_r1", "holdout_r1", "scene Mora hold-out r1", "r1")):
    row(lab, F_p24[ek], gv(ek), pl, sp[pk], F_p24[ek]["metadata_auc_cv"], f"{F_p24[ek]['n_fake']} / {F_p24[ek]['n_real']}")
def xr(label, key, pl):
    s = x33["set_sizes"][key]
    row(label, x31["models"]["Run F (joint3)"]["sets"][key], x33["models"]["Run G (joint3, Effort)"]["sets"][key], pl, x33["probes"]["joint3"]["sets"][key], x33["metadata_only_auc"][key], f"{s['n_fake']} / {s['n_real']}")
xr("CoCoVideo test r2 (seen by F and G)", "r2|coco_test", "CoCoVideo test r2")
xr("CoCoVideo Jimeng hold-out r2", "r2|coco_holdout", "CoCoVideo Jimeng hold-out r2")
xr("CoCoVideo Jimeng hold-out r1", "r1|coco_holdout", "CoCoVideo Jimeng hold-out r1")
OPEN = ["HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"]; CL = ["Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"]
for g in OPEN: xr(f"DF26 {g} r2", f"r2|df26_{g}", f"DF26 {g} r2")
xr("DF26 open-weight pooled r2", "r2|df26_open", "DF26 open-weight pooled r2"); xr("DF26 open-weight pooled r1", "r1|df26_open", "DF26 open-weight pooled r1")
for g in CL: xr(f"DF26 {g} r2", f"r2|df26_{g}", f"DF26 {g} r2")
xr("DF26 closed-source pooled r2", "r2|df26_closed", "DF26 closed-source pooled r2"); xr("DF26 closed-source pooled r1", "r1|df26_closed", "DF26 closed-source pooled r1")
for lab, k, fk, pl in (("face test_seen r2", "a_test_seen", "a_test_seen_r2", "face test_seen r2"), ("face simswap hold-out r2", "b_holdout", "b_holdout_r2", "face simswap hold-out r2")):
    row(lab, F_face[fk], G_core[f"face_{k}_r2"], pl, fp[fk], F_face[fk]["metadata_only_auc"], f"{F_face[fk]['n_fake']} / {F_face[fk]['n_real']}")
L += ["", "Robustness (AUC on fixed degraded copies of 500 balanced GenVidBench test_seen videos, r2):", "", "| variant | Run F | Run G |", "|---|---|---|"]
for v in ("clean", "jpeg", "blur", "noise", "resize"): L.append(f"| {v} | {fm(F_p24['e_robust_'+v])} | {fm(G_core['e_robust_'+v])} |")
L += ["", "Thresholds (val 95% real TPR: scene / coco / face): " + "; ".join(f"{r}: " + " / ".join(f"{v:.2f}" for v in cal[r]["thresholds_val_95pct_real_tpr"].values()) for r in cal), "",
      "| set (own dataset) | F: FPR own thr / FPR scene thr / ECE | G: FPR own thr / FPR scene thr / ECE |", "|---|---|---|"]
for lab in cal["G"]["sets"]:
    if " r2" not in lab: continue
    d = [cal[r]["sets"].get(lab) for r in ("F", "G")]
    own = lambda x: {"scene": "scene", "coco": "coco", "face": "face"}.get(x["own_dataset"], "scene")
    L.append(f"| {lab} ({d[1]['own_dataset']}) | " + " | ".join("–" if x is None else f"{x['fpr_' + own(x) + '_thr']:.2f} / {x['fpr_scene_thr']:.2f} / {x['ece']:.2f}" for x in d) + " |")
(REPO / "reports/data/m33_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
