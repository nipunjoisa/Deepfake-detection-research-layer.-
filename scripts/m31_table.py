"""P32 step 3: side-by-side tables for Runs C2, E, F (+ the joint-pool frozen probe) -> reports/data/m31_tables.md. Nothing is re-scored on the GPU. PRELIMINARY."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
import eval_p20 as E
ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RUNS = {"C2": "p26_C2_scene_lr1e-3", "E": "p26_E_joint", "F": "p32_F_joint3"}
J = lambda p: json.loads((REPO / "reports/data" / p).read_text())
P = {r: json.loads((ROOT / "runs" / n / "eval_p24.json").read_text())["sets"] for r, n in RUNS.items()}
FC = {r: json.loads((ROOT / "runs" / n / "eval_face.json").read_text())["sets"] for r, n in RUNS.items()}
sp, fp = J("eval_scene_probe_joint3.json")["sets"], J("eval_face_probe_joint3.json")["sets"]
x31, x28 = J("m31_xdata.json"), J("m28_xdata.json")
cal = J("m31_calibration.json")
fmt = lambda a, ci: "–" if a is None else f"{a:.3f} [{ci[0]:.2f}, {ci[1]:.2f}]"
cell = lambda d: "–" if not d or d.get("auc") is None else fmt(d["auc"], d.get("auc_ci95_cluster") or d["auc_ci95"])
def xd(run, key):
    if run == "F": return x31["models"]["Run F (joint3)"]["sets"].get(key)
    name = {"C2": "Run C2 (scene, lr 1e-3)", "E": "Run E (joint)"}[run]
    return x28["models"][name]["sets"].get(key)
def vivago_test(run, rec):   # C2 and E have preds for every CoCoVideo video; Run F's value is in m31_xdata
    ho = pd.read_csv(REPO / "data/splits/holdout_cocovideo_primary.csv"); cm = pd.read_parquet(ROOT / f"manifests/cocovideo_{'r2' if rec=='r2' else 'r1'}.parquet", columns=["sample_id", "split"])
    ids = set(ho[ho.in_alternate.astype(bool)].sample_id) & set(cm[cm.split == "test"].sample_id)
    p = pd.read_parquet(ROOT / "runs" / RUNS[run] / "preds" / f"xd_coco_{rec}.parquet"); p = p[p.sample_id.isin(ids)]
    ci, _ = E.boot(p.label.values, p.logit.values); from dfd.train.metrics import auc
    return {"auc": auc(p.label.values, p.logit.values), "auc_ci95": ci}
L = []
def head(title, ncols=True):
    L.extend(["", f"### {title}", "", "| set | Run C2 | Run E | Run F | frozen probe, joint3 pool | metadata-only | n fake / real |", "|---|---|---|---|---|---|---|"])
def xrow(label, key, probe_key=None):
    s = x31["set_sizes"][key]
    pr = x31["probes"]["joint3"]["sets"][key]
    L.append(f"| {label} | {cell(xd('C2', key))} | {cell(xd('E', key))} | {cell(xd('F', key))} | {cell(pr)} | {x31['metadata_only_auc'][key]:.3f} | {s['n_fake']} / {s['n_real']} |")
for rec in ("r2", "r1"):
    L.append(f"\n## {rec} pixels")
    head("GenVidBench (seen distribution for all three; Mora held out for all three)")
    for lab, pk, ek in (("test_seen", "test_seen_n2" if rec == "r2" else None, "a_test_seen_n2"), ("Mora hold-out", f"holdout_{'n2' if rec=='r2' else 'r1'}", f"b_holdout_{'n2' if rec=='r2' else 'r1'}"), ("balanced 3,000", f"sub3k_{'n2' if rec=='r2' else 'r1'}", f"c_sub3k_{'n2' if rec=='r2' else 'r1'}")):
        if pk is None: continue
        L.append(f"| {lab} | {cell(P['C2'][ek])} | {cell(P['E'][ek])} | {cell(P['F'][ek])} | {cell(sp[pk])} | {P['F'][ek].get('metadata_auc_cv', float('nan')):.3f} | {P['F'][ek]['n_fake']} / {P['F'][ek]['n_real']} |")
    head("CoCoVideo-26K (Run F trained on 12 of its 13 generators: only the Jimeng row is zero-shot for F)")
    xrow("test split (F: seen distribution)", f"{rec}|coco_test"); xrow("Jimeng hold-out (primary; held out for F)", f"{rec}|coco_holdout")
    xrow("Vivago, all videos (exploratory; SEEN by F)", f"{rec}|coco_holdout_alt")
    s = x31["set_sizes"][f"{rec}|coco_holdout_alt_test"]
    L.append(f"| Vivago, test split only (exploratory; SEEN by F) | {fmt(**{'a': vivago_test('C2', rec)['auc'], 'ci': vivago_test('C2', rec)['auc_ci95']})} | {fmt(**{'a': vivago_test('E', rec)['auc'], 'ci': vivago_test('E', rec)['auc_ci95']})} | {cell(xd('F', f'{rec}|coco_holdout_alt_test'))} | {cell(x31['probes']['joint3']['sets'][f'{rec}|coco_holdout_alt_test'])} | {x31['metadata_only_auc'][f'{rec}|coco_holdout_alt_test']:.3f} | {s['n_fake']} / {s['n_real']} |")
    head("DF26 open-weight generators (zero-shot for all; each vs the 271 DF26 reals)")
    for g in ("HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"): xrow(g, f"{rec}|df26_{g}")
    xrow("all 6 pooled", f"{rec}|df26_open")
    head("DF26 closed-source generators (evaluation only)")
    for g in ("Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"): xrow(g, f"{rec}|df26_{g}")
    xrow("all 4 pooled", f"{rec}|df26_closed")
    head("Face side (face_test_seen / simswap hold-out; simswap held out for all three)")
    for lab, k in (("test_seen", "a_test_seen_r2" if rec == "r2" else "a_test_seen_r2"), ("simswap hold-out", f"b_holdout_{rec}"), ("all-data secondary", f"c_all_secondary_{rec}")):
        k2 = k if rec == "r2" else k.replace("_r2", "_r1")
        if rec == "r1" and lab == "test_seen": k2 = "a_test_seen_r1" if "a_test_seen_r1" in FC["F"] else None
        if k2 is None or k2 not in FC["F"]: continue
        L.append(f"| {lab} | {cell(FC['C2'][k2])} | {cell(FC['E'][k2])} | {cell(FC['F'][k2])} | {cell(fp[k2])} | {FC['F'][k2].get('metadata_only_auc', float('nan')):.3f} | {FC['F'][k2]['n_fake']} / {FC['F'][k2]['n_real']} |")
# detection / calibration
L.extend(["", "## Thresholds, false-positive rate on reals and ECE (r2)", "", "Thresholds = 95th percentile of the model's logits on the val reals of each dataset (scene 800, coco 800, face 241). FPR = share of an eval set's reals above the threshold (target 5% only on that dataset's own val).", "",
          "| model | thr scene / coco / face | |", "|---|---|---|"])
for r in cal: L.append(f"| {r} | " + " / ".join(f"{v:.2f}" for v in cal[r]["thresholds_val_95pct_real_tpr"].values()) + " | |")
L.extend(["", "| set | " + " | ".join(f"{r}: FPR own-dataset thr / FPR scene thr / ECE" for r in cal) + " |", "|---|" + "---|" * len(cal)])
for lab in cal["F"]["sets"]:
    if not any(t in lab for t in (" r2",)): continue
    row = [cal[r]["sets"].get(lab) for r in cal]
    own = lambda d: {"scene": "scene", "coco": "coco", "face": "face"}.get(d["own_dataset"], "scene")
    L.append(f"| {lab} ({row[-1]['own_dataset']}) | " + " | ".join("–" if d is None else f"{d['fpr_' + own(d) + '_thr']:.2f} / {d['fpr_scene_thr']:.2f} / {d['ece']:.2f}" for d in row) + " |")
L.extend(["", "Fake detection rate at the scene threshold, DF26 per generator (r2) is in `reports/data/m31_xdata.json` (`fake_detect_at_thr`, threshold = the scene val threshold of the scene eval json, which is a different 3,000-clip subset than the 800 here)."])
(REPO / "reports/data/m31_tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
