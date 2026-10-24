"""P31 step 4: assemble reports/data/m28_tables.md from reports/data/m28_xdata.json (nothing is re-scored). PRELIMINARY (single seed)."""
import json
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
d = json.loads((REPO / "reports/data/m28_xdata.json").read_text())
M = list(d["models"]); P = {"Run C (scene)": "scene", "Run C2 (scene, lr 1e-3)": "scene", "Run D (face)": "face", "Run E (joint)": "joint"}
f = lambda c: "–" if not c or c.get("auc") is None else f"{c['auc']:.3f} [{c['auc_ci95'][0]:.2f}, {c['auc_ci95'][1]:.2f}]"
ds = lambda c: "–" if not c or c.get("duration_bins_used", 0) == 0 or c["duration_strat_auc"] != c["duration_strat_auc"] else f"{c['duration_strat_auc']:.2f}"
def tab(title, keys, labels, recipes=("r2", "r1")):
    out = [f"### {title}", ""]
    for r in recipes:
        out += [f"**{r} pixels** — cell = AUC [95% CI]; below each model the frozen probe of its pool; last columns: metadata-only AUC, n fake / n real", "",
                "| set | " + " | ".join(M) + " | probe scene / face / joint | metadata-only | n fake / real |", "|---|" + "---|" * (len(M) + 3)]
        for k, lab in zip(keys, labels):
            s = d["set_sizes"][f"{r}|{k}"]
            out.append(f"| {lab} | " + " | ".join(f(d["models"][m]["sets"].get(f"{r}|{k}")) for m in M) + " | " +
                       " / ".join(f"{d['probes'][p]['sets'][f'{r}|{k}']['auc']:.3f}" for p in ("scene", "face", "joint")) +
                       f" | {d['metadata_only_auc'][f'{r}|{k}']:.3f} | {s['n_fake']} / {s['n_real']} |")
        out.append("")
        out += [f"Detection at the model's own 95%-real-TPR threshold ({r}): fake detection rate / real FPR (threshold: " +
                ", ".join(f"{m.split(' (')[0]} {d['models'][m]['threshold_95pct_real_tpr_scene_val']:.2f}" for m in M) + ")", "",
                "| set | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
        for k, lab in zip(keys, labels):
            out.append(f"| {lab} | " + " | ".join(f"{d['models'][m]['sets'][f'{r}|{k}']['fake_detect_at_thr']:.2f} / {d['models'][m]['sets'][f'{r}|{k}']['real_fpr_at_thr']:.2f}" for m in M) + " |")
        out += ["", f"Duration-stratified AUC ({r}; bins with ≥200 real and ≥200 fake; '–' = no bin qualifies): " , "",
                "| set | " + " | ".join(M) + " | probe scene |", "|---|" + "---|" * (len(M) + 1)]
        for k, lab in zip(keys, labels):
            c = lambda x: "–" if not x or x.get("duration_bins_used", 0) == 0 or x["duration_strat_auc"] != x["duration_strat_auc"] else f"{x['duration_strat_auc']:.3f} [{x['duration_strat_auc_ci95'][0]:.2f}, {x['duration_strat_auc_ci95'][1]:.2f}] ({x['duration_bins_used']} bins)" if x.get("duration_strat_auc_ci95") else f"{x['duration_strat_auc']:.3f}"
            out.append(f"| {lab} | " + " | ".join(c(d["models"][m]["sets"].get(f"{r}|{k}")) for m in M) + f" | {c(d['probes']['scene']['sets'][f'{r}|{k}'])} |")
        out.append("")
    return out
CK = ["coco_test", "coco_holdout", "coco_holdout_alt"]
CL = ["CoCoVideo test split", "primary hold-out Jimeng", "exploratory hold-out Vivago"]
OP = ["HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v", "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"]
CS = ["Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"]
lines = tab("CoCoVideo-26K", CK, CL) + tab("DF26 open-weight generators (each vs the 271 DF26 reals)", ["df26_" + g for g in OP] + ["df26_open"], OP + ["all 6 pooled"]) + \
    tab("DF26 closed-source generators (evaluation only)", ["df26_" + g for g in CS] + ["df26_closed"], CS + ["all 4 pooled"])
(REPO / "reports/data/m28_tables.md").write_text("\n".join(lines))
print("\n".join(lines))
