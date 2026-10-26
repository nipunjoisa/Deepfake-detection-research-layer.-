"""P39: results file for the Layer 1 model card of the 12,000-step checkpoint (same format as reports/data/m38_card_results.json).

python scripts/p39_card_results.py -> reports/data/m39_card_results.json
Sources: runs/p36_long_s0/eval_core.json (GenVidBench, robustness, face), reports/data/m36_xdata.json (CoCoVideo, Jimeng, DF26; no balanced accuracy there -> NaN).
"""
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
c = json.loads((ROOT / "runs/p36_long_s0/eval_core.json").read_text())
x = json.loads((REPO / "reports/data/m36_xdata.json").read_text())["models"]["Layer1 long 12k"]["sets"]
keep = ["a_test_seen_n2", "b_holdout_n2", "b_holdout_r1", "e_robust_clean", "e_robust_jpeg", "e_robust_blur", "e_robust_noise", "e_robust_resize", "face_a_test_seen_r2", "face_b_holdout_r2"]
nan = float("nan")
sets = {k: {"n": v["n"], "n_fake": v["n_fake"], "n_real": v["n_real"], "auc": v["auc"], "auc_ci95": v.get("auc_ci95") or v.get("auc_ci95_cluster"),
            "bal_acc": v.get("bal_acc", nan), "metadata_auc_cv": v.get("metadata_auc_cv", v.get("metadata_only_auc", nan))} for k in keep for v in [c["sets"][k]]}
for name, key in [("cocovideo_test_r2", "r2|coco_test"), ("cocovideo_jimeng_holdout_r2", "r2|coco_holdout"), ("cocovideo_jimeng_holdout_r1", "r1|coco_holdout"),
                  ("df26_open_weight_pooled_r2", "r2|df26_open"), ("df26_closed_source_pooled_r2", "r2|df26_closed"), ("df26_open_weight_pooled_r1", "r1|df26_open"),
                  ("df26_closed_source_pooled_r1", "r1|df26_closed"), ("df26_wan_2.6_r2", "r2|df26_Wan_2.6"), ("df26_veo_3.1_r2", "r2|df26_Veo_3.1"),
                  ("df26_kling_3.0_r2", "r2|df26_Kling_3.0"), ("df26_grok_imagine_r2", "r2|df26_Grok_Imagine")]:
    v = x[key]
    sets[name] = {"n": v["n_fake"] + v["n_real"], "n_fake": v["n_fake"], "n_real": v["n_real"], "auc": v["auc"], "auc_ci95": v["auc_ci95"], "bal_acc": float("nan"), "metadata_auc_cv": v["metadata_only_auc"]}
out = {"run": "p36_long_s0 (12,000-step run of the final configuration, seed 0, single seed; the 6,000-step three-seed table is in reports/m35-layer1-final-results.md)",
       "best_step": c["best_step"], "best": c["best"], "sets": sets}
(REPO / "reports/data/m39_card_results.json").write_text(json.dumps(out, indent=1))
print(len(sets), "sets")
