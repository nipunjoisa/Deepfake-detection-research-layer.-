"""P39: the m40 table (6 sets x {6k seed 0, 1, 2, mean, range, 12k single seed}) from reports/data/m35_agg.json and m39_card_results.json -> reports/data/m40_table.md"""
import json
from pathlib import Path

RD = Path(__file__).resolve().parents[1] / "reports" / "data"
agg = json.loads((RD / "m35_agg.json").read_text()); c = json.loads((RD / "m39_card_results.json").read_text())["sets"]
rows = [("GenVidBench test_seen, r2", "GenVidBench test_seen r2", "a_test_seen_n2"), ("GenVidBench Mora hold-out, r2", "GenVidBench Mora hold-out r2", "b_holdout_n2"),
        ("CoCoVideo test, r2 (seen)", "CoCoVideo test r2 (seen)", "cocovideo_test_r2"), ("CoCoVideo Jimeng hold-out, r2", "CoCoVideo Jimeng hold-out r2", "cocovideo_jimeng_holdout_r2"),
        ("face test_seen, r2", "face test_seen r2", "face_a_test_seen_r2"), ("face simswap hold-out, r2", "face simswap hold-out r2", "face_b_holdout_r2")]
extra = [("GenVidBench Mora hold-out, r1", "GenVidBench Mora hold-out r1", "b_holdout_r1"), ("CoCoVideo Jimeng hold-out, r1", "CoCoVideo Jimeng hold-out r1", "cocovideo_jimeng_holdout_r1"),
         ("DF26 open-weight pooled, r2", "DF26 open-weight pooled r2", "df26_open_weight_pooled_r2"), ("DF26 closed-source pooled, r2", "DF26 closed-source pooled r2", "df26_closed_source_pooled_r2")]
H = ["| set | 6k seed 0 | 6k seed 1 | 6k seed 2 | 6k mean | 6k range (min to max) | 12k, 1 seed [95% CI] | 12k − 6k mean |", "|---|---|---|---|---|---|---|---|"]
def line(lab, k6, k12):
    a = agg[k6]; v = c[k12]; ci = v["auc_ci95"]
    return f"| {lab} | " + " | ".join(f"{x:.3f}" for x in a["auc"]) + f" | {a['mean']:.3f} | {a['min']:.3f} to {a['max']:.3f} | {v['auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {v['auc'] - a['mean']:+.3f} |"
L = ["**The six sets**", ""] + H + [line(*r) for r in rows] + ["", "**Further sets (same sources)**", ""] + H + [line(*r) for r in extra]
(RD / "m40_table.md").write_text("\n".join(L) + "\n"); print("\n".join(L))
