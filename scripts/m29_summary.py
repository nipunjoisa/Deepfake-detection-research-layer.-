"""m29: aggregate the PEFT-control runs (and the m25 runs they extend) -> reports/data/m29_summary.json and a printed table.

python scripts/m29_summary.py
Per run: trainable parameters, best validation AUC, the three evaluation sets (AUC + 95% CI from reports/data/m25_eval_<run>.json),
GPU slow-mode share (steps and compute time below half of the common fast reference 23.5 img/s; monitor power < 45 W share when a
monitor CSV exists). Per variant: seeds available, mean and range across seeds. Paired bootstrap (1,000 resamples, seed 0) of the AUC
difference between seed-0 variants on the SAME test videos from the cached logits (test-sample noise only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.train.metrics import auc  # noqa: E402

RUNS_ROOT = Path("C:/dfd-data/r2_subset/runs")
BENCH = [Path("C:/dfd-data/scratch/bench/m25"), Path("C:/dfd-data/scratch/bench/m29")]
SETS = {"a": ("a_test_seen_3k", "test_seen 3,000"), "b": ("b_holdout", "hold-out 5,341"), "c": ("c_balanced_3k", "balanced 3,000")}
# variant -> list of (seed, run name)
VARIANTS = {
    "LayerNorm-only (lr 1e-4)": [(0, "m25_ln"), (1, "m29_ln_s1"), (2, "m29_ln_s2")],
    "Effort/SVD lr 1e-4": [(0, "m25_effort")],
    "Effort/SVD lr 1e-3": [(0, "m29_effort_lr1e-3"), (1, "m29_effort_s1"), (2, "m29_effort_s2")],
    "DevFD default (rank 8, 12 blocks, lr 1e-4)": [(0, "m25_devfd"), (1, "m29_devfd_s1"), (2, "m29_devfd_s2")],
    "DevFD capacity-matched (rank 1, blocks 7-11, lr 1e-4)": [(0, "m29_devfd_matched")],
}
PAIRS = [("Effort lr1e-3 - LayerNorm", "m29_effort_lr1e-3", "m25_ln"), ("Effort lr1e-4 - LayerNorm", "m25_effort", "m25_ln"),
         ("DevFD matched - LayerNorm", "m29_devfd_matched", "m25_ln"), ("DevFD matched - Effort lr1e-3", "m29_devfd_matched", "m29_effort_lr1e-3"),
         ("DevFD default - Effort lr1e-3", "m25_devfd", "m29_effort_lr1e-3"), ("DevFD default - DevFD matched", "m25_devfd", "m29_devfd_matched"),
         ("DevFD default - LayerNorm", "m25_devfd", "m25_ln")]


def run_info(run: str) -> dict | None:
    ev = REPO / "reports" / "data" / f"m25_eval_{run}.json"
    if not ev.exists():
        return None
    e = json.loads(ev.read_text())
    rows = [r for r in map(json.loads, open(RUNS_ROOT / run / "log.jsonl")) if "step" in r]
    by = {r["step"]: r for r in rows}
    st = [by[k] for k in sorted(by)]
    ips = np.array([r["images_per_s"] for r in st]); ss = np.array([r["step_s"] for r in st])
    slow = ips < 0.5 * 23.5
    o = {"run": run, "trainable": st[0]["trainable"], "seed": st[0]["seed"], "best_val_auc": e["best"]["val_auc"], "best_step": e["best"]["step"],
         "sets": {k: {"auc": e["sets"][v[0]]["auc"], "ci": e["sets"][v[0]]["auc_ci95"], "n": e["sets"][v[0]]["n"], "meta_auc": e["sets"][v[0]]["metadata_auc_cv"]} for k, v in SETS.items()},
         "steps_in_slow_mode": round(float(slow.mean()), 3), "compute_time_in_slow_mode": round(float(ss[slow].sum() / ss.sum()), 3),
         "train_wall_min": round((st[-1]["t"] - st[0]["t"] + st[0]["step_s"]) / 60, 1), "img_s_median": round(float(np.median(ips)), 2)}
    for b in BENCH:
        csv = b / f"{run}_gpu.csv"
        if csv.exists():
            g = pd.read_csv(csv)
            for k in ("power_w", "gpu_util_pct"):
                g[k] = pd.to_numeric(g[k], errors="coerce")
            bz = g[g.gpu_util_pct > 30]
            if len(bz):
                o["monitor_slow_power_share"] = round(float((bz.power_w < 45).mean()), 3)
    return o


def paired(a: str, b: str) -> dict:
    out = {}
    for k, (f, _) in SETS.items():
        pa = pd.read_parquet(RUNS_ROOT / a / "preds" / f"{f}.parquet").set_index("sample_id")
        pb = pd.read_parquet(RUNS_ROOT / b / "preds" / f"{f}.parquet").set_index("sample_id")
        ids = pa.index.intersection(pb.index)
        y, sa, sb = pa.loc[ids].label.values, pa.loc[ids].logit.values, pb.loc[ids].logit.values
        rng = np.random.default_rng(0)
        d = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if y[i].min() != y[i].max():
                d.append(auc(y[i], sa[i]) - auc(y[i], sb[i]))
        out[k] = {"delta": round(float(auc(y, sa) - auc(y, sb)), 4), "ci95": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}
    return out


def main():
    res = {"runs": {}, "variants": {}, "paired": {}}
    for vname, runs in VARIANTS.items():
        infos = [(sd, run_info(r)) for sd, r in runs]
        infos = [(sd, i) for sd, i in infos if i is not None]
        for _, i in infos:
            res["runs"][i["run"]] = i
        if not infos:
            continue
        v = {"trainable": infos[0][1]["trainable"], "seeds": [sd for sd, _ in infos], "runs": [i["run"] for _, i in infos], "per_seed": {}, "mean": {}, "range": {}}
        for k in SETS:
            vals = [i["sets"][k]["auc"] for _, i in infos]
            v["per_seed"][k] = {str(sd): round(i["sets"][k]["auc"], 4) for sd, i in infos}
            v["mean"][k] = round(float(np.mean(vals)), 4); v["range"][k] = [round(min(vals), 4), round(max(vals), 4)]
        vals = [i["best_val_auc"] for _, i in infos]
        v["val_auc"] = {"per_seed": {str(sd): round(i["best_val_auc"], 4) for sd, i in infos}, "mean": round(float(np.mean(vals)), 4), "range": [round(min(vals), 4), round(max(vals), 4)]}
        res["variants"][vname] = v
    for name, a, b in PAIRS:
        if (REPO / "reports" / "data" / f"m25_eval_{a}.json").exists() and (REPO / "reports" / "data" / f"m25_eval_{b}.json").exists():
            res["paired"][name] = paired(a, b)
    (REPO / "reports" / "data" / "m29_summary.json").write_text(json.dumps(res, indent=1))
    for vname, v in res["variants"].items():
        print(vname, v["trainable"], "seeds", v["seeds"], "val", v["val_auc"]["per_seed"])
        for k in SETS:
            print("   ", SETS[k][1], "per-seed", v["per_seed"][k], "mean", v["mean"][k], "range", v["range"][k])
    for n, p in res["paired"].items():
        print(n, {k: (x["delta"], x["ci95"]) for k, x in p.items()})
    for r, i in res["runs"].items():
        print(r, "slow steps", i["steps_in_slow_mode"], "slow compute", i["compute_time_in_slow_mode"], "monitor", i.get("monitor_slow_power_share"), "wall_min", i["train_wall_min"], "median img/s", i["img_s_median"])


if __name__ == "__main__":
    main()
