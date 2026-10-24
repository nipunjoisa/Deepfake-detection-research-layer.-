"""m25: speed and GPU-mode summary of the three ablation runs -> reports/data/m25_speed.json (+ prints a table).

python scripts/m25_speed.py m25_ln m25_effort m25_devfd
For each run: steps, attempts (retries) from the retry log, training wall time (first to last step timestamp, minus validation pauses
is NOT subtracted), mean / median img/s over steps (compute only), fast-mode reference (90th percentile img/s), the share of steps and
of compute time in slow mode (img/s below half of the common fast reference 23.5), and from the 10 s GPU monitor: share of busy samples at
power < 45 W (slow mode, as in reports/m16-asus-gpu-diagnosis.md), mean power, max GPU temperature.
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("C:/dfd-data/r2_subset")
BENCH = Path("C:/dfd-data/scratch/bench/m25")


def main(names):
    out = {}
    for n in names:
        rows = [r for r in map(json.loads, open(ROOT / "runs" / n / "log.jsonl")) if "step" in r]
        by = {}
        for r in rows:                                     # a resumed run re-logs steps after the last checkpoint: keep the last record
            by[r["step"]] = r
        st = [by[k] for k in sorted(by)]
        ips = np.array([r["images_per_s"] for r in st]); ss = np.array([r["step_s"] for r in st])
        p90 = float(np.percentile(ips, 90))              # per-run 90th percentile (equals the slow-mode rate when a run never left slow mode)
        FAST_REF = 23.5                                    # fast-mode img/s of this machine at 4 clips (reports/m16, m20): common reference for all runs
        slow = ips < 0.5 * FAST_REF
        wall = (st[-1]["t"] - (st[0]["t"] - st[0]["step_s"]))
        o = {"steps": len(st), "trainable": st[0]["trainable"], "wall_min_incl_validation": round(wall / 60, 1),
             "compute_min": round(float(ss.sum()) / 60, 1), "img_s_mean": round(float(ips.mean()), 2), "img_s_median": round(float(np.median(ips)), 2),
             "fast_reference_img_s_p90": round(p90, 2), "slow_steps_share": round(float(slow.mean()), 3),
             "slow_compute_time_min": round(float(ss[slow].sum()) / 60, 1), "slow_compute_time_share": round(float(ss[slow].sum() / ss.sum()), 3),
             "images_per_wall_s_incl_validation": round(float((ips * ss).sum() / wall), 2), "vram_peak_mib": max(r["vram_peak_mib"] for r in st if r["vram_peak_mib"] is not None)}
        rl = BENCH / f"{n}_retries.log"
        o["attempts"] = sum(1 for l in open(rl, encoding="utf-16") if re.search(r"attempt \d+:", l)) if rl.exists() else None
        csv = BENCH / f"{n}_gpu.csv"
        if csv.exists():
            g = pd.read_csv(csv)
            for k in ("power_w", "gpu_temp_c", "gpu_util_pct", "sm_mhz"):
                g[k] = pd.to_numeric(g[k], errors="coerce")
            b = g[g.gpu_util_pct > 30]
            o["gpu_monitor"] = {"busy_samples": int(len(b)), "slow_power_share": round(float((b.power_w < 45).mean()), 3), "mean_power_w": round(float(b.power_w.mean()), 1),
                                "max_temp_c": float(g.gpu_temp_c.max()), "sw_power_cap_samples": int((g.sw_power_cap.astype(str) == "Active").sum())}
        out[n] = o
    (REPO / "reports" / "data" / "m25_speed.json").write_text(json.dumps(out, indent=1))
    for n, o in out.items():
        print(n, json.dumps(o))


if __name__ == "__main__":
    main(sys.argv[1:])
