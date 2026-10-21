"""Summarise the m16 GPU slow-mode conditions: per-condition metrics table (markdown + json) and PNG plots.

python scripts/m16_analyze.py c1_baseline c2_bestperf c3_duty c4_batch2 [--out reports/data/m16_conditions.json]
Inputs per condition <c>: <data_root>/runs/m16_<c>/log.jsonl (step log with "t") and <data_root>/scratch/bench/m16/<c>_gpu.csv (10 s monitor).
Slow mode = a step whose images/s is below SLOW_FRAC x the condition's fast-mode reference (the 90th percentile of img/s).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("C:/dfd-data")
SLOW_FRAC = 0.5


def load(c: str):
    run = "m16_c5_endurance" if c.startswith("c5") else f"m16_{c}"
    rows = [json.loads(l) for l in open(ROOT / "runs" / run / "log.jsonl") if l.strip()]
    steps = pd.DataFrame([r for r in rows if "step" in r])
    if c.startswith("c5"):  # steps 501-565 were logged before the kill and again after the resume; keep the resumed record
        steps = steps.drop_duplicates("step", keep="last").sort_values("t").reset_index(drop=True)
    pauses = [r for r in rows if r.get("event") == "pause"]
    g = pd.read_csv(ROOT / "scratch" / "bench" / "m16" / f"{c}_gpu.csv")
    g["time"] = pd.to_datetime(g["timestamp"], format="%Y/%m/%d %H:%M:%S.%f")
    g["t"] = g["time"].astype("int64") / 1e9 - 0  # local clock seconds; aligned below using step timestamps
    for k in ("sm_mhz", "mem_mhz", "power_w", "gpu_temp_c", "gpu_util_pct", "cpu_util_pct", "acpi_zone_c"):
        g[k] = pd.to_numeric(g[k], errors="coerce")
    return steps, pauses, g


def summarise(c: str):
    steps, pauses, g = load(c)
    t0 = steps["t"].iloc[0] - steps["step_s"].iloc[0]
    steps["rel"] = steps["t"] - t0
    ips = steps["images_per_s"]
    ref = float(np.percentile(ips, 90))
    slow = ips < SLOW_FRAC * ref
    wsec = steps["step_s"]
    # wall-time-weighted fraction of compute time in slow mode (pauses excluded)
    frac_time = float(wsec[slow].sum() / wsec.sum())
    # the monitor timestamps are local time; map to the trainer's epoch clock through the offset of the first sample
    run = g[g["gpu_util_pct"] > 0].copy()
    # restrict monitor samples to the training window using utilisation + order: use the whole busy part of the CSV
    thr = g["throttle_active"].astype(str)
    reasons = {k: int((g[k].astype(str) == "Active").sum()) for k in ("sw_power_cap", "hw_slowdown", "sw_thermal", "hw_thermal", "hw_power_brake")}
    n = len(run)
    out = {
        "condition": c, "steps": int(len(steps)), "train_wall_s": float(steps["rel"].iloc[-1]), "pauses": len(pauses),
        "fast_ref_img_s_p90": round(ref, 2), "slow_frac_of_compute_time": round(frac_time, 3),
        "slow_steps_frac": round(float(slow.mean()), 3),
        "img_s_mean_compute": round(float(ips.mean()), 2), "img_s_median_compute": round(float(ips.median()), 2),
        "img_s_sustained_wall": round(float(steps["images_per_s"].mul(steps["step_s"]).sum() / steps["rel"].iloc[-1]), 2),  # images / wall s incl. pauses
        "power_w_mean_busy": round(float(run["power_w"].mean()), 1), "gpu_temp_c_max": float(g["gpu_temp_c"].max()),
        "sm_mhz_mean_busy": round(float(run["sm_mhz"].mean())), "acpi_zone_c_max": float(g["acpi_zone_c"].max()),
        "cpu_util_pct_mean_busy": round(float(run["cpu_util_pct"].mean()), 1),
        "monitor_samples_busy": n, "throttle_samples_active": reasons,
        "throttle_hex_values_seen": sorted(set(thr)),
    }
    return out, steps, g, slow


def main():
    conds = [a for a in sys.argv[1:] if not a.startswith("--")]
    res, data = {}, {}
    for c in conds:
        o, s, g, sl = summarise(c)
        res[c], data[c] = o, (s, g, sl)
    out = REPO / "reports" / "data" / "m16_conditions.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    fig_dir = REPO / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=False)
    for c, (s, g, sl) in data.items():
        ax[0].plot(s["rel"] / 60, s["images_per_s"].rolling(10, min_periods=1).median(), label=c)
        gt = (g["time"] - g["time"].iloc[0]).dt.total_seconds() / 60
        ax[1].plot(gt, g["sm_mhz"], label=c)
        ax[2].plot(gt, g["power_w"], label=c)
        ax[3].plot(gt, g["gpu_temp_c"], label=c)
    for a, yl in zip(ax, ["img/s (rolling median of 10 steps)", "SM clock (MHz)", "GPU power (W)", "GPU temperature (C)"]):
        a.set_ylabel(yl); a.set_xlabel("minutes since start"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "m16_conditions_timeseries.png", dpi=110)
    print("wrote", fig_dir / "m16_conditions_timeseries.png")


if __name__ == "__main__":
    main()
