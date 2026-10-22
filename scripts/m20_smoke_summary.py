"""m20 step 4: summarise the 200-step PEFT smoke runs (loss windows, trainable parameters, img/s, VRAM) and plot the loss curves.

python scripts/m20_smoke_summary.py ln_lr1e-3 eff_shared eff_paper dev_shared dev_paper
Writes reports/data/m20_smoke.json and reports/figures/m20_smoke_loss.png.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
ROOT = Path("C:/dfd-data")
LABEL = {"ln": "LayerNorm-only", "eff": "Effort/SVD", "dev": "DevFD"}


def main(names):
    out = {}
    fig, ax = plt.subplots(1, 1, figsize=(9, 5))
    for n in names:
        rows = [r for r in map(json.loads, open(ROOT / "runs" / f"m20_{n}" / "log.jsonl")) if "step" in r]
        loss = np.array([r["loss"] for r in rows])
        ips = [r["images_per_s"] for r in rows]
        p90 = float(np.percentile(ips, 90))
        slow = [i < 0.5 * p90 for i in ips]
        w = lambda a, b: float(loss[a:b].mean())  # noqa: E731
        cfg_lr = rows[0].get("lr")
        out[n] = {
            "steps": len(rows), "trainable": rows[0]["trainable"], "total": rows[0]["total"], "lr_groups_first_step": cfg_lr,
            "loss_step1": float(loss[0]), "loss_mean_1_20": w(0, 20), "loss_mean_21_100": w(20, 100), "loss_mean_101_180": w(100, 180), "loss_mean_181_200": w(180, 200),
            "loss_min_20step_mean": float(min(loss[i:i + 20].mean() for i in range(0, len(loss) - 19))),
            "img_s_median": statistics.median(ips), "img_s_p90_fast_reference": p90, "slow_steps_fraction": float(np.mean(slow)),
            "step_s_median": statistics.median(r["step_s"] for r in rows), "vram_peak_mib_max": max(r["vram_peak_mib"] for r in rows if r["vram_peak_mib"] is not None),
            "wall_min": (rows[-1]["t"] - rows[0]["t"] + rows[0]["step_s"]) / 60, "nan_losses": int(np.isnan(loss).sum()),
        }
        sm = np.convolve(loss, np.ones(20) / 20, mode="valid")
        ax.plot(range(20, len(loss) + 1), sm, label=f"{n} ({LABEL[n.split('_')[0]]}, {rows[0]['trainable']:,} trainable)")
    ax.set_xlabel("step"); ax.set_ylabel("train loss (20-step mean)"); ax.axhline(np.log(2), color="k", ls=":", lw=1); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(REPO / "reports" / "figures" / "m20_smoke_loss.png", dpi=110)
    (REPO / "reports" / "data" / "m20_smoke.json").write_text(json.dumps(out, indent=1))
    for n, o in out.items():
        print(n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != "lr_groups_first_step"})


if __name__ == "__main__":
    main(sys.argv[1:])
