"""Part C figure: loss vs step (killed run and resumed run overlaid) and img/s over the run."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("C:/dfd-data/runs/m16_c5_endurance")
rows = [r for r in map(json.loads, open(root / "log.jsonl")) if "step" in r]
k = next(i for i in range(1, len(rows)) if rows[i]["step"] <= rows[i - 1]["step"])
a, b = rows[:k], rows[k:]
fig, ax = plt.subplots(2, 1, figsize=(10, 6.5))
ax[0].plot([r["step"] for r in a], [r["loss"] for r in a], lw=3, alpha=.5, label="before kill (steps 1-%d)" % a[-1]["step"])
ax[0].plot([r["step"] for r in b], [r["loss"] for r in b], lw=1, label="after resume (from ckpt %d)" % (b[0]["step"] - 1))
ax[0].axvline(b[0]["step"], color="k", ls=":"); ax[0].set_xlabel("step"); ax[0].set_ylabel("train loss"); ax[0].legend(); ax[0].grid(alpha=.3)
t0 = a[0]["t"] - a[0]["step_s"]
for seg, lab in ((a, "before kill"), (b, "after resume")):
    ax[1].plot([(r["t"] - t0) / 60 for r in seg], [r["images_per_s"] for r in seg], ".", ms=2, label=lab)
ax[1].set_xlabel("minutes since start (kill gap included)"); ax[1].set_ylabel("img/s per step"); ax[1].legend(); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig("reports/figures/m16_endurance.png", dpi=110); print("ok")
