"""Part C continuity check: after a kill and resume the log holds the re-run steps twice (before the kill and after the resume).

python scripts/m16_continuity.py <run_name>  ->  reports/data/m16_endurance.json
Compares the loss of every step that was logged both before and after the kill (tolerance 1e-5, CUDA), and the sustained img/s.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path("C:/dfd-data")
REPO = Path(__file__).resolve().parents[1]


def main(name: str):
    rows = [json.loads(l) for l in open(ROOT / "runs" / name / "log.jsonl") if l.strip()]
    steps = [r for r in rows if "step" in r]
    seen, first, second = {}, {}, {}
    kill_idx = None
    prev = 0
    for i, r in enumerate(steps):
        if r["step"] <= prev and kill_idx is None:
            kill_idx = i  # first record after the resume (step number went backwards)
        prev = r["step"]
    before, after = steps[:kill_idx], steps[kill_idx:]
    b = {r["step"]: r for r in before}
    a = {r["step"]: r for r in after}
    overlap = sorted(set(b) & set(a))
    diffs = [abs(b[s]["loss"] - a[s]["loss"]) for s in overlap]
    # the stream is a pure function of (seed, step): sample ids must match too
    sl = [json.loads(l) for l in open(ROOT / "runs" / name / "samples.jsonl") if l.strip()]
    occ: dict[int, list] = {}
    for r in sl:
        occ.setdefault(r["step"], []).append((r["sample_id"], r["seed"], json.dumps(r["degradation"], sort_keys=True)))
    # a re-run step appears twice in samples.jsonl: 4 clips x 8 frames-worth of rows per occurrence, so split in half
    same_stream = all(v[:len(v) // 2] == v[len(v) // 2:] for s, v in occ.items() if s in overlap)
    out = {
        "run": name, "records": len(steps), "last_step_before_kill": before[-1]["step"], "first_step_after_resume": after[0]["step"],
        "resumed_from_ckpt_step": after[0]["step"] - 1, "steps_rerun_after_resume": len(overlap),
        "max_abs_loss_diff_on_rerun_steps": max(diffs) if diffs else None, "tolerance": 1e-5,
        "within_tolerance": bool(diffs) and max(diffs) <= 1e-5,
        "n_steps_bitwise_equal": sum(1 for d in diffs if d == 0.0),
        "unique_steps": len(set(b) | set(a)),
        "rerun_steps_same_samples_seeds_degradations": same_stream,
        "median_img_s_compute": statistics.median([r["images_per_s"] for r in steps]),
        "mean_img_s_compute": statistics.fmean([r["images_per_s"] for r in steps]),
        "ckpt_files": sorted(p.name for p in (ROOT / "runs" / name).glob("ckpt_*.pt")),
    }
    # sustained img/s over the whole logged wall span (counting each executed step once, including re-run steps), excluding the kill gap
    wall_before = before[-1]["t"] - (before[0]["t"] - before[0]["step_s"])
    wall_after = after[-1]["t"] - (after[0]["t"] - after[0]["step_s"])
    imgs = sum(r["images_per_s"] * r["step_s"] for r in steps)
    out["train_wall_min_before_kill"] = round(wall_before / 60, 1)
    out["train_wall_min_after_resume"] = round(wall_after / 60, 1)
    out["sustained_img_s_over_run"] = round(imgs / (wall_before + wall_after), 2)
    (REPO / "reports" / "data" / "m16_endurance.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "m16_c5_endurance")
