"""P38 step 4 (B): run `python -m dfd.infer` on the 800 staged videos and compare with the evaluation scores and the stored r2 pixel masters.

python scripts/p38_infer_check.py --run p33_G_effort [--skip-infer] -> reports/data/m38_infer_check.json
For every video: tool logit vs the cached evaluation logit of the same video (max / mean absolute difference per group), tool decision and p_fake vs the
sidecar applied to the evaluation logit (decision agreement), and the re-encoded 8-frame pixels from dfd.infer.video.load_pixels vs the stored r2 master
(bitwise equality, PSNR). Same machine and same ffmpeg build as the masters: the acceptance rule of dfd.infer.equiv is bitwise equality.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.sampler import decode_pixels  # noqa: E402
from dfd.infer.video import load_pixels, psnr  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
OUT = ROOT / "scratch" / "p38_infer_test"
PRED = {"genvidbench": "a_test_seen_n2", "cocovideo": "xd_coco_r2", "df26": "xd_df26_r2", "ffpp_df40": "face_r2"}
MAN = {"genvidbench": "n2.parquet", "ffpp_df40": "n2.parquet", "cocovideo": "cocovideo_r2.parquet", "df26": "df26_r2.parquet"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--skip-infer", action="store_true"); ap.add_argument("--tag", default="m38"); a = ap.parse_args()
    ckpt = ROOT / "runs" / a.run / "best.pt"
    sel = pd.read_csv(OUT / "selection.csv")
    side = json.loads(Path(str(ckpt) + ".layer1.json").read_text())
    T, thr = side["temperature"], side["threshold_logit"]
    res = {"run": a.run, "checkpoint_sha256": side["checkpoint_sha256"], "temperature": T, "threshold_logit": thr, "groups": {}}
    for g in PRED:
        out_json = OUT / f"infer_{g}.json"
        if not a.skip_infer:
            t0 = time.time()
            r = subprocess.run([sys.executable, "-m", "dfd.infer", str(OUT / g), "--checkpoint", str(ckpt), "--out", str(out_json), "--log", str(OUT / f"infer_{g}.log")],
                               capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(REPO / "src")})
            print(g, "exit", r.returncode, f"{time.time() - t0:.0f}s", r.stderr[-300:], flush=True)
        tool = json.loads(out_json.read_text())
        tr = {Path(x["video"]).name: x for x in tool["results"]}
        s = sel[sel.group == g].copy()
        ev = pd.read_parquet(ROOT / "runs" / a.run / "preds" / f"{PRED[g]}.parquet").set_index("sample_id")
        man = pd.read_parquet(ROOT / "manifests" / MAN[g], columns=["sample_id", "pixel_path"]).set_index("sample_id")
        rows = []
        for r in s.itertuples():
            t = tr.get(Path(r.file).name)
            if t is None or t["status"] != "ok":
                rows.append(dict(file=r.file, status="missing/error")); continue
            e = float(ev.loc[r.sample_id, "logit"])
            px = load_pixels(OUT / r.file, "r2")["pixels"]
            master = decode_pixels((ROOT / man.loc[r.sample_id, "pixel_path"]).read_bytes(), "png")
            rows.append(dict(file=r.file, status="ok", tool_logit=t["logit"], eval_logit=e, dlogit=abs(t["logit"] - e), tool_decision=t["decision"], eval_decision="fake" if e > thr else "real",
                             tool_p_fake=t["p_fake"], eval_p_fake=1 / (1 + np.exp(-e / T)), bitwise=bool(np.array_equal(px, master)), psnr=psnr(px, master), warnings=len(t["warnings"]), label=r.label))
        d = pd.DataFrame(rows); ok = d[d.status == "ok"]
        res["groups"][g] = {"n_selected": len(s), "n_ok": len(ok), "max_abs_logit_diff": float(ok.dlogit.max()), "mean_abs_logit_diff": float(ok.dlogit.mean()),
                            "max_abs_p_fake_diff": float((ok.tool_p_fake - ok.eval_p_fake).abs().max()), "decision_agreement": float((ok.tool_decision == ok.eval_decision).mean()),
                            "pixels_bitwise_equal": int(ok.bitwise.sum()), "psnr_min_db": float(ok.psnr.replace(np.inf, np.nan).min()) if (~ok.bitwise).any() else None,
                            "n_with_warnings": int((ok.warnings > 0).sum()), "tool_decision_fake_share": float((ok.tool_decision == "fake").mean())}
        d.to_csv(OUT / f"compare_{g}.csv", index=False)
        print(g, json.dumps(res["groups"][g]), flush=True)
    allok = pd.concat([pd.read_csv(OUT / f"compare_{g}.csv") for g in PRED]); allok = allok[allok.status == "ok"]
    res["overall"] = {"n_ok": len(allok), "max_abs_logit_diff": float(allok.dlogit.max()), "pixels_bitwise_equal": int(allok.bitwise.sum()), "decision_agreement": float((allok.tool_decision == allok.eval_decision).mean())}
    (REPO / "reports" / "data" / f"{a.tag}_infer_check.json").write_text(json.dumps(res, indent=1, default=float)); print(res["overall"])


if __name__ == "__main__":
    main()
