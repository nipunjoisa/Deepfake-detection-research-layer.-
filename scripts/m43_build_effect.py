"""P43: encoder-build effect on scores. 400 CoCoVideo test videos (200 real, 200 fake, spread over the 13 generators; seed 0), frozen layer1_v1 checkpoint, fp32 MPS.
(a) FRESH r2 build on this machine (dfd.infer.video.load_pixels, local ffmpeg) vs (b) the STORED r2 master (pixels_n2 png in the data root).
python scripts/m43_build_effect.py -> reports/data/m43_ids.json, reports/data/m43_results.json, reports/data/m43_scores.csv (ids, logits only)
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts"))
from cocovideo_floor import cocovideo_r2  # noqa: E402
from dfd.data.sampler import decode_pixels  # noqa: E402
from dfd.eval.paired import paired_bootstrap  # noqa: E402
from dfd.export.layer1 import embed_and_logit, load_classifier  # noqa: E402
from dfd.infer.predict import pixels_to_tensor  # noqa: E402
from dfd.infer.video import load_pixels  # noqa: E402
from dfd.train.metrics import auc  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
CKPT = ROOT / "frozen/layer1_v1/best.pt"
RAW = ROOT / "raw/cocovideo/CoCoVideo-26K_extracted"
THR = 1.9634206295013428


def pick(df, k, rng):
    """k videos spread over the generators as evenly as possible (round-robin over a shuffled order inside each generator)."""
    g = {n: list(rng.permutation(d.sample_id.values)) for n, d in df.groupby("gen")}
    out = []
    while len(out) < k:
        for n in sorted(g):
            if g[n] and len(out) < k:
                out.append(g[n].pop())
    return out


def main():
    m = cocovideo_r2(); t = m[m.split == "test"]
    rng = np.random.default_rng(0)
    ids = {"real": pick(t[t.label == "real"], 200, rng), "fake": pick(t[t.label == "fake"], 200, rng)}
    sel = m[m.sample_id.isin(ids["real"] + ids["fake"])].copy()
    assert len(sel) == 400
    (REPO / "reports/data/m43_ids.json").write_text(json.dumps({"seed": 0, "split": "test", **ids,
        "per_generator_real": sel[sel.label == "real"].gen.value_counts().sort_index().to_dict(), "per_generator_fake": sel[sel.label == "fake"].gen.value_counts().sort_index().to_dict()}, indent=1))
    dev = torch.device("mps"); model, _ = load_classifier(CKPT, dev)
    rows = []
    for i, r in enumerate(sel.itertuples()):
        raw = RAW / r.member_path
        fresh = load_pixels(raw, "r2")["pixels"]
        master = decode_pixels((ROOT / r.pixel_path).read_bytes(), "png")
        lf = float(embed_and_logit(model, pixels_to_tensor(fresh), dev)[1][0]); lm = float(embed_and_logit(model, pixels_to_tensor(master), dev)[1][0])
        rows.append(dict(sample_id=r.sample_id, label=r.label, gen=r.gen, cluster=r.pair_id if isinstance(r.pair_id, str) else r.sample_id, logit_fresh=lf, logit_master=lm,
                         pixels_equal=bool(np.array_equal(fresh, master)), max_pixel_diff=int(np.abs(fresh.astype(int) - master.astype(int)).max())))
        if i % 50 == 0:
            print(i, rows[-1]["logit_fresh"], rows[-1]["logit_master"], flush=True)
    d = pd.DataFrame(rows); d.to_csv(REPO / "reports/data/m43_scores.csv", index=False)
    res = {"n": len(d), "threshold": THR, "n_pixels_identical": int(d.pixels_equal.sum())}
    for name, s in (("all", d), ("real", d[d.label == "real"]), ("fake", d[d.label == "fake"])):
        diff = (s.logit_fresh - s.logit_master).values
        res[name] = {"n": len(s), "diff_mean": float(diff.mean()), "diff_std": float(diff.std(ddof=1)), "diff_p5": float(np.percentile(diff, 5)), "diff_p50": float(np.percentile(diff, 50)),
                     "diff_p95": float(np.percentile(diff, 95)), "diff_max_abs": float(np.abs(diff).max()), "flips": int(((s.logit_fresh > THR) != (s.logit_master > THR)).sum()),
                     "fake_rate_fresh": float((s.logit_fresh > THR).mean()), "fake_rate_master": float((s.logit_master > THR).mean())}
    y = (d.label == "fake").astype(int).values
    res["auc"] = paired_bootstrap(y, d.logit_fresh.values, d.logit_master.values, d.cluster.values, n=1000, seed=0)
    res["n_pixel_unequal"] = int((~d.pixels_equal).sum()); res["max_pixel_diff_overall"] = int(d.max_pixel_diff.max())
    (REPO / "reports/data/m43_results.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
