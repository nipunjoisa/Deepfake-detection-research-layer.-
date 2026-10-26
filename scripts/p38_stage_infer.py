"""P38 step 4 (staging): 200 raw videos from each of GenVidBench, CoCoVideo, DF26 and FF++/DF40 for the dfd.infer test.

python scripts/p38_stage_infer.py --run p33_G_effort  -> $DFD_DATA_ROOT/scratch/p38_infer_test/<group>/*.mp4 (symlinks or extracted copies) + selection.csv
Every selected video has a cached evaluation score of the run (a_test_seen_n2 / xd_coco_r2 / xd_df26_r2 / face_r2), so the tool can be compared to it.
GenVidBench: 100 fakes from the 7 seen generators (test_seen) + 100 Vript reals (the HD-VG reals sit in a nested 7z that is not extracted).
CoCoVideo: 100 reals + 100 fakes (80 seen-generator test-split fakes + 20 Jimeng). DF26: 100 reals + 100 fakes (40 open-weight, 60 closed-source).
FF++/DF40: 100 FF++ originals + 100 DF40 fakes. Seeded (0); no model is involved in the selection.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
OUT = ROOT / "scratch" / "p38_infer_test"
rng = np.random.default_rng(0)


def pick(df, n):
    return df.sample(n=min(n, len(df)), random_state=0)


def spread(df, col, n):
    """n rows spread as evenly as possible over the values of `col`."""
    g = sorted(df[col].unique()); k = max(n // len(g), 1)
    out = pd.concat([pick(df[df[col] == v], k) for v in g])
    rest = df[~df.sample_id.isin(out.sample_id)]
    return pd.concat([out, pick(rest, n - len(out))]) if len(out) < n else out.head(n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); a = ap.parse_args()
    P = ROOT / "runs" / a.run / "preds"
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet", columns=["sample_id", "label", "generator_or_method", "archive", "member_path", "source_dataset"])
    rows = []
    # GenVidBench
    p = pd.read_parquet(P / "a_test_seen_n2.parquet").merge(n2, on=["sample_id", "label"] if "label" in n2.columns and False else ["sample_id"], suffixes=("_p", ""))
    fk = spread(p[(p.label_p == 1) & (p.source_dataset == "GenVidBench")], "generator_or_method", 100)
    rl = pick(p[(p.label_p == 0) & (p.archive == "Pair1/vript.rar")], 100)
    for r in list(fk.itertuples()) + list(rl.itertuples()):
        rows.append(dict(group="genvidbench", sample_id=r.sample_id, label=r.label, kind="rar", archive=r.archive, member=r.member_path, gen=r.generator_or_method))
    # CoCoVideo
    cm = pd.read_parquet(ROOT / "manifests" / "cocovideo_r2.parquet", columns=["sample_id", "label", "split", "member_path"])
    gen = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "splits" / "holdout_cocovideo_primary.csv")[["sample_id", "gen", "in_holdout"]]
    c = pd.read_parquet(P / "xd_coco_r2.parquet").merge(cm, on="sample_id", suffixes=("_p", "")).merge(gen, on="sample_id")
    fk = pd.concat([spread(c[(c.label == "fake") & (c.split == "test") & ~c.in_holdout], "gen", 80), pick(c[(c.label == "fake") & c.in_holdout], 20)])
    rl = pick(c[(c.label == "real") & (c.split == "test") & ~c.in_holdout], 100)
    for r in list(fk.itertuples()) + list(rl.itertuples()):
        rows.append(dict(group="cocovideo", sample_id=r.sample_id, label=r.label, kind="file", archive="", member=str(ROOT / "raw/cocovideo/CoCoVideo-26K_extracted" / r.member_path), gen=r.gen))
    # DF26
    dm = pd.read_parquet(ROOT / "manifests" / "df26_r2.parquet", columns=["sample_id", "label", "generator_or_method", "member_path", "closed_source"])
    d = pd.read_parquet(P / "xd_df26_r2.parquet").merge(dm, on="sample_id", suffixes=("_p", ""))
    fk = pd.concat([spread(d[(d.label == "fake") & ~d.closed_source.fillna(False).astype(bool)], "generator_or_method", 40),
                    spread(d[(d.label == "fake") & d.closed_source.fillna(False).astype(bool)], "generator_or_method", 60)])
    rl = pick(d[d.label == "real"], 100)
    for r in list(fk.itertuples()) + list(rl.itertuples()):
        rows.append(dict(group="df26", sample_id=r.sample_id, label=r.label, kind="file", archive="", member=str(ROOT / "raw/df26" / r.member_path), gen=r.generator_or_method))
    # FF++ / DF40
    f = pd.read_parquet(P / "face_r2.parquet").merge(n2, on="sample_id", suffixes=("_p", ""))
    fk = spread(f[(f.label_p == 1) & (f.source_dataset == "DF40")], "generator_or_method", 100)
    rl = pick(f[(f.label_p == 0) & (f.source_dataset == "ffpp")], 100)
    for r in list(fk.itertuples()):
        rows.append(dict(group="ffpp_df40", sample_id=r.sample_id, label="fake", kind="zip", archive=r.archive, member=r.member_path, gen=r.generator_or_method))
    for r in list(rl.itertuples()):
        rows.append(dict(group="ffpp_df40", sample_id=r.sample_id, label="real", kind="file", archive="", member=str(ROOT / "raw/ffpp" / r.member_path), gen="ffpp_original"))
    sel = pd.DataFrame(rows)
    sel["i"] = sel.groupby("group").cumcount()
    sel["file"] = [f"{g}/{g}_{i:03d}_{l}.mp4" for g, i, l in zip(sel.group, sel.i, sel.label)]
    for g in sel.group.unique():
        (OUT / g).mkdir(parents=True, exist_ok=True)
    tmp = OUT / "_x"; tmp.mkdir(exist_ok=True)
    for r in sel.itertuples():
        dst = OUT / r.file
        if dst.exists() or dst.is_symlink():
            continue
        if r.kind == "file":
            assert Path(r.member).is_file(), r.member
            dst.symlink_to(r.member)
        elif r.kind == "rar":
            d = tmp / f"e{r.Index}"
            subprocess.run(["unar", "-q", "-o", str(d), str(ROOT / "raw/genvidbench/GenVidBench" / r.archive), r.member], check=True, capture_output=True)
            got = [x for x in d.rglob("*") if x.is_file()]
            assert len(got) == 1, (r.member, got)
            got[0].replace(dst)
        else:
            with zipfile.ZipFile(ROOT / "raw/df40_hf" / r.archive) as z:
                dst.write_bytes(z.read(r.member))
    sel.drop(columns=["i"]).to_csv(OUT / "selection.csv", index=False)
    print(sel.groupby(["group", "label"]).size().unstack().to_string())


if __name__ == "__main__":
    main()
