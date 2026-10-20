"""split_iid for GenVidBench r1 (80/10/10 train/val/test, grouped so nothing leaks; 6.7m = eval_only).

python scripts/make_splits.py [--manifest manifests/genvidbench_r1.parquet] [--seed 20261020]
Groups:
  Pair2  : pair_id (gvb_p2_<HD-VG index>): the real HD-VG clip and its CogVideo/Mora/MuseV/SVD fakes stay together.
  Pair1 fakes: the VidProM prompt UUID in the file name (<gen>-<uuid>.mp4), shared by ModelScope/Pika/T2V-Zero/VC2.
  Pair1 reals (Vript): the YouTube source video (<YouTubeID>-Scene-NNN), so scenes cut from one video stay together.
  6.7m   : split_iid = eval_only.
Within each of the three pools (Pair1 fakes, Vript, Pair2) groups are shuffled with the seed and assigned to
train/val/test by cumulative video count (80/10/10). Output (in git): splits/genvidbench_r1_split_iid.csv.gz
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
OUT = Path(__file__).resolve().parents[1] / "splits" / "genvidbench_r1_split_iid.csv.gz"


def group_id(r) -> str:
    name = Path(r.member_path).name
    if r.pair == "Pair2":
        return r.pair_id
    if r.pair == "Pair1" and r.label == "fake":
        return "p1prompt:" + name.split("-", 1)[1].removesuffix(".mp4")
    if r.pair == "Pair1":
        return "vript:" + name.rsplit("-Scene-", 1)[0]
    return "6.7m:" + r.sample_id


def assign(df: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    sizes = df.groupby("group_id").size()
    order = sizes.index.values[rng.permutation(len(sizes))]
    cum = sizes.loc[order].cumsum() / sizes.sum()
    lab = np.where(cum <= 0.8, "train", np.where(cum <= 0.9, "val", "test"))
    return df.group_id.map(dict(zip(order, lab)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default=str(ROOT / "manifests" / "genvidbench_r1.parquet"))
    ap.add_argument("--seed", type=int, default=20261020)
    a = ap.parse_args()
    m = pd.read_parquet(a.manifest, columns=["sample_id", "pair", "label", "generator_or_method", "real_source", "pair_id", "member_path"])
    m["group_id"] = [group_id(r) for r in m.itertuples()]
    m["split_iid"] = "eval_only"
    for k, pool in enumerate([(m.pair == "Pair1") & (m.label == "fake"), (m.pair == "Pair1") & (m.label == "real"), m.pair == "Pair2"]):
        m.loc[pool, "split_iid"] = assign(m[pool], a.seed + k)
    OUT.parent.mkdir(exist_ok=True)
    m[["sample_id", "split_iid", "group_id", "pair", "label", "generator_or_method", "real_source"]].to_csv(OUT, index=False, compression="gzip")
    print(pd.crosstab([m.pair, m.generator_or_method], m.split_iid, margins=True).to_string())
    print("groups crossing splits:", int((m.groupby("group_id").split_iid.nunique() > 1).sum()))


if __name__ == "__main__":
    main()
