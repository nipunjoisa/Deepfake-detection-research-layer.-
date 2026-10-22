"""Subset S-N2 for recipe r2 (= r1 + the N2 re-encode) and the full r2 build list.

python scripts/select_s_n2.py          -> splits/s_n2.csv.gz (in git) and $DFD_DATA_ROOT/manifests/n2_build_list.parquet
S-N2 (seed 20261022), GenVidBench labelled only:
  reals: 12,000 Vript (whole YouTube-source groups in random order; the last group taken partly to hit 12,000 exactly;
         a group lies in one project split, so roles are respected) + 8,000 HD-VG-130M;
  fakes: 4,000 per generator (8 x 4,000 = 32,000);
  every video already N2-built in Prompt 20 (manifests/n2eval.parquet, 10,779) is included first, then random fill.
  role = the project split (train / val / test); videos with a constant frame are never train (role excluded_blank);
  the 54 r1 exclusions are not in the manifest at all.
Build list = S-N2 + all FF++ originals (1,000) + all DF40 full-frame fakes (7,567) + 6.7m open world: all Sora, all Kling,
  OpenSora seeded 2,000 (random_state 0, the same draw as scripts/eval_p20.py).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
REPO = Path(__file__).resolve().parents[1]
SEED = 20261022
GENS = ["ModelScope", "Pika", "Text2Video-Zero", "VideoCrafter2", "CogVideo", "Mora", "MuseV", "SVD"]


def pick(pool: pd.DataFrame, must: set, n: int, rng, group_col: str | None = None) -> pd.DataFrame:
    have = pool[pool.sample_id.isin(must)]
    rest = pool[~pool.sample_id.isin(must)]
    need = n - len(have)
    if need <= 0:
        return have
    if group_col is None:
        return pd.concat([have, rest.iloc[rng.permutation(len(rest))[:need]]])
    groups = rest[group_col].unique()
    taken = []
    for g in groups[rng.permutation(len(groups))]:
        rows = rest[rest[group_col] == g]
        taken.append(rows.iloc[:need] if len(rows) > need else rows)
        need -= len(taken[-1])
        if need <= 0:
            break
    return pd.concat([have, *taken])


def main():
    rng = np.random.default_rng(SEED)
    m = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet", columns=["sample_id", "label", "generator_or_method", "pair", "n_constant_frames"])
    s = pd.read_csv(REPO / "splits" / "genvidbench_r1_split_iid.csv.gz", usecols=["sample_id", "split_iid", "group_id"])
    m = m.merge(s, on="sample_id")
    lab = m[m.pair != "6.7m"]
    built = set(pd.read_parquet(ROOT / "manifests" / "n2eval.parquet", columns=["sample_id"]).sample_id)
    parts = [pick(lab[lab.generator_or_method == "Vript"], built, 12000, rng, "group_id"),
             pick(lab[lab.generator_or_method == "HD-VG-130M"], built, 8000, rng)]
    parts += [pick(lab[lab.generator_or_method == g], built, 4000, rng) for g in GENS]
    sn2 = pd.concat(parts)
    assert sn2.sample_id.is_unique
    role = sn2.split_iid.copy()
    role[(sn2.split_iid == "train") & (sn2.n_constant_frames.fillna(0) > 0)] = "excluded_blank"
    out = pd.DataFrame({"video_id": sn2.sample_id, "role": role, "group_id": sn2.group_id, "split_iid": sn2.split_iid, "label": sn2.label,
                        "generator_or_method": sn2.generator_or_method, "pair": sn2.pair, "prebuilt_n2": sn2.sample_id.isin(built)})
    out.to_csv(REPO / "splits" / "s_n2.csv.gz", index=False, compression="gzip")
    # build list
    ff = pd.read_parquet(ROOT / "manifests" / "ffpp_r1.parquet", columns=["sample_id"]); ff["dataset"] = "ffpp"
    df40 = pd.read_parquet(ROOT / "manifests" / "df40_r1.parquet", columns=["sample_id", "framing"])
    df40 = df40[df40.framing == "full_frame"][["sample_id"]]; df40["dataset"] = "DF40"
    six = m[m.pair == "6.7m"]
    six = pd.concat([six[six.generator_or_method != "OpenSora"], six[six.generator_or_method == "OpenSora"].sample(2000, random_state=0)])
    bl = pd.concat([pd.DataFrame({"sample_id": out.video_id, "dataset": "GenVidBench", "part": "S-N2"}),
                    ff.assign(part="ffpp"), df40.assign(part="DF40_full_frame"),
                    pd.DataFrame({"sample_id": six.sample_id, "dataset": "GenVidBench", "part": "6.7m_openworld"})], ignore_index=True)
    bl["prebuilt_n2"] = bl.sample_id.isin(built)
    bl.to_parquet(ROOT / "manifests" / "n2_build_list.parquet", index=False)
    print("S-N2 by stratum and role:\n", pd.crosstab(out.generator_or_method, out.role, margins=True).to_string())
    print("S-N2 total", len(out), "prebuilt", int(out.prebuilt_n2.sum()), "| crossing groups:", int((out[out.role.isin(["train", "val", "test"])].groupby("group_id").role.nunique() > 1).sum()))
    print("build list by part:", bl.groupby("part").size().to_dict(), "total", len(bl), "prebuilt", int(bl.prebuilt_n2.sum()), "to build", int((~bl.prebuilt_n2).sum()))
    print("not-prebuilt prompt-20 N2 videos missing from S-N2:", len(built - set(out.video_id) - set(six.sample_id)))


if __name__ == "__main__":
    main()
