"""Select the dev slice S1 (seeded, balanced) from the GenVidBench inventory.

1,400 real (700 Vript, 700 HD-VG-130M) + 1,400 fake (175 per generator x 8).
Pair2: 700 indices drawn from the groups that have all five clips (HD-VG real + CogVideo, Mora, MuseV, SVD); the
700 HD-VG reals are those indices, and the indices are split into 4 disjoint blocks of 175, one per Pair2
generator, so every Pair2 fake has its paired real in S1 and no prompt is repeated across generators.
Pair1: 700 Vript reals at random; 700 VidProM prompts (shared by all four Pair1 generators) split into 4 disjoint
blocks of 175, one per Pair1 generator (Pair1 has no real/fake pairing).
python scripts/select_s1.py [--seed 20261018] [--parts pair1,pair2]
Writes $DFD_DATA_ROOT/manifests/s1_selection.parquet (rows of the inventory).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
P1_GENS = ["ModelScope", "Pika", "Text2Video-Zero", "VideoCrafter2"]
P2_GENS = ["CogVideo", "Mora", "MuseV", "SVD"]


def select(inv: pd.DataFrame, seed: int, parts: set[str]) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    if "pair1" in parts:
        p1 = inv[inv.pair == "Pair1"].copy()
        vript = p1[p1.generator_or_method == "Vript"].sort_values("sample_id")
        out.append(vript.iloc[rng.choice(len(vript), 700, replace=False)])
        fakes = p1[p1.label == "fake"].copy()
        fakes["prompt_key"] = fakes.member_path.str.split("/").str[1].str.split("-", n=1).str[1].str.removesuffix(".mp4")
        keys = sorted(set.intersection(*[set(fakes[fakes.generator_or_method == g].prompt_key) for g in P1_GENS]))
        pick = rng.choice(len(keys), 700, replace=False)
        for k, g in enumerate(P1_GENS):
            block = {keys[i] for i in pick[k * 175:(k + 1) * 175]}
            out.append(fakes[(fakes.generator_or_method == g) & fakes.prompt_key.isin(block)].drop(columns="prompt_key"))
    if "pair2" in parts:
        p2 = inv[inv.pair == "Pair2"]
        need = {"HD-VG-130M", *P2_GENS}
        full = sorted(pid for pid, g in p2.groupby("pair_id").generator_or_method if set(g) == need)
        if len(full) < 700:
            raise SystemExit(f"only {len(full)} complete Pair2 groups (is hd_vg in the inventory?)")
        pick = [full[i] for i in rng.choice(len(full), 700, replace=False)]
        out.append(p2[(p2.generator_or_method == "HD-VG-130M") & p2.pair_id.isin(pick)])
        for k, g in enumerate(P2_GENS):
            block = set(pick[k * 175:(k + 1) * 175])
            out.append(p2[(p2.generator_or_method == g) & p2.pair_id.isin(block)])
    s = pd.concat(out, ignore_index=True)
    s["s1_seed"] = seed
    return s


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--parts", default="pair1,pair2"); ap.add_argument("--out", default=str(ROOT / "manifests" / "s1_selection.parquet"))
    a = ap.parse_args()
    inv = pd.read_parquet(ROOT / "manifests" / "genvidbench_inventory.parquet")
    s = select(inv, a.seed, set(a.parts.split(",")))
    s.to_parquet(a.out, index=False)
    print(s.groupby(["pair", "label", "generator_or_method"]).size().to_string())
    print("rows", len(s), "unique sample_id", s.sample_id.nunique(), "-> ", a.out)


if __name__ == "__main__":
    main()
