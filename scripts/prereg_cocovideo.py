"""Mechanical pre-registration of the CoCoVideo primary hold-out (Prompt 31 step 2). No trained model is used or opened.

python scripts/prereg_cocovideo.py   -> reports/data/m27_prereg.json and data/splits/holdout_cocovideo_primary.csv
Input: reports/data/m27_floor.csv / m27_floor.json (scripts/cocovideo_floor.py).
Gate 1: N2 metadata-only AUC of the generator's set (its fakes vs its same-source reals; width, height, duration, bitrate after the N2
        re-encode; boosted trees, seed 0) < 0.99. The AUC is the 5-fold CV AUC inside that set (the number reported next to every
        evaluation set). The leave-one-generator-out metadata AUC (fit on the other 12 generators) is reported next to it, but is NOT
        the gate: it can be inverted (Vidu 0.0 with a within-set AUC of 1.0, Jimeng) and then passes "< 0.99" with a complete shortcut.
Gate 2: frozen-CLIP leave-one-generator-out AUC (r2, the Prompt 24 probe) within [0.65, 0.95].
Candidates pass both. Primary: a closed-source generator if any candidate is one (all 13 CoCoVideo generators are commercial
closed-source, so this does not discriminate); among the candidates the lowest Gate-2 AUC. If no generator passes both gates the primary
is the whole set of generators absent from training, i.e. the cross-dataset test (a) (CoCoVideo test split).
Alternate reading (reported, evaluated as an exploratory second hold-out, never used to pick the primary): Gate 1 on the LOGO metadata AUC.
Set = all splits of the generator's fakes + the reals of its folder N (source clips are unique to a generator; no model trains on CoCoVideo).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def pick(t: pd.DataFrame, g1col: str):
    t = t.assign(gate1=t[g1col] < 0.99, gate2=t.clip_auc.between(0.65, 0.95))
    c = t[t.gate1 & t.gate2].sort_values("clip_auc")
    return t, (c.held_out.iloc[0] if len(c) else None), list(c.held_out)


def main():
    f = pd.read_csv(REPO / "reports" / "data" / "m27_floor.csv")
    t = f[f.row == "(c) LOGO"].rename(columns={"meta_auc_n2": "meta_logo", "meta_within_cv_n2": "meta_within"}).copy()
    t, prim, cands = pick(t, "meta_within")
    _, alt, alt_c = pick(t, "meta_logo")
    out = {"rule": __doc__, "gates": t[["held_out", "meta_within", "meta_logo", "clip_auc", "clip_auc_lo", "clip_auc_hi", "gate1", "gate2"]].to_dict("records"),
           "candidates": cands, "primary": prim or "whole set of absent generators (cross-dataset test (a))", "alternate_reading_candidates": alt_c, "alternate_reading_primary": alt}
    import os, re, sys
    sys.path.insert(0, str(REPO / "scripts"))
    os.environ.setdefault("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data")
    from cocovideo_floor import cocovideo_r2
    v = cocovideo_r2()[["sample_id", "label", "gen", "split"]]
    sel = lambda g: v.gen == g
    v["in_holdout"] = sel(prim) if prim else (v.split == "test")
    v["in_alternate"] = sel(alt) if alt else False
    (REPO / "data" / "splits").mkdir(parents=True, exist_ok=True)
    v.to_csv(REPO / "data" / "splits" / "holdout_cocovideo_primary.csv", index=False)
    (REPO / "reports" / "data" / "m27_prereg.json").write_text(json.dumps(out, indent=1, default=float))
    print(t[["held_out", "meta_within", "meta_logo", "clip_auc", "gate1", "gate2"]].round(3).to_string(index=False))
    print("candidates", cands, "-> primary", out["primary"], "| alternate reading", alt_c, "->", alt)
    print(v.groupby(["in_holdout", "label"]).size().to_dict())


if __name__ == "__main__":
    main()
