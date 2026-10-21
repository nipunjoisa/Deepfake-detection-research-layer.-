"""Prompt 20 hold-out split files (in git: splits/p20/*.csv.gz).

Columns: video_id (= manifest sample_id), role, in_test_holdout, holdout_clean, group_id, split_iid, label, generator_or_method, pair.
  role in {train, val, test_seen, excluded_blank, none}: what the trainer uses. train/val/test_seen follow the project iid split
       (splits/genvidbench_r1_split_iid.csv.gz); held-out videos are never train or val. Videos with a constant frame get
       role excluded_blank instead of train (kept in val/test_seen). 'none' = not used by this file (e.g. the other pair).
  in_test_holdout: the hold-out evaluation set. For pika/svd: ALL built fakes of the generator plus the test-split reals of
       that pair's real source (Vript / HD-VG). For pair1/pair2: the test split of the held-out pair. Test-split reals can
       therefore be both test_seen and hold-out.
  holdout_clean: hold-out rows whose split group (prompt UUID for Pair1, pair_id for Pair2, source video for Vript) is in
       the test split. Fakes from train/val groups share their prompt/pair with clips that stay in training (content overlap),
       so the 'clean' subset is the leak-free estimate.
eval_only (6.7m) and excluded (failed) videos are not in the manifest rows used here; 6.7m rows get role none.
python scripts/make_p20_splits.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "splits" / "p20"


def base() -> pd.DataFrame:
    m = pd.read_parquet(ROOT / "manifests" / "genvidbench_r1.parquet", columns=["sample_id", "label", "generator_or_method", "pair", "n_constant_frames", "eval_only"])
    s = pd.read_csv(REPO / "splits" / "genvidbench_r1_split_iid.csv.gz", usecols=["sample_id", "split_iid", "group_id"])
    ex = set(pd.read_csv(REPO / "reports" / "data" / "exclusions.csv", usecols=["sample_id"]).sample_id)
    m = m.merge(s, on="sample_id")
    m = m[~m.sample_id.isin(ex)].reset_index(drop=True)
    m["blank"] = m.n_constant_frames.fillna(0) > 0
    return m


def roles_for(m: pd.DataFrame, train_mask, val_mask, seen_mask, holdout_mask) -> pd.DataFrame:
    test_groups = set(m.loc[m.split_iid == "test", "group_id"])
    role = pd.Series("none", index=m.index)
    role[train_mask & ~m.blank] = "train"
    role[train_mask & m.blank] = "excluded_blank"
    role[val_mask] = "val"
    role[seen_mask] = "test_seen"
    out = pd.DataFrame({"video_id": m.sample_id, "role": role, "in_test_holdout": holdout_mask.values,
                        "holdout_clean": (holdout_mask & m.group_id.isin(test_groups)).values, "group_id": m.group_id,
                        "split_iid": m.split_iid, "label": m.label, "generator_or_method": m.generator_or_method, "pair": m.pair})
    return out


def main():
    m = base()
    lab = m.pair != "6.7m"
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, gen, real_src in (("holdout_pika", "Pika", "Vript"), ("holdout_svd", "SVD", "HD-VG-130M")):
        g = (m.generator_or_method == gen).values
        files[name] = roles_for(m, lab & (m.split_iid == "train") & ~g, lab & (m.split_iid == "val") & ~g, lab & (m.split_iid == "test") & ~g,
                                pd.Series(g | ((m.generator_or_method == real_src) & (m.split_iid == "test")).values, index=m.index))
    for name, held in (("holdout_pair1", "Pair1"), ("holdout_pair2", "Pair2")):
        keep = m.pair == ("Pair2" if held == "Pair1" else "Pair1")
        files[name] = roles_for(m, keep & (m.split_iid == "train"), keep & (m.split_iid == "val"), keep & (m.split_iid == "test"),
                                (m.pair == held) & (m.split_iid == "test"))
    for name, f in files.items():
        f.to_csv(OUT / f"{name}.csv.gz", index=False, compression="gzip")
        ho = f[f.in_test_holdout]
        print(name, f.role.value_counts().to_dict(), "| holdout", len(ho), ho.label.value_counts().to_dict(), "clean", int(ho.holdout_clean.sum()))


if __name__ == "__main__":
    main()
