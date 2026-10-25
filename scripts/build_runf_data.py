"""Run F (Prompt 32) data: one manifest + one split file over GenVidBench S-N2, CoCoVideo r2 and the face side (all r2 pixels).

python scripts/build_runf_data.py   -> $DFD_DATA_ROOT/manifests/p32_runF.parquet (not in git), splits/p32_runF.csv.gz (metadata only)
Roles: GenVidBench and face rows keep their role from splits/p26_joint.csv.gz (Run E's file: Mora removed from training/validation,
simswap and the unverified face fakes out, face split by original id). CoCoVideo rows: role = the project's grouped 80/10/10 split
(train / val / test_seen; the 45 duplicated stock clips and their fakes share one group), except that every Jimeng video (fake) and the
reals of its folder (original_videos/1) get role "none" (the primary CoCoVideo hold-out, never trained or validated on).
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))


def main():
    n2 = pd.read_parquet(ROOT / "manifests" / "n2.parquet")
    co = pd.read_parquet(ROOT / "manifests" / "cocovideo_r2.parquet")
    ho = pd.read_csv(REPO / "data" / "splits" / "holdout_cocovideo_primary.csv")
    p26 = pd.read_csv(REPO / "splits" / "p26_joint.csv.gz")
    keep = n2[n2.sample_id.isin(p26.video_id)]
    man = pd.concat([keep, co], ignore_index=True)
    man.to_parquet(ROOT / "manifests" / "p32_runF.parquet", index=False)
    r = ho.set_index("sample_id")
    co_role = co.split.map({"train": "train", "val": "val", "test": "test_seen"})
    co_role = co_role.where(~co.sample_id.map(r.in_holdout).fillna(False).astype(bool), "none")
    cs = pd.DataFrame({"video_id": co.sample_id, "role": co_role, "in_test_holdout": co.sample_id.map(r.in_holdout).astype(bool),
                       "label": co.label, "domain": "full_scene_coco"})
    out = pd.concat([p26[["video_id", "role", "in_test_holdout", "label", "domain"]], cs], ignore_index=True)
    out.to_csv(REPO / "splits" / "p32_runF.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    m = man.merge(out.rename(columns={"video_id": "sample_id"}), on="sample_id")
    print(m.groupby([m.source_dataset, m.role]).size().unstack().fillna(0).astype(int).to_string())
    t = m[m.role == "train"]
    print("train fakes by source:", t[t.label_x == "fake"].groupby("source_dataset").generator_or_method.nunique().to_dict())


if __name__ == "__main__":
    main()
