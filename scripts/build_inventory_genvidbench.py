"""GenVidBench inventory: list every downloaded archive (no extraction), join with the label files, write Parquet.

python scripts/build_inventory_genvidbench.py [--archives ms.rar,...]
Inputs : $DFD_DATA_ROOT/raw/genvidbench/GenVidBench/{Pair1,Pair2}/...  (verified archives; hd_vg is the inner
         Pair2/hd_vg_130m.rar unpacked from the 4-volume 7z, whose only member is that RAR)
         $DFD_DATA_ROOT/meta/genvidbench/GenVidBench/{Pair1_labels.txt,Pair2_labels.txt,prompt_and_semantic_label/*}
Output : $DFD_DATA_ROOT/manifests/genvidbench_inventory.parquet (+ .counts.json); never in git.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dfd.data.manifest import GVB_FOLDERS, inventory_rows, list_archive, parse_classes, parse_label_file, to_table  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RAW = ROOT / "raw" / "genvidbench" / "GenVidBench"
META = ROOT / "meta" / "genvidbench" / "GenVidBench"
ARCHIVES = ["Pair1/vript.rar", "Pair1/ms.rar", "Pair1/pika.rar", "Pair1/t2vz.rar", "Pair1/vc2.rar",
            "Pair2/hd_vg_130m.rar", "Pair2/cogvideo.rar", "Pair2/mora.rar", "Pair2/musev.rar", "Pair2/svd.rar"]
EXPECTED = {"vript": 20131, "ms": 13501, "pika": 13501, "t2vz": 13501, "vc2": 13501, "hd_vg_130m": 13416,
            "cogvideo": 13853, "mora": 13853, "musev": 13369, "svd": 13369}   # reports/genvidbench-pairs.md


def list_any(path: Path):
    if path.name.endswith(".7z.001"):   # multi-volume 7z: 7zz follows .002-.004
        r = subprocess.run(["7zz", "l", "-ba", "-slt", str(path)], capture_output=True, text=True, check=True)
        out, cur = [], {}
        for line in r.stdout.splitlines() + [""]:
            if not line.strip():
                if cur.get("Path") and "D" not in cur.get("Attributes", ""):
                    out.append((cur["Path"], int(cur.get("Size") or 0)))
                cur = {}
            elif " = " in line:
                k, v = line.split(" = ", 1); cur[k] = v
        return out
    return list_archive(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--archives", default=",".join(ARCHIVES))
    a = ap.parse_args()
    labels = parse_label_file(META / "Pair1_labels.txt") | parse_label_file(META / "Pair2_labels.txt")
    pl = META / "prompt_and_semantic_label"
    classes = {"vidprom": parse_classes(pl / "VidProM_13k_classes.txt"), "vript": parse_classes(pl / "Vript_20k_classes.txt"),
               "hdvg": parse_classes(pl / "HDVG_14k_classes.txt")}
    rows, report = [], {}
    for rel in a.archives.split(","):
        p = RAW / rel
        if not p.exists():
            report[rel] = {"status": "not downloaded"}; continue
        t0 = time.time()
        members = list_any(p)
        rs = list(inventory_rows(rel, members, labels, classes))
        rows += rs
        c = Counter(r["member_path"].split("/", 1)[0] for r in rs)
        report[rel] = {"members_all": len(members), "videos": len(rs), "by_folder": dict(c),
                       "not_in_label_file": sum(not r["in_label_file"] for r in rs),
                       "no_prompt": sum(r["prompt"] is None for r in rs), "list_sec": round(time.time() - t0, 1)}
    present = {r["sample_id"][4:] for r in rows}
    folders_listed = {r["member_path"].split("/", 1)[0] for r in rows}
    missing = Counter(k.split("/")[1] for k in labels if k.split("/")[1] in folders_listed and k not in present)
    by_folder = Counter(r["member_path"].split("/", 1)[0] for r in rows)
    counts = {f: {"inventory": by_folder.get(f, 0), "expected": EXPECTED[f], "label_rows": sum(1 for k in labels if k.split("/")[1] == f),
                  "labelled_but_absent_from_archive": missing.get(f, 0),
                  "diff_vs_expected": by_folder.get(f, 0) - EXPECTED[f] if f in folders_listed else None} for f in GVB_FOLDERS}
    members_of = {}
    for r in rows:
        if r["pair_id"]:
            members_of.setdefault(r["pair_id"], set()).add(r["generator_or_method"])
    pair_ids = members_of
    groups = Counter(len(v) for v in members_of.values())
    out = ROOT / "manifests"; out.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(rows), out / "genvidbench_inventory.parquet")
    summary = {"archives": report, "counts": counts, "rows": len(rows), "pair2_pair_ids": len(pair_ids),
               "pair2_group_sizes": dict(sorted(groups.items()))}
    (out / "genvidbench_inventory.counts.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
