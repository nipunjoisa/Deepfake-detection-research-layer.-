"""CoCoVideo-26K (Feng et al., CVPR 2026, feng2026cocovideo): hash, inventory, recipe-r1 and recipe-r2 pixel masters + manifests,
metadata-only AUC, frozen-CLIP embeddings (Prompt 22 step 3 onward, reports/m15-cocovideo.md).

Licence: Xiamen University EULA (reports/m15-cocovideo.md): non-commercial academic research; no redistribution. Videos, pixels, caches
and embeddings stay in the data root; git holds only scripts, reports and the metadata-only index.

Raw layout (the dataset's own): original_videos/<N>/<name>.mp4 (real) and generated_videos/<N>_<generator>/<name>.mp4 (fake), plus
original_videos_messages.csv / generated_videos_messages.csv (caption per name). A real and a fake with the same <name> and the same <N>
are a true pair (the fake was generated for that real clip/caption); <name> is unique across the dataset.

python -I scripts/cocovideo.py hash     # SHA-256 of every file in the raw copy -> manifests/cocovideo_sha256.csv
python -I scripts/cocovideo.py build    # ffprobe + r1 pixels for every video -> manifests/cocovideo_inventory.csv, cocovideo_r1.parquet
python -I scripts/cocovideo.py r2       # N2 re-encode (docs/corrections.md R-2) + unchanged r1 sampler -> pixels_n2/cocovideo, cocovideo_r2.parquet
python -I scripts/cocovideo.py meta     # metadata-only boosted-tree AUC -> reports/data/cocovideo_metadata_auc.json
python -I scripts/cocovideo.py embed --recipe r1|r2   # frozen CLIP; refuses to run while a dfd.train process exists
python -I scripts/cocovideo.py index    # reports/data/cocovideo_manifest_index.csv.gz (metadata only: no captions, no pixels)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.manifest import to_table  # noqa: E402
from dfd.data.sampler import decode_pixels, encode_pixels, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RAW = ROOT / "raw" / "cocovideo" / "CoCoVideo-26K_extracted"
MAN = ROOT / "manifests"
RD = REPO / "reports" / "data"
WORKERS = 2
BATCH_VIDEOS = 8
SEED = 0
VF = "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'"        # N2 = scripts/build_n2.py
X264 = ["-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p"]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def h1(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def sid_of(path: str) -> str:
    return f"cocovideo:{path}"


def group_of(name: str) -> str:
    """Source clip group for the split: celebv_<11-char YouTube id>_<clip> -> the YouTube id; anything else (pixabay_*) -> the stem."""
    stem = name[:-4] if name.endswith(".mp4") else name
    return "celebv:" + stem[len("celebv_"):][:11] if stem.startswith("celebv_") else stem


def family_of(name: str) -> str:
    stem = name[:-4]
    if stem.startswith("celebv_"):
        return "celebv"
    return re.sub(r"_videos_.*$", "", stem) if stem.startswith("pixabay_") else stem.split("_")[0]


def videos() -> pd.DataFrame:
    """One row per mp4 from the folder layout, with pair, group, caption and the grouped 80/10/10 split."""
    rows = []
    for side, label in (("original_videos", "real"), ("generated_videos", "fake")):
        for d in sorted(p for p in (RAW / side).iterdir() if p.is_dir()):
            n, _, gen = d.name.partition("_")
            for f in sorted(d.glob("*.mp4")):
                rows.append({"path": f"{side}/{d.name}/{f.name}", "label": label, "folder": d.name, "pair_no": n if label == "fake" else d.name,
                             "generator": gen if label == "fake" else None, "name": f.name})
    v = pd.DataFrame(rows)
    real_keys = set(zip(v[v.label == "real"].pair_no, v[v.label == "real"].name))
    fake_keys = set(zip(v[v.label == "fake"].pair_no, v[v.label == "fake"].name))
    v["paired"] = [(pn, nm) in (fake_keys if lb == "real" else real_keys) for pn, nm, lb in zip(v.pair_no, v.name, v.label)]
    v["group"] = v.name.map(group_of)
    # 45 real clips exist twice under different names (pexels_* and pixabay_* with the same stock id, byte-identical, each used by a
    # different generator): both names, and so both reals and their fakes, share one split group
    sh = pd.read_csv(MAN / "cocovideo_sha256.csv")
    sh = sh[sh.path.str.startswith("original_videos/")]
    dup = sh[sh.sha256.duplicated(keep=False)]
    v["group"] = v.name.map({Path(p).name: "dup:" + s[:16] for p, s in zip(dup.path, dup.sha256)}).fillna(v.group)
    v["family"] = v.name.map(family_of)
    caps = {}
    for side in ("original_videos", "generated_videos"):
        c = pd.read_csv(RAW / side / f"{side}_messages.csv")
        caps.update(dict(zip(c.video, c.caption)))
    v["prompt"] = v.name.map(caps)
    groups = np.array(sorted(v.group.unique()))
    perm = np.random.default_rng(SEED).permutation(len(groups))
    cum = (np.arange(len(groups)) + 1) / len(groups)
    lab = np.where(cum <= 0.8, "train", np.where(cum <= 0.9, "val", "test"))
    v["split"] = v.group.map(dict(zip(groups[perm], lab)))
    return v


# ---------------------------------------------------------------- hash
def cmd_hash():
    rows = [{"path": str(p.relative_to(RAW)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in sorted(RAW.rglob("*")) if p.is_file()]
    d = pd.DataFrame(rows)
    d.to_csv(MAN / "cocovideo_sha256.csv", index=False)
    dup = d[d.sha256.duplicated(keep=False)]
    print(json.dumps({"files": len(d), "bytes": int(d.bytes.sum()), "duplicate_content_files": len(dup),
                      "duplicate_groups": int(dup.sha256.nunique())}, indent=1))


# ---------------------------------------------------------------- build (ffprobe + r1)
def ffprobe_full(p: Path) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_type,codec_name,profile,width,height,avg_frame_rate,"
                        "r_frame_rate,nb_frames,bit_rate,pix_fmt,sample_rate,channels:format=duration,bit_rate,format_name",
                        "-of", "json", str(p)], capture_output=True, text=True)
    out = {"ffprobe_rc": r.returncode, "ffprobe_errors": r.stderr.strip()[:300]}
    if r.returncode == 0:
        j = json.loads(r.stdout)
        st = j.get("streams", [])
        a = [s for s in st if s.get("codec_type") == "audio"]
        v = [s for s in st if s.get("codec_type") == "video"]
        out.update({"n_video_streams": len(v), "n_audio_streams": len(a), "audio_codec": a[0].get("codec_name") if a else None,
                    "profile": v[0].get("profile") if v else None, "r_frame_rate": v[0].get("r_frame_rate") if v else None,
                    "format_bitrate_bps": float(j["format"]["bit_rate"]) if j.get("format", {}).get("bit_rate") else None})
    return out


def write_png(rel: str, px: np.ndarray) -> tuple[int, str | None]:
    blob = encode_pixels(px, "png")
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, out)
    back = out.read_bytes()
    if back != blob or not np.array_equal(decode_pixels(back, "png"), px):
        return len(blob), "reload differs"
    return len(blob), None


def check(r: dict) -> str | None:
    px, ts = r["pixels"], r["frame_timestamps"]
    if r["n_decoded"] < 8:
        return f"too_few_frames n={r['n_decoded']}"
    if (px.shape != (8, 224, 224, 3) or r["frame_indices"][0] != 0 or r["frame_indices"][-1] != r["n_decoded"] - 1
            or None in ts or not all(a < b for a, b in zip(ts, ts[1:])) or int(px.max()) == int(px.min())):
        return f"verify: idx {r['frame_indices']} n {r['n_decoded']} ts {ts}"
    return None


def work_r1(path: str) -> dict:
    p = RAW / path
    row = {"path": path, "file_bytes": p.stat().st_size, **ffprobe_full(p)}
    try:
        r = sample_video(p, "pyav")
    except Exception as e:  # noqa: BLE001
        return {**row, "_fail": repr(e)[:300]}
    if err := check(r):
        return {**row, "_fail": err}
    rel = f"pixels/cocovideo/r1/{h1(sid_of(path))[:2]}/{h1(sid_of(path))}.png"
    nb, err = write_png(rel, r["pixels"])
    if err:
        return {**row, "_fail": err}
    px = r["pixels"]
    return {**row, "width": r["width"], "height": r["height"], "fps": r["frame_rate"], "frames": r["n_decoded"], "nb_packets": r["nb_packets"],
            "codec": r["codec"], "pix_fmt": r["pix_fmt"], "bitrate_bps": r["video_bitrate_bps"], "duration_sec": r["duration_sec"],
            "container": r["container"], "frame_indices": r["frame_indices"], "frame_timestamps": r["frame_timestamps"],
            "pixel_path": rel, "pixel_bytes": nb, "n_constant_frames": int(sum(int(f.max()) == int(f.min()) for f in px))}


def manifest_rows(inv: pd.DataFrame, recipe: str) -> list[dict]:
    rows = []
    for r in inv.to_dict("records"):
        rows.append({"sample_id": sid_of(r["path"]), "source_dataset": "cocovideo", "domain": "full_scene", "label": r["label"],
                     "generator_or_method": r["generator"], "pair_id": f"cocovideo:{r['name'][:-4]}" if r["paired"] else None,
                     "duration_sec": r["duration_sec"], "resolution": f"{r['width']}x{r['height']}", "frame_rate": r["fps"],
                     "codec": r["codec"], "split": r["split"], "extraction_recipe_version": recipe, "degradation_variant": "clean",
                     "face_bbox": None, "frame_timestamps": r["frame_timestamps"], "frame_indices": r["frame_indices"],
                     "width": r["width"], "height": r["height"], "video_bitrate_bps": r["bitrate_bps"], "container": r["container"],
                     "archive": None, "member_path": r["path"], "member_bytes": r["file_bytes"], "pair": r["pair_no"],
                     "real_source": r["family"], "prompt": r["prompt"], "semantic_label": None, "in_label_file": isinstance(r["prompt"], str),
                     "pixel_path": r["pixel_path"], "pixel_bytes": r["pixel_bytes"], "label_source": "folder", "eval_only": False,
                     "framing": "full_frame", "needs_real_pair": False, "video_id": r["name"][:-4], "n_frames_decoded": r["frames"],
                     "nb_packets": r["nb_packets"], "n_constant_frames": r["n_constant_frames"], "closed_source": None})
    return rows


def write_manifest(inv: pd.DataFrame, recipe: str, name: str):
    import pyarrow.parquet as pq
    pq.write_table(to_table(manifest_rows(inv, recipe)), MAN / name)


def cmd_build():
    v = videos()
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(work_r1, list(v.path), chunksize=4))
    print(f"processed {len(res)} in {time.time() - t0:.0f}s; failures {sum('_fail' in r for r in res)}", flush=True)
    inv = v.merge(pd.DataFrame(res), on="path")
    inv.drop(columns=["frame_indices", "frame_timestamps"]).to_csv(MAN / "cocovideo_inventory.csv", index=False)
    inv.to_pickle(MAN / "cocovideo_inventory.pkl")
    ok = inv[inv["_fail"].isna()] if "_fail" in inv.columns else inv
    write_manifest(ok, "r1", "cocovideo_r1.parquet")
    print(f"manifest rows {len(ok)}", flush=True)


# ---------------------------------------------------------------- r2 (N2 re-encode, then the unchanged r1 sampler)
def work_r2(args) -> dict:
    path, tmpdir = args
    enc = Path(tmpdir) / f"{h1(sid_of(path))}.mp4"
    rec = {"path": path}
    try:
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(RAW / path), "-map", "0:v:0", "-an",
                            "-vf", VF, *X264, str(enc)], capture_output=True, text=True)
        if r.returncode:
            return {**rec, "_fail": "reencode_error " + r.stderr.strip()[-200:]}
        s = sample_video(enc, "pyav")
        if err := check(s):
            return {**rec, "_fail": err}
        rel = f"pixels_n2/cocovideo/{h1(sid_of(path))[:2]}/{h1(sid_of(path))}.png"
        nb, err = write_png(rel, s["pixels"])
        if err:
            return {**rec, "_fail": err}
        return {**rec, "width": s["width"], "height": s["height"], "fps": s["frame_rate"], "frames": s["n_decoded"], "nb_packets": s["nb_packets"],
                "codec": s["codec"], "bitrate_bps": s["video_bitrate_bps"], "duration_sec": s["duration_sec"], "container": s["container"],
                "frame_indices": s["frame_indices"], "frame_timestamps": s["frame_timestamps"], "pixel_path": rel, "pixel_bytes": nb,
                "n_constant_frames": int(sum(int(f.max()) == int(f.min()) for f in s["pixels"])), "reenc_bytes": enc.stat().st_size}
    except Exception as e:  # noqa: BLE001
        return {**rec, "_fail": repr(e)[:300]}
    finally:
        enc.unlink(missing_ok=True)


def cmd_r2():
    inv = pd.read_pickle(MAN / "cocovideo_inventory.pkl")
    inv = inv[inv["_fail"].isna()] if "_fail" in inv.columns else inv       # r1 failures are not retried under r2
    tmp = ROOT / "scratch" / "cocovideo_r2_reenc"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(work_r2, [(p, str(tmp)) for p in inv.path], chunksize=2))
    bad = [r for r in res if "_fail" in r]
    print(f"r2: {len(res)} in {time.time() - t0:.0f}s; failures {len(bad)}", flush=True)
    for r in bad:
        print("FAIL", r["path"], r["_fail"])
    r2 = pd.DataFrame([r for r in res if "_fail" not in r])
    keep = ["path", "label", "name", "pair_no", "paired", "family", "split", "generator", "file_bytes", "prompt"]
    m = inv[keep].merge(r2, on="path")
    m["file_bytes"] = m.pop("reenc_bytes")           # member_bytes of an r2 row = the re-encoded file
    write_manifest(m, "r2", "cocovideo_r2.parquet")
    m.drop(columns=["frame_indices", "frame_timestamps"]).to_csv(MAN / "cocovideo_r2_inventory.csv", index=False)
    print(f"r2 manifest rows {len(m)}", flush=True)


# ---------------------------------------------------------------- metadata-only AUC
def cmd_meta():
    """Boosted trees (dfd.train.metadata_ref, seed 0) on [fps, height, width, duration, bitrate, codec]:
      A. grouped split: fit on the train split, scored on val and test (all generators together);
      B. leave-one-generator-out: fit on every other generator's fakes plus their paired reals (train split only), scored on the held-out
         generator's fakes plus their paired reals in the test split; the reals of generator g are the originals in original_videos/<N>;
      C. no-fit univariate AUC per feature, per generator (fakes vs the paired reals), all splits."""
    from dfd.train.metadata_ref import fit_metadata_model, metadata_auc
    from dfd.train.metrics import auc
    m = pd.read_parquet(MAN / "cocovideo_r1.parquet")
    m["gen_pair"] = m.pair.astype(str)
    feats = ["frame_rate", "height", "width", "duration_sec", "video_bitrate_bps"]
    out = {"n": {s: int((m.split == s).sum()) for s in ("train", "val", "test")}}
    model = fit_metadata_model(m[m.split == "train"], seed=SEED)
    out["A_grouped_split"] = {s: round(float(metadata_auc(model, m[m.split == s])), 4) for s in ("val", "test")}
    gens = sorted(m.generator_or_method.dropna().unique())
    folder = {g: m[m.generator_or_method == g].pair.iloc[0] for g in gens}
    tr = m[m.split == "train"]
    out["B_logo"], out["C_univariate"] = {}, {}
    for g in gens:
        no = folder[g]
        rest = tr[~((tr.generator_or_method == g) | ((tr.label == "real") & (tr.pair == no)))]
        mod = fit_metadata_model(rest, seed=SEED)
        te = m[(m.split == "test") & ((m.generator_or_method == g) | ((m.label == "real") & (m.pair == no)))]
        out["B_logo"][g] = round(float(metadata_auc(mod, te)), 4)
        sub = m[(m.generator_or_method == g) | ((m.label == "real") & (m.pair == no))]
        y = (sub.label == "fake").astype(int).values
        out["C_univariate"][g] = {f: round(float(auc(y, sub[f].astype(float).values)), 4) if sub[f].nunique() > 1 else 0.5 for f in feats}
    out["B_logo_mean"] = round(float(np.mean(list(out["B_logo"].values()))), 4)
    (RD / "cocovideo_metadata_auc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- embed (frozen CLIP; same format as scripts/df26.py)
def cmd_embed(recipe: str):
    if subprocess.run(["pgrep", "-f", "dfd.train"], capture_output=True).returncode == 0:
        raise SystemExit("a dfd.train process is running; frozen-CLIP embedding is not started")
    import torch
    from dfd.models import build_backbone
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    name = {"r1": "clip_vitb16_frozen_r1_cocovideo", "r2": "clip_vitb16_frozen_n2_cocovideo"}[recipe]
    emb = ROOT / "embeddings" / name
    m = pd.read_parquet(MAN / f"cocovideo_{recipe}.parquet", columns=["sample_id", "pixel_path"])
    ids, paths = list(m.sample_id), list(m.pixel_path)
    emb.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps")
    model = build_backbone().to(dev).eval()
    out = np.zeros((len(ids), 8, 512), np.float16)
    t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(paths), BATCH_VIDEOS):
            px = np.stack([decode_pixels((ROOT / p).read_bytes(), "png") for p in paths[i:i + BATCH_VIDEOS]])
            x = torch.from_numpy(px).reshape(-1, 224, 224, 3).permute(0, 3, 1, 2).float().div_(255)
            e = model(((x - mean) / std).to(dev)).float().cpu().numpy()
            if not np.isfinite(e).all():
                raise SystemExit(f"non-finite embedding at batch {i}")
            out[i:i + len(px)] = e.reshape(len(px), 8, 512).astype(np.float16)
    el = time.time() - t0
    npy, tmp = emb / "shard_00000.npy", emb / "shard_00000.tmp.npy"
    np.save(tmp, out); os.replace(tmp, npy)
    meta = {"sample_ids": ids, "sha256": sha(npy), "shape": list(out.shape), "dtype": "float16", "dataset": ["cocovideo"]}
    (emb / "shard_00000.json").write_text(json.dumps(meta))
    with gzip.open(RD / f"{name}_shards.json.gz", "wt") as fz:
        fz.write(json.dumps({"cache_dir": f"$DFD_DATA_ROOT/embeddings/{name}", "backbone": "dfd.models.build_backbone() "
                             "ViT-B-16-quickgelu openai, contiguous attention, fp32 MPS, eval", "embedding": "per-frame image embedding, "
                             "not L2-normalised, float16", "recipe": recipe, "videos": len(ids), "bytes": npy.stat().st_size,
                             "shards": {"shard_00000": {"file": "shard_00000.npy", **{k: meta[k] for k in ("sha256", "shape", "dtype", "dataset", "sample_ids")}}}}))
    print(f"embedded {recipe} {len(ids)} videos ({len(ids) * 8} images) in {el:.0f}s = {len(ids) * 8 / el:.1f} img/s -> {npy} "
          f"({npy.stat().st_size / 1e6:.1f} MB)", flush=True)


# ---------------------------------------------------------------- index (in git; metadata only)
def cmd_index():
    cols = ["sample_id", "label", "generator_or_method", "split", "pair_id", "extraction_recipe_version", "width", "height", "frame_rate",
            "duration_sec", "video_bitrate_bps", "codec", "pixel_path"]
    m = pd.concat([pd.read_parquet(MAN / f"cocovideo_{r}.parquet", columns=cols) for r in ("r1", "r2")])
    m.to_csv(RD / "cocovideo_manifest_index.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(len(m), m.groupby("extraction_recipe_version").size().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hash", "build", "r2", "meta", "embed", "index"])
    ap.add_argument("--recipe", choices=["r1", "r2"], default="r1")
    a = ap.parse_args()
    MAN.mkdir(parents=True, exist_ok=True); RD.mkdir(parents=True, exist_ok=True)
    {"hash": cmd_hash, "build": cmd_build, "r2": cmd_r2, "meta": cmd_meta, "index": cmd_index,
     "embed": lambda: cmd_embed(a.recipe)}[a.cmd]()
