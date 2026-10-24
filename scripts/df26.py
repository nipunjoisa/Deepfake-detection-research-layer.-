"""DF26 (huggingface.co/datasets/DF26/DF26, arXiv 2609.07369): EVALUATION ONLY. Verify, inventory, metadata shortcut check,
recipe-r1 and recipe-r2 pixel masters + manifests, frozen-CLIP embeddings (Prompt 29, reports/m26-df26.md).

Licence (docs/data_licences/df26/LICENSE.md): no training of generative models; no redistribution; the closed-source-generator
subset may not be used for training, calibration, threshold tuning, model selection or any model-fitting procedure; detector
training is allowed only on the open-weight subset under the leave-one-open-generator-out rule. Every manifest row is eval_only.

python -I scripts/df26.py verify      # sizes vs the Hub listing + SHA-256 of every file -> manifests/df26_sha256.csv
python -I scripts/df26.py build       # ffprobe + r1 pixels for every video -> manifests/df26_inventory.csv, manifests/df26_r1.parquet
python -I scripts/df26.py r2          # N2 re-encode + unchanged r1 sampler -> pixels_n2/df26/.., manifests/df26_r2.parquet
python -I scripts/df26.py meta        # metadata shortcut check (licence-compliant form, see cmd_meta)
python -I scripts/df26.py embed --recipe r1|r2   # frozen CLIP, fp32 MPS, same shard format as scripts/ffpp_originals.py
python -I scripts/df26.py index       # reports/data/df26_manifest_index.csv.gz (metadata only, no prompts, no pixels)

Raw: $DFD_DATA_ROOT/raw/df26 (hf download, never in git). Outputs under the data root except the index, summaries and shard json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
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
RAW = ROOT / "raw" / "df26"
MAN = ROOT / "manifests"
RD = REPO / "reports" / "data"
REPO_ID, REVISION = "DF26/DF26", "a0f2408b74048faf13b1a26e05be768789a2a29e"
WORKERS = 2
BATCH_VIDEOS = 8
SEED = 0
VF = "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'"        # N2 = scripts/build_n2eval.py
X264 = ["-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p"]
# README.md table; metadata/generators.csv is authoritative and is checked against this in cmd_build
CLOSED = {"Grok_Imagine", "Kling_3.0", "Veo_3.1", "Wan_2.6"}
OPEN = {"HunyuanVideo_1.5_14b_i2v", "HunyuanVideo_1.5_14b_t2v", "LTX_2.3_distilled_i2v", "LTX_2.3_distilled_t2v",
        "Wan_2.2_14b_i2v", "Wan_2.2_14b_t2v"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def h1(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def listing() -> pd.DataFrame:
    """Hub file listing at the pinned revision (cached in the data root)."""
    p = MAN / "df26_listing.csv"
    if not p.exists():
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(REPO_ID, revision=REVISION, files_metadata=True)
        pd.DataFrame([{"path": s.rfilename, "size": s.size, "lfs_sha256": s.lfs.sha256 if s.lfs else None} for s in info.siblings]) \
            .to_csv(p, index=False)
    return pd.read_csv(p)


def videos() -> pd.DataFrame:
    """One row per mp4 from the folder layout: real/{scenario}/{clip}.mp4, fake/{scenario}/{generator}/{clip}.mp4."""
    rows = []
    for p in sorted(listing().path):
        if not p.endswith(".mp4"):
            continue
        parts = p.split("/")
        if parts[0] == "real" and len(parts) == 3:
            rows.append({"path": p, "label": "real", "scenario": parts[1], "generator": None, "clip_id": Path(parts[2]).stem})
        elif parts[0] == "fake" and len(parts) == 4:
            rows.append({"path": p, "label": "fake", "scenario": parts[1], "generator": parts[2], "clip_id": Path(parts[3]).stem})
        else:
            raise ValueError(f"unexpected mp4 path {p}")
    return pd.DataFrame(rows)


def sid_of(path: str) -> str:
    return f"df26:{path}"


# ---------------------------------------------------------------- verify
def cmd_verify():
    lst = listing()
    rows, missing, size_bad, sha_bad = [], [], [], []
    for r in lst.itertuples():
        p = RAW / r.path
        if not p.is_file():
            missing.append(r.path); continue
        sz = p.stat().st_size
        d = sha(p)
        if sz != r.size:
            size_bad.append((r.path, sz, r.size))
        if isinstance(r.lfs_sha256, str) and d != r.lfs_sha256:
            sha_bad.append(r.path)
        rows.append({"path": r.path, "bytes": sz, "sha256": d, "hub_lfs_sha256_match": (d == r.lfs_sha256) if isinstance(r.lfs_sha256, str) else None})
    local = {str(p.relative_to(RAW)) for p in RAW.rglob("*") if p.is_file() and ".cache" not in p.relative_to(RAW).parts}
    extra = sorted(local - set(lst.path))
    pd.DataFrame(rows).to_csv(MAN / "df26_sha256.csv", index=False)
    print(json.dumps({"listed": len(lst), "listed_bytes": int(lst["size"].sum()), "present": len(rows),
                      "present_bytes": int(sum(r["bytes"] for r in rows)), "missing": missing[:20], "n_missing": len(missing),
                      "size_mismatch": size_bad[:20], "lfs_files": int(lst.lfs_sha256.notna().sum()),
                      "lfs_sha_checked": int(sum(r["hub_lfs_sha256_match"] is not None for r in rows)), "lfs_sha_mismatch": sha_bad[:20],
                      "extra_local_files": extra[:20]}, indent=1))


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
    rel = f"pixels/df26/r1/{h1(sid_of(path))[:2]}/{h1(sid_of(path))}.png"
    nb, err = write_png(rel, r["pixels"])
    if err:
        return {**row, "_fail": err}
    px = r["pixels"]
    return {**row, "width": r["width"], "height": r["height"], "fps": r["frame_rate"], "frames": r["n_decoded"], "nb_packets": r["nb_packets"],
            "codec": r["codec"], "pix_fmt": r["pix_fmt"], "bitrate_bps": r["video_bitrate_bps"], "duration_sec": r["duration_sec"],
            "container": r["container"], "frame_indices": r["frame_indices"], "frame_timestamps": r["frame_timestamps"],
            "pixel_path": rel, "pixel_bytes": nb, "n_constant_frames": int(sum(int(f.max()) == int(f.min()) for f in px))}


def side_tables() -> dict:
    """metadata/videos.csv, metadata/generators.csv, prompts.csv as published (column names read, not assumed)."""
    out = {}
    for k, rel in {"videos": "metadata/videos.csv", "generators": "metadata/generators.csv", "frames": "metadata/frames.csv",
                   "prompts": "prompts.csv"}.items():
        if (RAW / rel).exists():
            out[k] = pd.read_csv(RAW / rel)
    return out


def manifest_rows(inv: pd.DataFrame, recipe: str) -> list[dict]:
    rows = []
    for r in inv.to_dict("records"):
        fake = r["label"] == "fake"
        rows.append({"sample_id": sid_of(r["path"]), "source_dataset": "df26", "domain": "full_scene", "label": r["label"],
                     "generator_or_method": r["generator"], "pair_id": f"df26:{r['scenario']}/{r['clip_id']}",
                     "duration_sec": r["duration_sec"], "resolution": f"{r['width']}x{r['height']}", "frame_rate": r["fps"],
                     "codec": r["codec"], "split": "eval", "extraction_recipe_version": recipe, "degradation_variant": "clean",
                     "face_bbox": None, "frame_timestamps": r["frame_timestamps"], "frame_indices": r["frame_indices"],
                     "width": r["width"], "height": r["height"], "video_bitrate_bps": r["bitrate_bps"], "container": r["container"],
                     "archive": None, "member_path": r["path"], "member_bytes": r["file_bytes"], "pair": r["scenario"],
                     "real_source": r.get("real_source"), "prompt": r.get("prompt"), "semantic_label": r["scenario"], "in_label_file": r.get("in_videos_csv"),
                     "pixel_path": r["pixel_path"], "pixel_bytes": r["pixel_bytes"], "label_source": "folder", "eval_only": True,
                     "framing": "full_frame", "needs_real_pair": False, "video_id": r["clip_id"], "n_frames_decoded": r["frames"],
                     "nb_packets": r["nb_packets"], "n_constant_frames": r["n_constant_frames"],
                     "closed_source": bool(fake and r["generator"] in CLOSED)})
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
    st = side_tables()
    g = st["generators"]
    if set(g.generator[g.access == "closed"]) != CLOSED or set(g.generator[g.access == "open"]) != OPEN:
        raise SystemExit(f"generators.csv disagrees with the README split: {g[['generator', 'access']].to_dict('records')}")
    vc = st["videos"].set_index("video_path")
    if set(vc.index) != set(inv.path):
        raise SystemExit(f"videos.csv vs files: {len(set(vc.index) ^ set(inv.path))} paths differ")
    lab = vc.loc[inv.path]
    gen = lab.generator.where(lab.generator != "real", None).values
    bad = (lab.label.values != inv.label.values) | (pd.Series(gen).fillna("-").values != inv.generator.fillna("-").values)
    print(f"videos.csv vs folders: {int(bad.sum())} label/generator disagreements; split {lab.split.value_counts().to_dict()}; "
          f"logos_eligible by access {lab.groupby(['generator_access', 'logos_eligible']).size().to_dict()}", flush=True)
    if "videos" in st:                                     # join real_source / prompt if the published columns allow it
        vc = st["videos"]
        pcol = next((c for c in vc.columns if c.lower() in ("path", "video_path", "file", "filepath", "relative_path")), None)
        if pcol:
            inv["in_videos_csv"] = inv.path.isin(set(vc[pcol]))
            src = next((c for c in vc.columns if c.lower() in ("source", "real_source", "source_dataset", "origin")), None)
            if src:
                inv["real_source"] = inv.path.map(dict(zip(vc[pcol], vc[src]))).where(inv.label == "real")
    if "prompts" in st:
        pr = st["prompts"]
        kcol = next((c for c in pr.columns if c.lower() in ("path", "video", "file", "clip", "video_path", "real_path")), None)
        tcol = next((c for c in pr.columns if "prompt" in c.lower()), None)
        if kcol and tcol:
            key = inv.scenario + "/" + inv.clip_id + ".mp4"
            inv["prompt"] = key.map(dict(zip(pr[kcol].astype(str), pr[tcol])))
    inv.drop(columns=["frame_indices", "frame_timestamps"]).to_csv(MAN / "df26_inventory.csv", index=False)
    ok = inv[inv["_fail"].isna()] if "_fail" in inv.columns else inv
    write_manifest(ok, "r1", "df26_r1.parquet")
    inv.to_pickle(MAN / "df26_inventory.pkl")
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
        rel = f"pixels_n2/df26/{h1(sid_of(path))[:2]}/{h1(sid_of(path))}.png"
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
    inv = pd.read_pickle(MAN / "df26_inventory.pkl")
    tmp = ROOT / "scratch" / "df26_r2_reenc"
    tmp.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(work_r2, [(p, str(tmp)) for p in inv.path], chunksize=2))
    bad = [r for r in res if "_fail" in r]
    print(f"r2: {len(res)} in {time.time() - t0:.0f}s; failures {len(bad)}", flush=True)
    for r in bad:
        print("FAIL", r["path"], r["_fail"])
    r2 = pd.DataFrame([r for r in res if "_fail" not in r])
    keep = ["path", "label", "scenario", "generator", "clip_id", "file_bytes", "real_source", "prompt", "in_videos_csv"]
    m = inv[[c for c in keep if c in inv.columns]].merge(r2, on="path")
    m["file_bytes"] = m.pop("reenc_bytes")           # member_bytes of an r2 row = the re-encoded file
    write_manifest(m, "r2", "df26_r2.parquet")
    m.drop(columns=["frame_indices", "frame_timestamps"]).to_csv(MAN / "df26_r2_inventory.csv", index=False)
    print(f"r2 manifest rows {len(m)}", flush=True)


# ---------------------------------------------------------------- metadata shortcut check
def cmd_meta():
    """The task asked for boosted trees on a random 80/20 split and leave-one-generator-out over all of DF26. The licence forbids
    fitting any model on the closed-source subset and allows detector training only on the open-weight subset under
    leave-one-open-generator-out, so:
      A. no-fit: univariate AUC of each raw metadata feature, every generator (incl. closed) vs the reals; nothing is trained;
      B. boosted trees (dfd.train.metadata_ref, seed 0) leave-one-OPEN-generator-out: reals split 80/20 by clip_id (seed 0);
         train = 5 open generators' fakes + train reals (clip_ids of the eval reals excluded); test = held-out generator vs eval reals;
         the model trained on all 6 open generators is then only SCORED on each closed generator vs the eval reals.
    The random 80/20 split over all of DF26 is not run (it would fit on closed-source rows)."""
    from dfd.train.metadata_ref import fit_metadata_model, metadata_auc
    from dfd.train.metrics import auc
    m = pd.read_parquet(MAN / "df26_r1.parquet")
    feats = ["frame_rate", "height", "width", "duration_sec", "video_bitrate_bps"]
    real = m[m.label == "real"]
    out = {"A_univariate": {}, "B_logo_open": {}, "B_closed_scored": {}}
    for g, d in [("ALL_FAKES", m[m.label == "fake"])] + sorted(m[m.label == "fake"].groupby("generator_or_method")):
        sub = pd.concat([real, d])
        y = (sub.label == "fake").astype(int).values
        out["A_univariate"][g] = {f: round(float(auc(y, sub[f].astype(float).values)), 4) if sub[f].nunique() > 1 else 0.5 for f in feats}
    rng = np.random.default_rng(SEED)
    clips = np.array(sorted(real.pair_id.unique()))
    ev = set(rng.choice(clips, size=int(round(0.2 * len(clips))), replace=False))
    r_tr, r_ev = real[~real.pair_id.isin(ev)], real[real.pair_id.isin(ev)]
    fk = m[(m.label == "fake") & ~m.pair_id.isin(ev)]
    for g in sorted(OPEN):
        tr = pd.concat([r_tr, fk[fk.generator_or_method.isin(OPEN - {g})]])
        model = fit_metadata_model(tr, seed=SEED)
        te = pd.concat([r_ev, m[m.generator_or_method == g]])
        out["B_logo_open"][g] = round(float(metadata_auc(model, te)), 4)
    model = fit_metadata_model(pd.concat([r_tr, fk[fk.generator_or_method.isin(OPEN)]]), seed=SEED)
    for g in sorted(CLOSED):
        out["B_closed_scored"][g] = round(float(metadata_auc(model, pd.concat([r_ev, m[m.generator_or_method == g]]))), 4)
    out["n_eval_reals"], out["n_train_reals"] = len(r_ev), len(r_tr)
    (RD / "df26_metadata_auc.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- embed (frozen CLIP; same format as ffpp_originals.py)
def cmd_embed(recipe: str):
    import torch
    from dfd.models import build_backbone
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    name = {"r1": "clip_vitb16_frozen_r1_df26", "r2": "clip_vitb16_frozen_n2_df26"}[recipe]
    emb = ROOT / "embeddings" / name
    m = pd.read_parquet(MAN / f"df26_{recipe}.parquet", columns=["sample_id", "pixel_path"])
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
    meta = {"sample_ids": ids, "sha256": sha(npy), "shape": list(out.shape), "dtype": "float16", "dataset": ["df26"], "eval_only": True}
    (emb / "shard_00000.json").write_text(json.dumps(meta))
    with gzip.open(RD / f"{name}_shards.json.gz", "wt") as fz:
        fz.write(json.dumps({"cache_dir": f"$DFD_DATA_ROOT/embeddings/{name}", "backbone": "dfd.models.build_backbone() "
                             "ViT-B-16-quickgelu openai, contiguous attention, fp32 MPS, eval", "embedding": "per-frame image embedding, "
                             "not L2-normalised, float16", "recipe": recipe, "videos": len(ids), "bytes": npy.stat().st_size,
                             "licence": "DF26 evaluation only; closed_source rows may not feed any fitted probe",
                             "shards": {"shard_00000": {"file": "shard_00000.npy", **{k: meta[k] for k in ("sha256", "shape", "dtype", "dataset", "sample_ids")}}}}))
    print(f"embedded {recipe} {len(ids)} videos ({len(ids) * 8} images) in {el:.0f}s = {len(ids) * 8 / el:.1f} img/s -> {npy} "
          f"({npy.stat().st_size / 1e6:.1f} MB)", flush=True)


# ---------------------------------------------------------------- index (in git; metadata only)
def cmd_index():
    cols = ["sample_id", "label", "generator_or_method", "closed_source", "eval_only", "split", "pair_id", "extraction_recipe_version",
            "width", "height", "frame_rate", "duration_sec", "video_bitrate_bps", "codec", "pixel_path"]
    m = pd.concat([pd.read_parquet(MAN / f"df26_{r}.parquet", columns=cols) for r in ("r1", "r2")])
    m.to_csv(RD / "df26_manifest_index.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    print(len(m), m.groupby("extraction_recipe_version").size().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["verify", "build", "r2", "meta", "embed", "index"])
    ap.add_argument("--recipe", choices=["r1", "r2"], default="r1")
    a = ap.parse_args()
    MAN.mkdir(parents=True, exist_ok=True); RD.mkdir(parents=True, exist_ok=True)
    {"verify": cmd_verify, "build": cmd_build, "r2": cmd_r2, "meta": cmd_meta, "index": cmd_index,
     "embed": lambda: cmd_embed(a.recipe)}[a.cmd]()
