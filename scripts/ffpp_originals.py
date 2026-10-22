"""FF++ c23 originals (1,000 real videos): verify, recipe-r1 pixel master + manifest, frozen-CLIP embeddings, DF40 pairing check.

python scripts/ffpp_originals.py build     # ffprobe + SHA-256 + r1 pixels (first/last frame decoded) -> inventory, sha csv, manifest
python scripts/ffpp_originals.py embed     # frozen CLIP, same shard format as scripts/embed_cache.py (Prompt 18 cache)
python scripts/ffpp_originals.py pair      # DF40 full-frame face-swap fakes -> original of the target id; 300-sample check
python scripts/ffpp_originals.py verify    # rule psnr20_margin5 on all 6,143 face-swap fakes -> reports/data/df40_real_pairs.csv
python scripts/ffpp_originals.py apply     # manifest update: needs_real_pair=False exactly for verified pairs in df40_real_pairs.csv
python scripts/ffpp_originals.py split     # splits/face_side_by_original_id.csv (FF++-domain fakes inherit their original's split)

Raw videos: $DFD_DATA_ROOT/raw/ffpp/original_sequences/youtube/c23/videos (FaceForensics++ ToS: never in git).
Splits: official FF++ dataset/splits/{train,val,test}.json, saved with COMMIT.txt in $DFD_DATA_ROOT/raw/ffpp/splits.
Outputs (git): reports/data/ffpp_originals_inventory.csv, reports/data/clip_vitb16_frozen_r1_ffpp_shards.json.gz,
  reports/data/df40_real_pairs.csv, reports/data/df40_pair_check.csv, splits/face_side_by_original_id.csv
Outputs (data root): manifests/ffpp_originals_sha256.csv, manifests/ffpp_r1.parquet, pixels/ffpp/r1/.., embeddings/clip_vitb16_frozen_r1_ffpp/
"""
from __future__ import annotations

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
from dfd.data.manifest import RECIPE_VERSION, to_table  # noqa: E402
from dfd.data.sampler import decode_pixels, encode_pixels, resize224, sample_video  # noqa: E402

ROOT = Path(os.environ.get("DFD_DATA_ROOT", "/Users/nipunjoisa/dfd-data"))
RAW = ROOT / "raw" / "ffpp" / "original_sequences" / "youtube" / "c23" / "videos"
SPLITS = ROOT / "raw" / "ffpp" / "splits"
MAN = ROOT / "manifests"
EMB = ROOT / "embeddings" / "clip_vitb16_frozen_r1_ffpp"
DF40_EMB = ROOT / "embeddings" / "clip_vitb16_frozen_r1"
RD = REPO / "reports" / "data"
WORKERS = 2
BATCH_VIDEOS = 8
FACESWAP = ["blendface", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap"]
TALKING = ["sadtalker", "wav2lip"]
COS_MIN = 0.999
N_CHECK = 300


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def sid_of(vid: str) -> str:
    return f"ffpp:original_sequences/youtube/c23/videos/{vid}.mp4"


def pixel_rel(sid: str) -> str:
    x = hashlib.sha1(sid.encode()).hexdigest()
    return f"pixels/ffpp/r1/{x[:2]}/{x}.png"


def splits() -> dict[str, str]:
    out = {}
    for s in ("train", "val", "test"):
        for pair in json.loads((SPLITS / f"{s}.json").read_text()):
            for v in pair:
                out[v] = s
    return out


# ---------------------------------------------------------------- build
def work(vid: str) -> dict:
    p = RAW / f"{vid}.mp4"
    row = {"video_id": vid, "file_bytes": p.stat().st_size, "sha256": sha(p)}
    pr = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames,bit_rate"
                         ":format=duration,bit_rate", "-of", "json", str(p)], capture_output=True, text=True)
    row["ffprobe_rc"], row["ffprobe_errors"] = pr.returncode, pr.stderr.strip()[:300]
    try:
        r = sample_video(p, "pyav")            # full PyAV decode; r1 indices include frame 0 and frame N-1
    except Exception as e:  # noqa: BLE001
        return {**row, "_fail": repr(e)[:300]}
    px = r["pixels"]
    ts = r["frame_timestamps"]
    ok = (px.shape == (8, 224, 224, 3) and r["frame_indices"][0] == 0 and r["frame_indices"][-1] == r["n_decoded"] - 1
          and None not in ts and all(a < b for a, b in zip(ts, ts[1:])) and int(px.max()) != int(px.min()))
    if not ok:
        return {**row, "_fail": f"verify: idx {r['frame_indices']} n {r['n_decoded']} ts {ts}"}
    blob = encode_pixels(px, "png")
    sid = sid_of(vid)
    rel = pixel_rel(sid)
    out = ROOT / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp"); tmp.write_bytes(blob); os.replace(tmp, out)
    back = out.read_bytes()
    if back != blob or not np.array_equal(decode_pixels(back, "png"), px):
        return {**row, "_fail": "reload differs"}
    return {**row, "width": r["width"], "height": r["height"], "fps": r["frame_rate"], "frames": r["n_decoded"], "nb_packets": r["nb_packets"],
            "codec": r["codec"], "pix_fmt": r.get("pix_fmt"), "bitrate_bps": r["video_bitrate_bps"], "duration_sec": r["duration_sec"],
            "container": r["container"], "first_last_decoded": True, "frame_indices": r["frame_indices"], "frame_timestamps": ts,
            "pixel_path": rel, "pixel_bytes": len(blob), "n_constant_frames": int(sum(int(f.max()) == int(f.min()) for f in px))}


def cmd_build():
    files = sorted(RAW.glob("*.mp4"))
    ids = [f.stem for f in files]
    other = sorted(x.name for x in RAW.iterdir() if x.suffix != ".mp4")
    expect = [f"{i:03d}" for i in range(1000)]
    print(f"mp4 files {len(ids)}; missing vs 000-999: {sorted(set(expect) - set(ids))}; extra: {sorted(set(ids) - set(expect))}; "
          f"non-mp4 files: {other}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        res = list(ex.map(work, ids, chunksize=4))
    bad = [r for r in res if "_fail" in r]
    print(f"processed {len(res)} in {time.time() - t0:.0f}s; failures {len(bad)}", flush=True)
    for r in bad:
        print("FAIL", r["video_id"], r["_fail"])
    sp = splits()
    df = pd.DataFrame(res)
    df["split"] = df.video_id.map(sp)
    MAN.mkdir(exist_ok=True)
    df[["video_id", "sha256", "file_bytes"]].assign(path=lambda d: "original_sequences/youtube/c23/videos/" + d.video_id + ".mp4") \
        .to_csv(MAN / "ffpp_originals_sha256.csv", index=False)
    inv_cols = ["video_id", "width", "height", "fps", "frames", "codec", "bitrate_bps", "duration_sec", "file_bytes", "pix_fmt",
                "ffprobe_rc", "ffprobe_errors", "first_last_decoded", "split"]
    df.reindex(columns=inv_cols).to_csv(RD / "ffpp_originals_inventory.csv", index=False)
    ok = df[df["_fail"].isna()] if "_fail" in df.columns else df
    rows = []
    for r in ok.to_dict("records"):
        rows.append({"sample_id": sid_of(r["video_id"]), "source_dataset": "ffpp", "domain": "face_forgery", "label": "real",
                     "generator_or_method": None, "pair_id": None, "duration_sec": r["duration_sec"], "resolution": f"{r['width']}x{r['height']}",
                     "frame_rate": r["fps"], "codec": r["codec"], "split": r["split"], "extraction_recipe_version": RECIPE_VERSION,
                     "degradation_variant": "clean", "face_bbox": None, "frame_timestamps": r["frame_timestamps"], "frame_indices": r["frame_indices"],
                     "width": r["width"], "height": r["height"], "video_bitrate_bps": r["bitrate_bps"], "container": r["container"],
                     "archive": None, "member_path": f"original_sequences/youtube/c23/videos/{r['video_id']}.mp4", "member_bytes": r["file_bytes"],
                     "pair": None, "real_source": "youtube original", "prompt": None, "semantic_label": None, "in_label_file": None,
                     "pixel_path": r["pixel_path"], "pixel_bytes": r["pixel_bytes"], "label_source": "official_release",
                     "eval_only": False, "framing": "full_frame", "needs_real_pair": False, "video_id": r["video_id"],
                     "n_frames_decoded": r["frames"], "nb_packets": r["nb_packets"], "n_constant_frames": r["n_constant_frames"]})
    import pyarrow.parquet as pq
    pq.write_table(to_table(rows), MAN / "ffpp_r1.parquet")
    print(f"manifest rows {len(rows)}; splits {pd.Series([r['split'] for r in rows]).value_counts(dropna=False).to_dict()}", flush=True)

    # ASUS copies (Prompt 21 Part A) vs these, by file name
    asus = RD / "ff_originals_inventory.csv"
    if asus.exists():
        a = pd.read_csv(asus, dtype={"video_id": str}).merge(df[["video_id", "sha256", "frames", "width", "height"]], on="video_id",
                                                              how="left", suffixes=("_asus", "_ffpp"))
        same = (a.sha256_asus == a.sha256_ffpp)
        print(f"ASUS check: {len(a)} ASUS originals, found here {a.sha256_ffpp.notna().sum()}, SHA-256 identical {same.sum()}; "
              f"differ: {a.loc[~same, 'video_id'].tolist()}", flush=True)
        a.assign(sha_identical=same).to_csv(ROOT / "scratch" / "m17_asus_check.csv", index=False)


# ---------------------------------------------------------------- embed (same format as scripts/embed_cache.py)
def cmd_embed():
    import torch
    from dfd.models import build_backbone
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    m = pd.read_parquet(MAN / "ffpp_r1.parquet", columns=["sample_id", "pixel_path"])
    ids, paths = list(m.sample_id), list(m.pixel_path)
    EMB.mkdir(parents=True, exist_ok=True)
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
    npy = EMB / "shard_00000.npy"
    tmp = EMB / "shard_00000.tmp.npy"
    np.save(tmp, out); os.replace(tmp, npy)
    meta = {"sample_ids": ids, "sha256": sha(npy), "shape": list(out.shape), "dtype": "float16", "dataset": ["ffpp"]}
    (EMB / "shard_00000.json").write_text(json.dumps(meta))
    with gzip.open(RD / "clip_vitb16_frozen_r1_ffpp_shards.json.gz", "wt") as fz:
        fz.write(json.dumps({"cache_dir": "$DFD_DATA_ROOT/embeddings/clip_vitb16_frozen_r1_ffpp", "backbone": "dfd.models.build_backbone() "
                             "ViT-B-16-quickgelu openai, contiguous attention, fp32 MPS, eval", "embedding": "per-frame image embedding, "
                             "not L2-normalised, float16", "recipe": "r1", "videos": len(ids), "bytes": npy.stat().st_size,
                             "shards": {"shard_00000": {"file": "shard_00000.npy", **{k: meta[k] for k in ("sha256", "shape", "dtype", "dataset", "sample_ids")}}}}))
    print(f"embedded {len(ids)} videos ({len(ids) * 8} images) in {el:.0f}s = {len(ids) * 8 / el:.1f} img/s -> {npy} ({npy.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------- pairing check
def frames_at(path: Path, idx: list[int]) -> tuple[np.ndarray | None, list[int], int]:
    import av
    want, got, n = set(idx), {}, 0
    with av.open(str(path)) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(st)):
            n = i + 1
            if i in want:
                got[i] = resize224(fr.to_ndarray(format="rgb24"))
    keep = [k for k, i in enumerate(idx) if i in got]                    # a fake can be 1-2 frames longer than its original
    return (np.stack([got[idx[k]] for k in keep]) if keep else None), keep, n


def cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32); b = b.astype(np.float32)
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))


def psnr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return 10 * np.log10(255 ** 2 / np.maximum(mse, 1e-10))


def cmd_pair():
    """Each sampled fake is compared with BOTH originals named in its id (first and second 3-digit id), at the fake's own
    r1 frame indices: frozen-CLIP cosine per frame and pixel PSNR per frame (224x224 r1 pixels). The original whose frames
    match (higher PSNR) is the background (real) video. The per-method position rule is the majority over the sample; it is
    then applied by name to every fake of that method. verified = the stated criterion: cosine > 0.999 on all 8 frames."""
    import torch
    from dfd.models import build_backbone
    d = pd.read_parquet(MAN / "df40_r1.parquet")
    ff = pd.read_parquet(MAN / "ffpp_r1.parquet")
    have = set(ff.video_id)
    full = d[d.framing == "full_frame"]
    print("full-frame DF40 fakes:", len(full), full.generator_or_method.value_counts().to_dict())
    fs = full[full.generator_or_method.isin(FACESWAP)].copy()
    m = fs.video_id.str.fullmatch(r"(\d{3})_(\d{3})")
    print("face-swap fakes", len(fs), "with ttt_sss names", int(m.sum()), "others", fs.loc[~m, "video_id"].tolist()[:10])
    fs["id1"], fs["id2"] = fs.video_id.str[:3], fs.video_id.str[4:7]
    print("both ids among the 1,000:", int((fs.id1.isin(have) & fs.id2.isin(have)).sum()), "of", len(fs))
    th = full[full.generator_or_method.isin(TALKING)].copy()
    th["id1"], th["id2"] = th.video_id.str[:3], None

    sm = json.loads(gzip.open(RD / "clip_vitb16_frozen_r1_shards.json.gz", "rt").read())["shards"]
    loc = {s: (k, j) for k, v in sm.items() for j, s in enumerate(v["sample_ids"])}
    ffm = ff.set_index("video_id")
    rng = np.random.default_rng(0)
    per = {g: N_CHECK // len(FACESWAP) + (1 if i < N_CHECK % len(FACESWAP) else 0) for i, g in enumerate(FACESWAP)}
    pick = pd.concat([g.iloc[rng.choice(len(g), min(per[k], len(g)), replace=False)] for k, g in fs.groupby("generator_or_method")])
    th_pick = pd.concat([g.iloc[rng.choice(len(g), 20, replace=False)] for _, g in th.groupby("generator_or_method")])

    dev = torch.device("mps")
    model = build_backbone().to(dev).eval()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    shards: dict = {}

    def fake_emb(sid):
        k, j = loc[sid]
        if k not in shards:
            shards.clear(); shards[k] = np.load(DF40_EMB / sm[k]["file"], mmap_mode="r")
        return np.asarray(shards[k][j], np.float32)

    def embed(px):
        with torch.no_grad():
            x = torch.from_numpy(px).permute(0, 3, 1, 2).float().div_(255)
            return model(((x - mean) / std).to(dev)).float().cpu().numpy()

    rows = []
    t0 = time.time()
    for r in pd.concat([pick, th_pick]).sort_values("sample_id").to_dict("records"):
        fe = fake_emb(r["sample_id"])
        fpx = decode_pixels((ROOT / r["pixel_path"]).read_bytes(), "png")
        idx = [int(i) for i in r["frame_indices"]]
        rec = {"video_id": r["video_id"], "method": r["generator_or_method"], "fake_frames": r["n_frames_decoded"],
               "fake_res": r["resolution"], "fake_fps": r["frame_rate"]}
        for pos in ("id1", "id2"):
            vid = r[pos]
            if vid is None or vid not in have:
                continue
            opx, keep, on = frames_at(RAW / f"{vid}.mp4", idx)
            o = ffm.loc[vid]
            rec.update({f"{pos}": vid, f"{pos}_frames": on, f"{pos}_res": o.resolution, f"{pos}_fps": o.frame_rate})
            rec[f"{pos}_n_compared"] = len(keep)
            if opx is None:
                rec[f"{pos}_note"] = "all fake indices beyond original length"; continue
            if len(keep) < len(idx):
                rec[f"{pos}_note"] = f"{len(idx) - len(keep)} fake index(es) beyond original length; compared {len(keep)}"
            c, p = cos(fe[keep], embed(opx)), psnr(fpx[keep], opx)
            rec.update({f"{pos}_cos_min": float(c.min()), f"{pos}_cos_median": float(np.median(c)), f"{pos}_cos_mean": float(c.mean()),
                        f"{pos}_cos_max": float(c.max()), f"{pos}_n_over": int((c > COS_MIN).sum()),
                        f"{pos}_psnr_min": float(p.min()), f"{pos}_psnr_median": float(np.median(p))})
        rows.append(rec)
    print(f"checked {len(rows)} fakes in {time.time() - t0:.0f}s", flush=True)
    chk = pd.DataFrame(rows)
    p1, p2 = chk.get("id1_psnr_median", pd.Series(np.nan, index=chk.index)), chk.get("id2_psnr_median", pd.Series(np.nan, index=chk.index))
    chk["match_pos"] = np.where(p1.fillna(-1) >= p2.fillna(-1), "id1", "id2")
    chk.loc[p1.isna() & p2.isna(), "match_pos"] = None
    chk["match_psnr_median"] = np.where(chk.match_pos == "id1", p1, p2)
    chk["other_psnr_median"] = np.where(chk.match_pos == "id1", p2, p1)
    chk["match_cos_min"] = np.where(chk.match_pos == "id1", chk.get("id1_cos_min"), chk.get("id2_cos_min"))
    for k in ("cos_mean", "cos_max", "n_over"):
        chk[f"match_{k}"] = np.where(chk.match_pos == "id1", chk.get(f"id1_{k}"), chk.get(f"id2_{k}"))
    chk["match_cos_median"] = np.where(chk.match_pos == "id1", chk.get("id1_cos_median"), chk.get("id2_cos_median"))
    chk["other_cos_median"] = np.where(chk.match_pos == "id1", chk.get("id2_cos_median"), chk.get("id1_cos_median"))
    chk["verified_cos999"] = np.where(chk.match_cos_min > COS_MIN, "Y", "N")
    chk.to_csv(RD / "df40_pair_check.csv", index=False)

    s = chk[chk.method.isin(FACESWAP)]
    rule = s.groupby("method").match_pos.agg(lambda v: v.value_counts().idxmax()).to_dict()
    summ = s.groupby("method").agg(n=("video_id", "size"), pos_id1=("match_pos", lambda v: (v == "id1").sum()),
                                   pos_id2=("match_pos", lambda v: (v == "id2").sum()),
                                   psnr_match_med=("match_psnr_median", "median"), psnr_match_min=("match_psnr_median", "min"),
                                   psnr_other_med=("other_psnr_median", "median"), psnr_other_max=("other_psnr_median", "max"),
                                   cos_match_min_med=("match_cos_min", "median"), cos_match_min_max=("match_cos_min", "max"),
                                   cos_other_med=("other_cos_median", "median"),
                                   verified_cos999=("verified_cos999", lambda v: (v == "Y").sum()))
    summ["rule"] = summ.index.map(rule)
    print(summ.to_string())
    t = chk[chk.method.isin(TALKING)]
    print(t.groupby("method")[["id1_cos_min", "id1_cos_median", "id1_psnr_median", "id1_psnr_min"]].median().to_string())
    summ.to_csv(RD / "df40_pair_check_summary.csv")

    # df40_real_pairs.csv (Prompt 20 step 6 wrote it first): extend in its schema; its rows and values are kept as they are,
    # new columns are added; a new row is appended for every mapped fake not already present as (method, fake, original)
    fs["real_video_id"] = np.where(fs.generator_or_method.map(rule) == "id1", fs.id1, fs.id2)
    fs.loc[~fs.real_video_id.isin(have), "real_video_id"] = None
    print("mapped to an original among the 1,000:", fs.real_video_id.notna().groupby(fs.generator_or_method).sum().to_dict())
    role = {"id1": "first id (target/driven identity)", "id2": "second id (background video; name is source_target)"}
    ck = chk.set_index(["method", "video_id"])
    new = []
    for r in fs[fs.real_video_id.notna()].to_dict("records"):
        k = (r["generator_or_method"], r["video_id"])
        c = ck.loc[k] if k in ck.index else None
        g = (lambda f: None if c is None or pd.isna(c[f]) else c[f])
        rnd = (lambda x, n=5: None if x is None else round(float(x), n))
        new.append({"ff_original": r["real_video_id"], "df40_method": k[0], "df40_sample_id": r["sample_id"], "df40_video_id": k[1],
                    "name_role": role[rule[k[0]]], "cos_min": rnd(g("match_cos_min")), "cos_mean": rnd(g("match_cos_mean")),
                    "cos_max": rnd(g("match_cos_max")), "frames_over_0.999": None if g("match_n_over") is None else int(g("match_n_over")),
                    "sha_identical": None, "confirmed": None if c is None else bool(c["verified_cos999"] == "Y"),
                    "video_id": k[1], "real_video_id": r["real_video_id"], "method": k[0],
                    "verified": "Y" if c is not None and c["verified_cos999"] == "Y" else "N", "checked_m17": "Y" if c is not None else "N",
                    "psnr_match_median": rnd(g("match_psnr_median"), 2), "psnr_other_id_median": rnd(g("other_psnr_median"), 2),
                    "rule_agrees": None if c is None else ("Y" if c["match_pos"] == rule[k[0]] else "N"), "added_by": "m17", "note": None})
    new = pd.DataFrame(new)
    pth = RD / "df40_real_pairs.csv"
    old = pd.read_csv(pth, dtype=str) if pth.exists() else pd.DataFrame(columns=new.columns)
    n_old = len(old)
    if "added_by" not in old.columns:          # first extension: fill the new columns for Prompt 20's rows (their values untouched)
        old["video_id"], old["real_video_id"], old["method"] = old.df40_video_id, old.ff_original, old.df40_method
        old["verified"] = np.where(old.confirmed == "True", "Y", "N")
        old["added_by"] = "P20"
        old["note"] = np.where((old.df40_method == "fsgan") & (old.ff_original == old.df40_video_id.str[:3]),
                               "m17: fsgan background is the second id; this first-id pairing is wrong", None)
    key = set(zip(old.df40_method, old.df40_video_id, old.ff_original))
    add = new[[k not in key for k in zip(new.df40_method, new.df40_video_id, new.ff_original)]]
    out = pd.concat([old, add.astype(object)], ignore_index=True)
    out.to_csv(pth, index=False)
    print(f"df40_real_pairs.csv: {n_old} existing rows kept, {len(add)} rows appended, {len(new) - len(add)} already present; "
          f"verified Y total {int((out.verified == 'Y').sum())}")
    fs[["sample_id", "video_id", "generator_or_method", "real_video_id"]].to_csv(ROOT / "scratch" / "m17_faceswap_mapping.csv", index=False)

# ---------------------------------------------------------------- verification rule psnr20_margin5 (all face-swap fakes)
RULE = "psnr20_margin5"
PSNR_MIN, MARGIN_MIN = 20.0, 5.0
REAL_POS = {"fsgan": "id2"}            # measured in `pair` (37/37); every other face-swap method: id1


def mse_job(args):
    """One original, decoded once: per-frame MSE against every fake that names it, at the fake's own r1 indices."""
    vid, fakes = args
    import av
    want = {i for _, _, idx in fakes for i in idx}
    got, n = {}, 0
    with av.open(str(RAW / f"{vid}.mp4")) as c:
        st = c.streams.video[0]; st.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(st)):
            n = i + 1
            if i in want:
                got[i] = resize224(fr.to_ndarray(format="rgb24")).astype(np.float32)
    out = []
    for key, pix_path, idx in fakes:
        fpx = decode_pixels((ROOT / pix_path).read_bytes(), "png").astype(np.float32)
        mse = [float(((fpx[k] - got[i]) ** 2).mean()) if i in got else None for k, i in enumerate(idx)]
        out.append((key, vid, mse, n))
    return out


def pooled_psnr(mse: list) -> tuple[float | None, int]:
    m = [x for x in mse if x is not None]
    return (float(10 * np.log10(255 ** 2 / max(np.mean(m), 1e-10))) if m else None), len(m)


def cmd_verify():
    d = pd.read_parquet(MAN / "df40_r1.parquet")
    fs = d[(d.framing == "full_frame") & d.generator_or_method.isin(FACESWAP)].copy()
    fs["id1"], fs["id2"] = fs.video_id.str[:3], fs.video_id.str[4:7]
    fs["real"] = np.where(fs.generator_or_method.map(REAL_POS).fillna("id1") == "id1", fs.id1, fs.id2)
    fs["other"] = np.where(fs.real == fs.id1, fs.id2, fs.id1)
    jobs: dict[str, list] = {}
    for r in fs.itertuples():
        for vid in {r.id1, r.id2}:
            jobs.setdefault(vid, []).append((r.sample_id, r.pixel_path, [int(i) for i in r.frame_indices]))
    print(f"face-swap fakes {len(fs)}; originals to decode {len(jobs)}; fake-original comparisons {sum(map(len, jobs.values()))}", flush=True)
    t0 = time.time(); res = {}
    with ProcessPoolExecutor(WORKERS) as ex:
        for k, out in enumerate(ex.map(mse_job, sorted(jobs.items()), chunksize=2)):
            for key, vid, mse, n in out:
                res[(key, vid)] = (mse, n)
            if (k + 1) % 100 == 0:
                print(f"{time.strftime('%T')} originals {k + 1}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for r in fs.itertuples():
        pm, nm = pooled_psnr(res[(r.sample_id, r.real)][0])
        po, no = pooled_psnr(res[(r.sample_id, r.other)][0])
        margin = None if pm is None else pm - (po if po is not None else -np.inf)
        ok = pm is not None and pm >= PSNR_MIN and margin >= MARGIN_MIN
        rows.append({"df40_sample_id": r.sample_id, "psnr_matched": pm, "psnr_best_other": po, "margin": margin,
                     "n_frames_compared": nm, "verified_new": "Y" if ok else "N"})
    v = pd.DataFrame(rows)
    print(f"done in {time.time() - t0:.0f}s; verified {int((v.verified_new == 'Y').sum())} of {len(v)}", flush=True)

    # df40_real_pairs.csv: one row per face-swap fake with its correct original; Prompt 20 rows kept (fsgan ones corrected)
    pth = RD / "df40_real_pairs.csv"
    t = pd.read_csv(pth, dtype=str, keep_default_na=False).replace("", None)
    real = fs.set_index("sample_id").real
    bad = (t.added_by == "P20") & (t.df40_method == "fsgan") & (t.ff_original != t.df40_sample_id.map(real))
    t.loc[bad, "note"] = ("fixed m17 follow-up: original was the first id " + t.loc[bad, "ff_original"] +
                          " (wrong; fsgan background is the second id); P20 cos_*/frames_over values were measured against that first id")
    t.loc[bad, "ff_original"] = t.loc[bad, "df40_sample_id"].map(real)
    t.loc[bad, "real_video_id"] = t.loc[bad, "ff_original"]
    t.loc[bad, "name_role"] = "second id (background video; name is source_target)"
    dup = t.duplicated(["df40_method", "df40_video_id", "ff_original"], keep="first")      # m17 rows that duplicate a fixed P20 row
    print(f"fsgan P20 rows fixed: {int(bad.sum())}; duplicate rows dropped: {int(dup.sum())} ({t[dup].added_by.value_counts().to_dict()})")
    t = t[~dup].drop(columns=[c for c in ("psnr_matched", "psnr_best_other", "margin", "n_frames_compared", "rule_version") if c in t.columns])
    t = t.merge(v, on="df40_sample_id", how="left")
    isfs = t.df40_method.isin(FACESWAP)
    t.loc[isfs, "verified"] = t.loc[isfs, "verified_new"]
    t.loc[isfs, "rule_version"] = RULE
    t = t.drop(columns="verified_new")
    for c in ("psnr_matched", "psnr_best_other", "margin"):
        t[c] = t[c].astype(float).round(3)
    assert t[isfs].df40_sample_id.is_unique and isfs.sum() == len(fs), (isfs.sum(), len(fs))
    assert (t[isfs].ff_original == t[isfs].df40_sample_id.map(real)).all()
    t.to_csv(pth, index=False)
    s = t[isfs]
    print(s.groupby("df40_method").agg(n=("verified", "size"), verified=("verified", lambda x: (x == "Y").sum()),
                                       psnr_matched_min=("psnr_matched", "min"), psnr_matched_med=("psnr_matched", "median"),
                                       psnr_other_max=("psnr_best_other", "max"), margin_min=("margin", "min"),
                                       compared_lt8=("n_frames_compared", lambda x: (x < 8).sum())).to_string())
    print(f"rows {len(t)}: face-swap {isfs.sum()}, other {(~isfs).sum()}; verified Y {int((t.verified == 'Y').sum())}")


def cmd_apply():
    """Manifest update (manifests are gitignored parquet in the data root; this regenerates the update from the committed CSV)."""
    t = pd.read_csv(RD / "df40_real_pairs.csv", dtype=str)
    ok = set(t.loc[(t.verified == "Y") & (t.rule_version == RULE), "df40_sample_id"])
    path = MAN / "df40_r1.parquet"
    d = pd.read_parquet(path)
    before = d.needs_real_pair.value_counts().to_dict()
    bak = MAN / "df40_r1.before_m17_apply.parquet"
    if not bak.exists():
        import shutil
        shutil.copy2(path, bak)
    assert ok <= set(d.sample_id)
    d["needs_real_pair"] = ~d.sample_id.isin(ok)
    import pyarrow.parquet as pq
    tmp = path.with_suffix(".tmp.parquet")
    pq.write_table(to_table(d.to_dict("records")), tmp); os.replace(tmp, path)
    after = pd.read_parquet(path, columns=["generator_or_method", "needs_real_pair"])
    print(f"needs_real_pair before {before} after {after.needs_real_pair.value_counts().to_dict()}")
    print(after[~after.needs_real_pair].generator_or_method.value_counts().to_dict())


# ---------------------------------------------------------------- face-side split by original id
def cmd_split():
    """Every FF++-domain fake inherits the official FF++ split of its ORIGINAL id (not DF40's split). Measured mappings:
    face-swap (psnr20_margin5 run; fsgan = second id), wav2lip/sadtalker (first id; 20+20 sample). Reenactment (256x256,
    face_crop_native, eval_only): first id INFERRED from the naming, not measured."""
    sp = splits()
    d = pd.read_parquet(MAN / "df40_r1.parquet", columns=["sample_id", "video_id", "generator_or_method", "framing", "archive"])
    d["id1"], d["id2"] = d.video_id.str[:3], d.video_id.str[4:7].where(d.video_id.str.fullmatch(r"\d{3}_\d{3}"))
    d["original_id"] = np.where(d.generator_or_method == "fsgan", d.id2, d.id1)
    d["other_id"] = np.where(d.generator_or_method == "fsgan", d.id1, d.id2)
    d["basis"] = np.select([d.generator_or_method.isin(FACESWAP), d.generator_or_method.isin(TALKING)],
                           ["measured_psnr_all", "measured_sample_first_id"], "inferred_first_id")
    d["role"] = d.original_id.map(sp)
    d["other_id_role"] = d.other_id.map(sp)
    d["df40_split"] = d.archive.str.split("/").str[0]
    reals = pd.DataFrame({"sample_id": [sid_of(v) for v in sorted(sp)], "video_id": sorted(sp), "generator_or_method": "original",
                          "original_id": sorted(sp), "basis": "self", "role": [sp[v] for v in sorted(sp)], "other_id": None,
                          "other_id_role": None, "df40_split": None})
    out = pd.concat([reals, d[reals.columns]], ignore_index=True).rename(columns={"generator_or_method": "method"})
    out = out[["video_id", "original_id", "role", "method", "sample_id", "basis", "other_id", "other_id_role", "df40_split"]]
    assert out.role.notna().all() and out.sample_id.is_unique
    assert (out.groupby("original_id").role.nunique() == 1).all()
    dest = REPO / "splits" / "face_side_by_original_id.csv"
    out.to_csv(dest, index=False)
    f = out[out.method != "original"]
    print(f"wrote {dest}: {len(out)} rows ({len(out) - len(f)} originals + {len(f)} DF40 fakes)")
    print(pd.crosstab(f.method, f.role, margins=True).to_string())
    print("DF40 split of these fakes:", f.df40_split.value_counts().to_dict())
    mv = f[f.role != f.df40_split]
    print("moved from DF40 train to:", mv.role.value_counts().to_dict(), "per method:", mv.groupby("method").size().to_dict())
    x = f[f.other_id.notna() & (f.other_id_role != f.role)]
    print("fakes whose OTHER named id (identity/driver) lies in a different role:", len(x), x.groupby("method").size().to_dict())


if __name__ == "__main__":
    {"build": cmd_build, "embed": cmd_embed, "pair": cmd_pair, "verify": cmd_verify, "apply": cmd_apply, "split": cmd_split}[sys.argv[1]]()
