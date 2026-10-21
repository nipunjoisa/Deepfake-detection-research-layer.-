"""FF++ originals for the DF40 pairing check: inventory, recipe-r1 pixel master, frozen-CLIP embeddings, determinism check.

python scripts/ff_originals_embed.py [--originals-dir <.../original_sequences/youtube/c23/videos>] [--df40-json <faceswap_ff.json>]

The set = FF++ c23 original videos on this machine whose id appears among DF40's face-swap FF real videos (faceswap_ff.json,
real entries, all splits). Outputs:
  reports/data/ff_originals_inventory.csv        (committed)  video_id, path, sha256, width, height, fps, frames, codec, ...
  data/ff_originals_r1_embeddings.npz            (committed)  one float16 array [8, 512] per video id + __meta__ JSON
  <data_root>/pixels/FFppOriginals/r1/..png      (not in git) r1 pixel master, 8 frames per video
  reports/data/ff_originals_determinism.json     (committed)  repeat-run differences
Embedding = frozen OpenAI CLIP ViT-B/16 vision tower, dfd.models.build_backbone() (contiguous attention), fp32, eval mode,
no_grad, output of the projection layer (512-d, NOT L2-normalised), input = r1 pixels / 255, CLIP mean/std.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.clip_dataset import CLIP_MEAN, CLIP_STD  # noqa: E402
from dfd.data.sampler import encode_pixels, sample_video  # noqa: E402
from dfd.models import build_backbone  # noqa: E402
from dfd.utils.config import data_root  # noqa: E402

DEFAULT_DIR = r"C:\Users\nipun\Desktop\Nipun\projects\Deepfake detection project\data\original_sequences\youtube\c23\videos"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def df40_real_ids(json_path: Path) -> dict[str, list[str]]:
    j = json.loads(json_path.read_text())["faceswap_ff"]
    out: dict[str, set] = {}
    for split, vids in j["faceswap_Real"].items():
        for k in vids:
            out.setdefault(k.replace("_faceswap", ""), set()).add(split)
    return {k: sorted(v) for k, v in out.items()}


def to_tensor(pixels: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(pixels)).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - CLIP_MEAN) / CLIP_STD


@torch.no_grad()
def embed(model, pixels_list: list[np.ndarray], device, batch_videos: int = 4) -> list[np.ndarray]:
    out = []
    for i in range(0, len(pixels_list), batch_videos):
        x = torch.cat([to_tensor(p) for p in pixels_list[i:i + batch_videos]]).to(device)
        e = model(x).float().cpu().numpy()
        out += [e[j * 8:(j + 1) * 8] for j in range(len(pixels_list[i:i + batch_videos]))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--originals-dir", default=DEFAULT_DIR)
    ap.add_argument("--df40-json", default=str(data_root() / "scratch" / "df40_json" / "faceswap_ff.json"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    root = data_root()
    src = Path(a.originals_dir)
    df40 = df40_real_ids(Path(a.df40_json))
    local = {p.stem: p for p in sorted(src.glob("*.mp4"))}
    ids = sorted(set(local) & set(df40))
    print(f"local originals {len(local)}, DF40 real ids {len(df40)}, intersection {len(ids)}", flush=True)

    rows, pix, meta_idx, meta_ts = [], {}, {}, {}
    t0 = time.time()
    for vid in ids:
        p = local[vid]
        r = sample_video(p, "pyav")
        sid = f"ffpporig:{vid}"
        h = hashlib.sha1(sid.encode()).hexdigest()
        out = root / "pixels" / "FFppOriginals" / "r1" / h[:2] / f"{h}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(encode_pixels(r["pixels"], "png"))
        pix[vid] = r["pixels"]
        meta_idx[vid], meta_ts[vid] = r["frame_indices"], r["frame_timestamps"]
        rows.append({"video_id": vid, "path": f"original_sequences/youtube/c23/videos/{p.name}", "sha256": sha256(p),
                     "width": r["width"], "height": r["height"], "fps": r["frame_rate"], "frames": r["n_decoded"], "codec": r["codec"],
                     "duration_sec": r["duration_sec"], "file_bytes": r["file_bytes"], "pix_fmt": r["pix_fmt"], "container": r["container"],
                     "df40_splits": "+".join(df40[vid])})
    inv = pd.DataFrame(rows)
    (REPO / "reports" / "data").mkdir(parents=True, exist_ok=True)
    inv.to_csv(REPO / "reports" / "data" / "ff_originals_inventory.csv", index=False)
    print(f"inventory + pixel master: {len(inv)} videos in {time.time() - t0:.0f}s; resolutions {inv.groupby(['width','height']).size().to_dict()}", flush=True)

    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else ("cpu" if a.device == "auto" else a.device))
    model = build_backbone().to(device).eval()
    t1 = time.time()
    embs = embed(model, [pix[v] for v in ids], device)
    print(f"embeddings on {device}: {time.time() - t1:.0f}s", flush=True)
    meta = {"recipe": "r1", "model": "ViT-B-16-quickgelu / openai, dfd.models.build_backbone() contiguous attention, fp32, eval",
            "embedding": "projection output, 512-d, not L2-normalised, stored float16, one array [8,512] per video id",
            "input": "r1 pixels (8 frames, PIL bicubic stretch to 224x224) /255, CLIP mean/std", "device_used": str(device),
            "torch": torch.__version__, "frame_indices": meta_idx, "frame_timestamps": meta_ts, "n_videos": len(ids),
            "source": "FF++ c23 originals present locally and listed as real in DF40 faceswap_ff.json"}
    out_npz = REPO / "data" / "ff_originals_r1_embeddings.npz"
    out_npz.parent.mkdir(exist_ok=True)
    np.savez_compressed(out_npz, **{v: e.astype(np.float16) for v, e in zip(ids, embs)}, __meta__=np.array(json.dumps(meta)))
    print(f"wrote {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB)", flush=True)

    # ---- determinism: 10 videos run twice (fresh sampling, fresh embedding), plus batch-composition and CPU/GPU spread
    rng = np.random.default_rng(0)
    pick = [ids[i] for i in sorted(rng.choice(len(ids), 10, replace=False))]
    det = {"videos": pick}
    px2 = {v: sample_video(local[v], "pyav")["pixels"] for v in pick}
    det["pixels_identical_on_resample"] = bool(all(np.array_equal(px2[v], pix[v]) for v in pick))
    from dfd.data.sampler import decode_pixels
    det["pixels_identical_png_roundtrip"] = bool(all(np.array_equal(decode_pixels(encode_pixels(pix[v], "png")), pix[v]) for v in pick))
    e_a = embed(model, [pix[v] for v in pick], device)
    e_b = embed(model, [pix[v] for v in pick], device)
    det["embedding_rerun_max_abs_diff_fp32"] = float(max(np.abs(x - y).max() for x, y in zip(e_a, e_b)))
    det["embedding_rerun_bitwise_equal_fp32"] = bool(all(np.array_equal(x, y) for x, y in zip(e_a, e_b)))
    e_one = [embed(model, [pix[v]], device, 1)[0] for v in pick]
    det["embedding_batch1_vs_batch4_max_abs_diff_fp32"] = float(max(np.abs(x - y).max() for x, y in zip(e_a, e_one)))
    stored = {v: np.load(out_npz)[v] for v in pick}
    det["stored_fp16_equals_rerun_cast_to_fp16"] = bool(all(np.array_equal(stored[v], x.astype(np.float16)) for v, x in zip(pick, e_a)))
    det["fp16_storage_max_abs_error"] = float(max(np.abs(stored[v].astype(np.float32) - x).max() for v, x in zip(pick, e_a)))
    det["embedding_abs_max_value"] = float(max(np.abs(x).max() for x in e_a))
    cpu_model = build_backbone().eval()
    e_cpu = embed(cpu_model, [pix[v] for v in pick[:3]], torch.device("cpu"))
    det["cpu_vs_device_max_abs_diff_fp32_(3_videos)"] = float(max(np.abs(x - y).max() for x, y in zip(e_cpu, e_a[:3])))
    det["cpu_vs_device_min_cosine"] = float(min(((x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))).min() for x, y in zip(e_cpu, e_a[:3])))
    (REPO / "reports" / "data" / "ff_originals_determinism.json").write_text(json.dumps(det, indent=1))
    print(json.dumps(det, indent=1))


if __name__ == "__main__":
    main()
