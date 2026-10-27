"""P42: stage-by-stage diagnosis of the cross-machine logit gap on one video (FF++ original 008.mp4). Portable (Mac / ASUS); hashes and numbers only.

python scripts/m42_gap.py --machine mac|asus --src <008.mp4> --checkpoint <frozen/layer1_v1/best.pt> [--master <stored r2 master png>] -> reports/data/m42_gap_<machine>.json
Stages: (1) source sha256/size/ffprobe; (2a) N2 re-encode (dfd.infer.video.n2_reencode) -> sha256/size/ffprobe, (2b) r1 sampler -> frame indices + sha256 of the 8x224x224x3 uint8 array,
(2c) per-frame mean pixel value; (3) fp32 mean-frame embedding (L2 norm, first 8 values) and video logit on the GPU (MPS/CUDA) and on CPU, from the fresh pixels;
(4) the same from the stored r2 master (decoded PNG) if given and present.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.sampler import decode_pixels, sample_video  # noqa: E402
from dfd.export.layer1 import embed_and_logit, load_classifier  # noqa: E402
from dfd.infer.predict import pixels_to_tensor  # noqa: E402
from dfd.infer.video import n2_reencode, sha256_file  # noqa: E402


def ffprobe(p):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,profile,width,height,r_frame_rate,avg_frame_rate,pix_fmt,bit_rate,nb_frames:format=duration,bit_rate,size",
                        "-of", "json", str(p)], capture_output=True, text=True)
    j = json.loads(r.stdout); s = j["streams"][0]; f = j["format"]
    return {"codec": s.get("codec_name"), "profile": s.get("profile"), "width": s.get("width"), "height": s.get("height"), "r_frame_rate": s.get("r_frame_rate"), "avg_frame_rate": s.get("avg_frame_rate"),
            "pix_fmt": s.get("pix_fmt"), "stream_bit_rate": s.get("bit_rate"), "nb_frames": s.get("nb_frames"), "duration": f.get("duration"), "format_bit_rate": f.get("bit_rate"), "format_size": f.get("size")}


def run(model, px, dev):
    m = model.to(dev)
    e, l = embed_and_logit(m, pixels_to_tensor(px), dev)
    return {"device": str(dev), "logit": round(float(l[0]), 6), "embedding_l2": round(float(np.linalg.norm(e[0])), 6), "embedding_first8": [round(float(x), 6) for x in e[0][:8]]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--machine", required=True); ap.add_argument("--src", required=True); ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--master", default=None); a = ap.parse_args()
    src = Path(a.src)
    out = {"machine": a.machine, "platform": platform.platform(), "torch": torch.__version__, "checkpoint_sha256": sha256_file(a.checkpoint),
           "ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0],
           "source": {"sha256": sha256_file(src), "bytes": src.stat().st_size, "ffprobe": ffprobe(src)}}
    with tempfile.TemporaryDirectory() as td:
        enc = Path(td) / "n2.mp4"; n2_reencode(src, enc)
        out["reencode"] = {"sha256": sha256_file(enc), "bytes": enc.stat().st_size, "ffprobe": ffprobe(enc)}
        s = sample_video(enc, "pyav")
    px = s["pixels"]
    out["sampler"] = {"frame_indices": [int(i) for i in s["frame_indices"]], "n_decoded": int(s["n_decoded"]), "pixels_shape": list(px.shape), "pixels_sha256": hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest(),
                      "per_frame_mean": [round(float(f.mean()), 4) for f in px]}
    gpu = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model, _ = load_classifier(a.checkpoint, torch.device("cpu"))
    out["fresh_encode"] = {"gpu": run(model, px, gpu), "cpu": run(model, px, torch.device("cpu"))}
    mp = Path(a.master) if a.master else None
    if mp is not None and mp.exists():
        mpx = decode_pixels(mp.read_bytes(), "png")
        out["stored_master"] = {"path_name": mp.name, "file_sha256": sha256_file(mp), "pixels_sha256": hashlib.sha256(np.ascontiguousarray(mpx).tobytes()).hexdigest(), "per_frame_mean": [round(float(f.mean()), 4) for f in mpx],
                                "equal_to_fresh_pixels": bool(np.array_equal(mpx, px)), "max_abs_pixel_diff_vs_fresh": int(np.abs(mpx.astype(int) - px.astype(int)).max()),
                                "gpu": run(model, mpx, gpu), "cpu": run(model, mpx, torch.device("cpu"))}
    else:
        out["stored_master"] = None
    (REPO / "reports" / "data" / f"m42_gap_{a.machine}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
