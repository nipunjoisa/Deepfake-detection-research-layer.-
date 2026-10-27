"""m42: cross-machine logit gap diagnosis on FF++ original 008.mp4. Usage: python m42_gap.py <machine> <repo> <source.mp4> <frozen_dir> <data_root> <master_png_rel_or_empty> <out_json>"""
import hashlib, json, os, shutil, subprocess, sys, platform
from pathlib import Path

machine, repo, src, frozen, root, master_rel, out_json = sys.argv[1:8]
sys.path.insert(0, str(Path(repo) / "src"))
import numpy as np
import torch
from dfd.data.sampler import sample_video, decode_pixels
from dfd.infer.video import n2_reencode
from dfd.infer.predict import Predictor
from dfd.utils.provenance import provenance

work = Path(root) / "scratch" / "m42"
work.mkdir(parents=True, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,pix_fmt,bit_rate,nb_frames,duration:format=duration,bit_rate,format_name,size",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    s, f = j["streams"][0], j["format"]
    return {"codec": s.get("codec_name"), "width": s.get("width"), "height": s.get("height"), "avg_frame_rate": s.get("avg_frame_rate"),
            "r_frame_rate": s.get("r_frame_rate"), "pix_fmt": s.get("pix_fmt"), "stream_bit_rate": s.get("bit_rate"), "stream_duration": s.get("duration"),
            "nb_frames": s.get("nb_frames"), "format_duration": f.get("duration"), "format_bit_rate": f.get("bit_rate"), "format_name": f.get("format_name"),
            "format_size": f.get("size")}


def frame_stats(px):
    return {"frame_means": [round(float(m), 6) for m in px.reshape(8, -1).astype(np.float64).mean(1)], "array_sha256": hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest(),
            "shape": list(px.shape), "dtype": str(px.dtype)}


out = {"machine": machine, "recipe": "r2", "provenance": provenance(), "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
       "cpu": platform.processor(), "source": {"path_rel": "original_sequences/youtube/c23/videos/008.mp4", "sha256": sha(src), "bytes": os.path.getsize(src), "ffprobe": probe(src)}}

# (a) re-encode, twice (same-machine determinism check)
enc1, enc2 = work / f"n2_{machine}_a.mp4", work / f"n2_{machine}_b.mp4"
n2_reencode(src, enc1)
n2_reencode(src, enc2)
out["reencode"] = {"sha256": sha(enc1), "bytes": os.path.getsize(enc1), "ffprobe": probe(enc1), "second_encode_sha256": sha(enc2),
                   "second_encode_identical": sha(enc1) == sha(enc2)}

# (b)(c) r1 sampler on the re-encoded mp4
s = sample_video(enc1, "pyav")
px = s["pixels"]
out["sampler"] = {"frame_indices": [int(i) for i in s["frame_indices"]], "n_decoded": int(s["n_decoded"]), **frame_stats(px)}
s2 = sample_video(enc1, "pyav")
out["sampler"]["resample_identical"] = bool(np.array_equal(px, s2["pixels"]))

inputs = {"fresh_encode": px}
if master_rel:
    mp = Path(root) / master_rel
    if mp.exists():
        data = mp.read_bytes()
        mpx = decode_pixels(data, "png")
        out["stored_master"] = {"path_rel": master_rel, "file_sha256": sha(mp), "bytes": len(data), **frame_stats(mpx),
                                "equal_to_fresh_pixels": bool(np.array_equal(mpx, px)),
                                "max_abs_pixel_diff_vs_fresh": int(np.abs(mpx.astype(np.int16) - px.astype(np.int16)).max()),
                                "mean_abs_pixel_diff_vs_fresh": float(np.abs(mpx.astype(np.float64) - px.astype(np.float64)).mean())}
        inputs["stored_master"] = mpx
    else:
        out["stored_master"] = {"path_rel": master_rel, "exists": False}

# 3/4: logits per device, fp32
ckpt = Path(frozen) / "best.pt"
devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (["mps"] if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else [])
out["checkpoint_sha256"] = sha(ckpt)
out["logits"] = {}
for dev in devs:
    p = Predictor(ckpt, device=dev, recipe="r2")
    for name, arr in inputs.items():
        r = p.predict_pixels(arr)
        e = np.array(r["embedding"])
        out["logits"][f"{dev}/{name}"] = {"logit": round(r["logit"], 6), "logit_full": r["logit"], "embedding_l2": round(float(np.linalg.norm(e)), 6),
                                          "embedding_first8": [round(float(x), 6) for x in e[:8]], "p_fake": round(r["p_fake"], 6), "decision": r["decision"]}
    del p
    if dev == "cuda":
        torch.cuda.empty_cache()

# summary table
tab = {k: v["logit"] for k, v in out["logits"].items()}
vals = list(tab.values())
out["table"] = {"logits": tab, "max_minus_min": round(max(vals) - min(vals), 6)}
Path(out_json).write_text(json.dumps(out, indent=1))
print(json.dumps({"table": out["table"], "pixel_sha256": out["sampler"]["array_sha256"], "idx": out["sampler"]["frame_indices"],
                  "enc_sha": out["reencode"]["sha256"], "master_equal": out.get("stored_master", {}).get("equal_to_fresh_pixels")}, indent=1))
