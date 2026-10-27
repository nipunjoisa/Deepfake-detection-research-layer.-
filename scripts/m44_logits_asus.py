"""m44: fresh r2 pipeline on every FF++ original (c23) video with id 000-299. Usage: python m44_logits.py <machine> <repo> <videos_dir> <frozen_dir> <work_dir> <out_json>"""
import hashlib, json, re, sys, time
from pathlib import Path

machine, repo, vdir, frozen, work, out_json = sys.argv[1:7]
sys.path.insert(0, str(Path(repo) / "src"))
import numpy as np
from dfd.data.sampler import sample_video
from dfd.infer.video import n2_reencode
from dfd.infer.predict import Predictor
from dfd.utils.provenance import provenance

work = Path(work); work.mkdir(parents=True, exist_ok=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


vids = sorted(p for p in Path(vdir).glob("*.mp4") if re.fullmatch(r"\d{3}", p.stem) and int(p.stem) <= 299)
dev = "mps" if False else None
import torch
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
pred = Predictor(Path(frozen) / "best.pt", device=dev, recipe="r2")
doc = {"machine": machine, "device": dev, "recipe": "r2", "provenance": provenance(), "torch_cuda": torch.version.cuda,
       "checkpoint_sha256": pred.checkpoint_sha256, "threshold_logit": pred.threshold, "n_listed": len(vids), "videos": []}
t0 = time.time()
for i, v in enumerate(vids):
    rec = {"id": v.stem, "source_sha256": sha(v)}
    enc = work / f"{machine}_{v.stem}.mp4"
    try:
        n2_reencode(v, enc)
        rec["n2_sha256"] = sha(enc)
        s = sample_video(enc, "pyav")
        px = s["pixels"]
        rec["pixel_sha256"] = hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest()
        rec["frame_indices"] = [int(x) for x in s["frame_indices"]]
        rec["logit"] = pred.predict_pixels(px)["logit"]
        rec["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        rec["status"] = "error"; rec["error"] = repr(e)[:300]
    finally:
        enc.unlink(missing_ok=True)
    doc["videos"].append(rec)
    print(f"[{time.time()-t0:6.0f}s] {i+1}/{len(vids)} {v.stem} {rec['status']} {rec.get('logit')}", flush=True)
doc["n_ok"] = sum(r["status"] == "ok" for r in doc["videos"])
Path(out_json).write_text(json.dumps(doc, indent=1))
print("done", doc["n_ok"], "/", len(vids))
