"""P44 step 1: fresh r2 logits (never the stored masters) for the FF++ original c23 videos with ids 000-299 present on this machine, frozen layer1_v1 checkpoint, fp32 GPU.
python scripts/m44_logits.py --machine mac --videos <.../original_sequences/youtube/c23/videos> --checkpoint <frozen/layer1_v1/best.pt> -> reports/data/m44_logits_<machine>.json
Per video: source sha256, N2 re-encode sha256, sha256 of the 8x224x224x3 uint8 array, frame indices, logit. Same format as the ASUS file."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from dfd.data.sampler import sample_video  # noqa: E402
from dfd.export.layer1 import embed_and_logit, load_classifier  # noqa: E402
from dfd.infer.predict import pixels_to_tensor  # noqa: E402
from dfd.infer.video import n2_reencode, sha256_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--machine", required=True); ap.add_argument("--videos", required=True); ap.add_argument("--checkpoint", required=True); a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
    model, _ = load_classifier(a.checkpoint, dev)
    files = sorted(p for p in Path(a.videos).glob("*.mp4") if p.stem.isdigit() and int(p.stem) < 300)
    rows = []
    for p in files:
        try:
            with tempfile.TemporaryDirectory() as td:
                enc = Path(td) / "n2.mp4"; n2_reencode(p, enc); n2 = sha256_file(enc); s = sample_video(enc, "pyav")
            px = s["pixels"]
            lg = float(embed_and_logit(model, pixels_to_tensor(px), dev)[1][0])
            rows.append({"id": p.stem, "source_sha256": sha256_file(p), "n2_sha256": n2, "pixel_sha256": hashlib.sha256(np.ascontiguousarray(px).tobytes()).hexdigest(),
                         "frame_indices": [int(i) for i in s["frame_indices"]], "logit": lg, "status": "ok"})
        except Exception as e:  # noqa: BLE001
            rows.append({"id": p.stem, "status": f"error: {e!r}"[:200]})
    try:
        import av, open_clip  # noqa: E401
        vers = {"ffmpeg": subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.splitlines()[0], "av": av.__version__, "torch": torch.__version__, "open_clip": open_clip.__version__}
    except Exception:  # noqa: BLE001
        vers = {}
    x264 = [l for l in subprocess.run(["ffmpeg", "-hide_banner", "-version"], capture_output=True, text=True).stdout.splitlines() if "libavcodec" in l]
    vers["libavcodec"] = x264[0].split("libavcodec")[1].split("/")[0].strip() if x264 else None
    import re
    import tempfile as _tf
    with _tf.TemporaryDirectory() as td:
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.1", "-c:v", "libx264", str(Path(td) / "t.mp4")])
        mm = re.search(rb"core \d+ r\d+ [0-9a-f]+", (Path(td) / "t.mp4").read_bytes())      # x264 writes its version into the stream
    vers["libx264"] = mm.group(0).decode() if mm else None
    out = {"machine": a.machine, "device": str(dev), "recipe": "r2", "provenance": vers, "checkpoint_sha256": sha256_file(a.checkpoint), "threshold_logit": 1.9634206295013428,
           "n_listed": len(files), "videos": rows, "n_ok": sum(r["status"] == "ok" for r in rows)}
    (REPO / "reports" / "data" / f"m44_logits_{a.machine}.json").write_text(json.dumps(out, indent=1)); print(out["n_listed"], out["n_ok"], vers)


if __name__ == "__main__":
    main()
