"""CLI: python -m dfd.infer <video or folder> --checkpoint <path> --out <json> [--device auto|cuda|mps|cpu] [--recipe r2|r1]
[--sidecar <path>] [--allow-uncalibrated] [--no-embedding] [--log <file>]

Exit code 0 if every video produced a result, 1 if some failed (the JSON still lists them with status "error"), 2 on a setup error.
Nothing is uploaded; the temporary re-encoded files live in the system temp directory and are deleted after sampling."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dfd.infer.predict import Predictor
from dfd.infer.schema import validate_document
from dfd.infer.video import VideoError, list_videos


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dfd.infer", description="Layer 1: video -> embedding, decision, calibrated confidence, unseen-content score, model version")
    ap.add_argument("target", help="a video file or a folder of videos (searched recursively)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--recipe", default="r2", choices=["r1", "r2"], help="r2 = N2 re-encode + sampler (default, what the checkpoints are trained on); r1 = sampler only")
    ap.add_argument("--sidecar", default=None, help="calibration sidecar (default: <checkpoint>.layer1.json)")
    ap.add_argument("--allow-uncalibrated", action="store_true", help="run without a sidecar (confidence and ood_score are null)")
    ap.add_argument("--log", default=None, help="progress log file (default: stderr)")
    a = ap.parse_args(argv)
    logf = open(a.log, "a", encoding="utf-8") if a.log else sys.stderr

    def log(msg):
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=logf, flush=True)

    try:
        videos = list_videos(a.target)
        if not videos:
            raise VideoError(f"no videos found under {a.target}")
        pred = Predictor(a.checkpoint, a.device, a.recipe, a.sidecar, a.allow_uncalibrated)
    except (VideoError, FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    log(f"{len(videos)} video(s), device {pred.device}, recipe {a.recipe}, model {pred.model_version}, calibrated {pred.calibrated}")
    results, t0 = [], time.perf_counter()
    for i, v in enumerate(videos, 1):
        r = pred.predict_video(v)
        results.append(r)
        if r["status"] == "ok":
            log(f"{i}/{len(videos)} {v.name}: {r['decision']} p_fake {r['p_fake']:.3f} ood {r['ood_score']} ({r['timing_s']['total']:.2f}s)")
        else:
            log(f"{i}/{len(videos)} {v.name}: ERROR {r['error']}")
    doc = pred.document(results)
    validate_document(doc)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(doc))
    log(f"done: {doc['n_ok']}/{doc['n_videos']} ok in {time.perf_counter() - t0:.1f}s -> {a.out}")
    return 0 if doc["n_ok"] == doc["n_videos"] else 1


if __name__ == "__main__":
    sys.exit(main())
