# Layer 1 usage guide

Layer 1 takes a video and returns: a 512-d embedding, a fake/real decision at a stated operating point with a calibrated confidence, an unseen-content score, and the model version. Everything below was tested on the ASUS (GTX 1660 Ti, Windows, fp32) with the m25 checkpoints and the stand-in slice; the real checkpoint is plugged in later. **PRELIMINARY research artefact: not a validated product.** Reports behind it: `reports/m34-layer1-product.md`, `reports/m37-pack-and-provenance.md`.

## 1. Requirements
| Item | Requirement |
|---|---|
| Python / packages | Python >= 3.10 (tested 3.11.5); `pip install -e .` (torch, open_clip_torch 3.3.0, av >= 17, numpy, pandas, pyarrow, pillow, pyyaml, opencv-python-headless, scikit-learn) |
| ffmpeg | on `PATH`, built with **libx264** (`ffmpeg -encoders` lists `libx264`). The re-encode is part of the input recipe; the exact build is recorded in every output (see section 5) |
| Data root | `DFD_DATA_ROOT` (or `configs/paths.yaml`) is needed for the OpenAI CLIP weights cache (`<data root>/scratch/hf_cache`, 600 MB, downloaded on first use) and for `dfd.export.fit` manifests |
| Checkpoint | a `.pt` written by `dfd.train.train` (LayerNorm-only 0.5 MB, Effort 1 MB, DevFD 17.8 MB: only the trainable tensors; the frozen backbone is rebuilt from the pretrained weights) plus its sidecar `<checkpoint>.layer1.json` (about 5 MB) |
| GPU | optional. CUDA, MPS or CPU is picked automatically (`--device` overrides). Measured on the GTX 1660 Ti: **416 MiB** peak GPU memory (464 MiB reserved) for one video at a time. MPS has not been run on this machine |
| Disk | the re-encoded temporary file is a few MB and is deleted after sampling |

**Time per video** (20 FF++ / Celeb-DF clips, 640x480 and up, one video at a time, model already loaded): GTX 1660 Ti **1.8 s mean** (LayerNorm-only; 1.9 s Effort/SVD, 2.1 s DevFD), of which the CPU re-encode is about 1.4 s, decode + resize 0.2 s, model forward 0.2-0.3 s. CPU only: **6-8 s** (forward 5 s). The GPU's thermal slow mode (reports/m16) can slow a long GPU batch; these timings are short bursts from an idle GPU. Model loading adds a few seconds per run.

## 2. Commands
```
# One video
python -m dfd.infer clip.mp4 --checkpoint <ckpt.pt> --out out.json
# A folder (recursive; .mp4 .mov .avi .mkv .webm .m4v), progress log to a file
python -m dfd.infer videos/ --checkpoint <ckpt.pt> --out out.json --log progress.txt
# Options: --device auto|cuda|mps|cpu   --recipe r2 (default) | r1   --sidecar <path>   --allow-uncalibrated
```
Exit code 0 = every video produced a result; 1 = some failed (they appear in the JSON with `status: "error"`); 2 = setup error (no videos, missing sidecar, checkpoint/sidecar mismatch). Videos are processed one at a time, so a video's output does not depend on the other files in the folder. Without a sidecar the tool refuses unless `--allow-uncalibrated` (then `confidence` and `ood_score` are null).

```
# Calibration and unseen-content fit (writes <ckpt>.layer1.json next to the checkpoint)
python -m dfd.export.fit --checkpoint <ckpt.pt> --recipe r2 \
  --dataset "name=genvidbench_val,manifest=manifests/n2_lan.parquet,split=val,split_csv=splits/holdout_r2_primary.csv.gz,split_column=role,max=500" \
  --dataset "name=ffpp,manifest=manifests/n2_lan.parquet,split=val,prefix=ffpp:" [--ood-method mahalanobis|energy]
```
Each `--dataset` is a validation set (comma-separated `key=value`: `name`, `manifest`, `split` (`all` = no split filter), `prefix`, `split_csv`, `split_column`, `max`); every dataset gets **equal total weight**. It fits the temperature, the operating threshold (95% real TPR on the pooled set) and the Mahalanobis statistics (class means, shared shrunk covariance) and prints ECE and the false-positive rate on reals per dataset before and after. Fit on the data the Mac holds (several datasets, validation roles only; never on evaluation-only data such as DF26 closed-source generators).

```
# Freeze: layer1_manifest.json + MODEL_CARD.md in the repo, checkpoint + sidecar copied to <data root>/frozen/<name>/
python scripts/freeze_layer1.py freeze --checkpoint <ckpt.pt> --name <name> --eval-report reports/data/m25_eval_<run>.json
# Reproducibility check: fresh clone + fresh venv + pytest + 100-step smoke + fit + infer on 3 videos
python scripts/freeze_layer1.py repro-check [--deps reuse|install] [--skip-pytest] [--keep]
```
`--deps reuse` (default) makes the new venv see the current environment's packages (no torch download); `--deps install` runs `pip install -e .` and pulls torch. Exit 0 = every stage passed; the result is written to `reports/data/repro_check.json`.

Results pack (tables and figures from the result files already in the repo): `python scripts/make_results_pack.py` -> `reports/pack/`.

## 3. Output contract
Top level (`schema_version` `layer1.infer/2`, validated before writing by `dfd.infer.schema`):
`provenance` (section 5), `checkpoint`, `checkpoint_sha256`, `sidecar_sha256`, `calibrated`, `device`, `recipe`, `n_videos`, `n_ok`, `results`.

Per video (`status: "ok"`):
| Field | Type | Meaning |
|---|---|---|
| `video` | string | the path as given |
| `status` | `"ok"` or `"error"` | an error entry has only `video`, `status`, `error` (string) |
| `embedding` | 512 floats | mean over the 8 sampled frames of the adapted backbone's 512-d frame embedding (the vector the head reads; not L2-normalised) |
| `logit` | float | video logit: mean over the 8 frames of the head output, uncalibrated; positive = fake |
| `p_fake` | float 0-1 | `sigmoid(logit / temperature)`, calibrated probability of fake |
| `decision` | `"fake"` / `"real"` | fake iff `logit > threshold_logit` (the sidecar's operating point: 95% real TPR on the pooled validation sets); 0.0 when uncalibrated |
| `confidence` | float or null | calibrated probability of the decided class (`p_fake` if fake, else `1 - p_fake`); null when uncalibrated. At an operating point other than 0 it can be below 0.5 for a "fake" call |
| `threshold_logit`, `temperature` | float | from the sidecar |
| `ood_score` | float or null | **unseen-content score**: squared Mahalanobis distance of the embedding to the nearer class mean (shared covariance, shrinkage), fitted on the validation set; higher = further from what the model was validated on. Null when uncalibrated |
| `ood_method` | `"mahalanobis"` / `"energy"` | the sidecar's method |
| `ood_p95_val` | float or null | 95th percentile of the score on the pooled validation set (in-sample, so optimistic): a reference for "high" |
| `model_version` | string | `<git hash of the training commit, +dirty if uncommitted>/<config hash>/<recipe>` |
| `recipe` | `"r1"` / `"r2"` | input recipe used |
| `source` | object | `width, height, fps, duration_s, codec, bitrate_bps, container, file_bytes` of the ORIGINAL file: audit only, never a model input; values can be null |
| `warnings` | list of strings | fewer than 8 frames, a blank frame, recipe mismatch with the checkpoint, uncalibrated mode |
| `timing_s` | object | `reencode, sample, model, total` seconds |

Example (embedding shortened; a LayerNorm-only checkpoint, a FF++ original):
```json
{
  "video": "C:\\...\\008.mp4", "status": "ok",
  "embedding": [0.9227, 0.0747, -0.0751, "... 509 more floats"],
  "logit": -1.0039, "p_fake": 0.4085, "decision": "real", "confidence": 0.5915,
  "threshold_logit": 0.0971, "temperature": 2.7135,
  "ood_score": 462.86, "ood_method": "mahalanobis", "ood_p95_val": 330.64,
  "model_version": "b725b79/026373c1/r2", "recipe": "r2",
  "source": {"width": 640, "height": 480, "fps": 25.0, "duration_s": 25.48, "codec": "h264", "bitrate_bps": 323130.0,
             "container": "mov,mp4,m4a,3gp,3g2,mj2", "file_bytes": 1037577},
  "warnings": [], "timing_s": {"reencode": 1.171, "sample": 0.1905, "model": 0.4668, "total": 1.8921}
}
```
(This example is a harness demonstration with a sidecar fitted on 3 small single-source sets: its numbers say nothing about performance.)

## 4. Input recipe r2
`ffmpeg -an -vf "fps=24,scale='if(lt(iw,ih),256,-2)':'if(lt(iw,ih),-2,256)'" -c:v libx264 -crf 23 -preset medium -pix_fmt yuv420p -threads 2` into a temporary file, then 8 frames at `np.linspace(0, N-1, 8, dtype=int)` (PyAV), PIL bicubic stretch to 224 x 224, CLIP mean/std. This is exactly `scripts/build_n2.py`.

## 5. Provenance and cross-build reproducibility
Every inference JSON, sidecar and freeze manifest records the **ffmpeg build string, libavcodec version, libx264 core/revision, PyAV, torch, open_clip, numpy, Python and platform versions**. Different encoder builds give slightly different r2 pixels (measured against the Mac's masters: PSNR 38.1-42.1 dB), so scores shift. The earlier figure here (embedding cosine at least 0.998, logit shift at most 0.027) is superseded by `reports/m44-encoder-build-effect.md`, which compared the Mac and ASUS builds on 47 real videos: mean offset about 0.39 logit, maximum absolute difference 1.75, and 4 of 47 decisions flipped at the 1.963 threshold (the Mac build flags 0 of the 47 reals, the ASUS build 4). Acceptance rule (`dfd.infer.equiv`): a pixel master built on the same machine and build must match **bitwise**; across builds the gate is **embedding cosine >= 0.995 and |logit shift| <= 0.05** (PSNR is reported, not a gate). Pin the ffmpeg build to get bit-identical masters.

## 6. Limitations (from the model card)
* **Closed-source generators are the hardest case and may be near chance** (earlier checkpoint: Kling and Sora clips detected at 0.63 and 0.80 at the 95%-real-TPR threshold; DF26's closed-source generators are evaluation-only and not yet scored by a calibrated Layer 1 model). Expect weak performance on commercial generators.
* **Metadata shortcuts:** a classifier on file metadata alone (duration, bitrate, resolution) reaches 0.998-1.000 AUC on the GenVidBench sets even after the r2 re-encode (duration is not equalised); the model could be using duration-related cues, which has not been tested.
* **Thresholds do not transfer across datasets:** the operating point is set on the pooled validation sets named in the sidecar; false-positive rates on other sources differ a lot (see `reports/pack/fig3_calibration.png`).
* **Single face source:** any face-forgery behaviour rests on one family of face data (FF++ / DF40 origin), only if the config trained on it; no evidence for other face sources. The GenVidBench-only m25 checkpoints do not detect DF40 face-swap fakes (0 of 120).
* **Different encoder builds shift scores slightly** (section 5).
* The unseen-content score is a Mahalanobis distance fitted on a validation set that can be small relative to the 512 dimensions (shrinkage is used); its reference percentile is in-sample and optimistic.
* Single seed or few seeds, untuned learning rates, short (1,000-step) PEFT runs: PRELIMINARY.
* **No redistribution:** the checkpoint, sidecar statistics, embeddings, frames and caches derive from licensed data (GenVidBench, CoCoVideo EULA, DF40 CC BY-NC 4.0, FF++ ToS; DF26 evaluation only). They stay in the data root, never in git, and must not be uploaded or shared without checking each licence.
