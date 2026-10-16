# Deepfake Detection V2 - Layer 1

Private repo for coordinated work between a MacBook (macOS) and an ASUS laptop (Windows).

CLIP ViT-B/16 with PEFT for cross-generator deepfake detection. Project rules and locked decisions are in [CLAUDE.md](CLAUDE.md).

## Layout
- `docs/` generated markdown mirror of the Word originals, for Claude Code. Never hand-edit.
- `documents/` Word originals (Layer 1, Layer 2, research addendum).
- `research/` paper analyses (`paper_analysis/`) and source PDFs (`papers/`).
- `presentation/` scroll presentation; run `start-presentation.bat` or `python presentation/serve.py`.
- `configs/`, `src/dfd/`, `scripts/`, `splits/`, `tests/`, `reports/`, `results/` the codebase.

## Setup (each machine)
1. `git clone` and create a venv.
2. ASUS: `pip install -e .[cuda]`; Mac: `pip install -e .[mps]`. (Extras are empty until dependencies are pinned.)
   `open_clip_torch` is pinned to 3.3.0 so both machines load identical CLIP ViT-B/16 code and weights; `torch` stays unpinned because each machine needs its own build (ASUS 2.6.0+cu124, Mac 2.14.1 with MPS).
3. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set `data_root`.

### ASUS (Windows, CUDA) environment
The ASUS venv lives under the data root, outside the repo and never committed: `C:\dfd-data\venvs\dfd` (Python 3.11.5, from Anaconda). Versions are recorded in [reports/a1-env-gpu.md](reports/a1-env-gpu.md).
```
python -m venv C:\dfd-data\venvs\dfd
C:\dfd-data\venvs\dfd\Scripts\python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
C:\dfd-data\venvs\dfd\Scripts\python -m pip install open_clip_torch "opencv-python-headless==4.11.0.86" pandas pyarrow pytest
C:\dfd-data\venvs\dfd\Scripts\python -m pip install -e . --no-deps
C:\dfd-data\venvs\dfd\Scripts\python -m pytest tests
```
The driver (555.97) supports CUDA 12.5, so the cu124 wheel is used. On this GPU (GTX 1660 Ti, no tensor cores) fp16 autocast is slower than fp32; see the report before choosing a precision.
Throughput scripts: `python scripts/bench_asus.py cache|gpu|cpu` (outputs go to `<data_root>/scratch/bench/`, not to git).