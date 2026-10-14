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
3. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and set `data_root`.