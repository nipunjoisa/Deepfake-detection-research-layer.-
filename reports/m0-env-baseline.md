# M0: MacBook environment baseline

Date: 2026-10-14. Machine: MacBook Pro (macOS). Read-only checks. The only things installed during the bootstrap were Homebrew (by the user) and `gh` 2.102.0 (via Homebrew, needed for the clone); nothing else was installed.

| Item | Measured |
|---|---|
| OS | macOS 26.6 (build 25G72) |
| Model | MacBook Pro, Mac17,2 |
| Chip | Apple M5, 10 cores (4 Super + 6 Efficiency) |
| RAM | 32 GB (34,359,738,368 bytes) |
| Architecture | arm64 |
| git | installed, 2.50.1 (Apple Git-155), `/usr/bin/git` (Xcode Command Line Tools) |
| curl | installed, 8.7.1, `/usr/bin/curl` |
| ffmpeg / ffprobe | NOT installed (not on PATH, not in Homebrew) |
| huggingface-cli / hf | NOT installed (no binary; `huggingface_hub` not importable in `/usr/bin/python3`) |
| Homebrew | 7.0.9 at `/opt/homebrew/bin/brew`; only formula installed is `gh`. `/opt/homebrew/bin` is NOT yet on the shell PATH (the post-install PATH lines have not been run) |
| GitHub CLI | `gh` 2.102.0, logged in as `nipunjoisa` (scopes: gist, read:org, repo) |

## Disk (home volume, `/System/Volumes/Data`, APFS container on disk3)
| Size | Used | Free |
|---|---|---|
| 994.6 GB | 42 GB | 930.6 GB |

Data root created at `/Users/nipunjoisa/dfd-data` (same volume) with `raw`, `scratch`, `cache`, `slice`, `eval_degraded`, `embeddings`, `checkpoints`, `runs`; `configs/paths.yaml` (gitignored) points at it.

## Python
- Only interpreter found: `/usr/bin/python3` = Python 3.9.6 (Xcode Command Line Tools). No `python` command.
- Not present: Homebrew Python, python.org framework builds, pyenv, conda/miniconda/miniforge/anaconda, uv.
- **Blocker:** `pyproject.toml` requires Python `>=3.10`, so the project cannot be installed with any Python currently on this Mac.

## PyTorch / MPS
PyTorch is NOT installed (`ModuleNotFoundError: torch` in `/usr/bin/python3`, the only interpreter). Whether PyTorch sees the MPS backend is therefore untested, not "False".

## Network reachability (HEAD requests to `https://<host>/`, no redirects followed)
| Host | Result |
|---|---|
| github.com | HTTP 200 (0.17 s) |
| huggingface.co | HTTP 200 (0.08 s) |
| drive.google.com | HTTP 302 (redirect, reachable) (0.41 s) |

## MISMATCH with the project rules file
- the project rules file says the MacBook "is an M5 Pro 32 GB". Measured: **Apple M5** (base chip, 10 cores: 4 Super + 6 Efficiency), not M5 Pro. RAM 32 GB matches. the project rules file already says to plan as a base M4, so planning is unaffected, but the stated chip is wrong.
- the project rules file / data_prep_spec say "900 GB disk". Measured: 994.6 GB total, 930.6 GB free. Not a planning problem (free space is above the stated figure); noted so the docs can state free space, as the ASUS report also recommended.

## Setup notes
- Git credentials for this repo use a repo-local helper (`credential.https://github.com.helper = !/opt/homebrew/bin/gh auth git-credential`) instead of `gh auth setup-git`, to avoid editing `~/.gitconfig` outside the repo.

## Could not determine
- Whether PyTorch on this Mac sees MPS: needs Python >=3.10 and a torch install, both out of scope for this task.
