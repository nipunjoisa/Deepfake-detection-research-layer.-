"""Paths and YAML configs. The data root comes from $DFD_DATA_ROOT or configs/paths.yaml (never hard-coded)."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]


def data_root() -> Path:
    root = os.environ.get("DFD_DATA_ROOT")
    if not root:
        cfg = REPO / "configs" / "paths.yaml"
        if not cfg.exists():
            raise FileNotFoundError("set DFD_DATA_ROOT or create configs/paths.yaml (see paths.example.yaml)")
        root = yaml.safe_load(cfg.read_text())["data_root"]
    return Path(str(root).strip().strip('"'))


def load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = REPO / p
    return yaml.safe_load(p.read_text())
