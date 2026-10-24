"""Unified sample manifest (docs/data_prep_spec.md section 3.1) and the GenVidBench inventory join.

Schema notes (logged in reports/m4-genvidbench-inventory.md):
- Spec fields are kept with the spec's names. Fields that cannot be filled before frames are extracted
  (duration_sec, resolution, frame_rate, codec, frame_timestamps) and `split` (GenVidBench publishes no
  per-video split in its label files) are NULLABLE here, although the spec marks them non-nullable.
- Extra nullable fields: width, height, video_bitrate_bps, container (corrections.md P-3, PROPOSED),
  archive / member_path / member_bytes (where the raw file lives), pair, real_source, prompt, semantic_label,
  in_label_file, frame_indices, pixel_path, pixel_bytes.
- closed_source (Prompt 29, DF26): True for fakes from commercial closed-source generators, whose licence forbids any
  training, calibration, threshold tuning or model selection on them.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import pyarrow as pa

RECIPE_VERSION = "r1"   # configs/extraction.yaml

SCHEMA = pa.schema([
    ("sample_id", pa.string()),
    ("source_dataset", pa.string()),
    ("domain", pa.string()),
    ("label", pa.string()),
    ("generator_or_method", pa.string()),
    ("pair_id", pa.string()),
    ("duration_sec", pa.float64()),
    ("resolution", pa.string()),
    ("frame_rate", pa.float64()),
    ("codec", pa.string()),
    ("split", pa.string()),
    ("extraction_recipe_version", pa.string()),
    ("degradation_variant", pa.string()),
    ("face_bbox", pa.string()),                 # JSON per-frame boxes or null (metadata only)
    ("frame_timestamps", pa.list_(pa.float64())),
    # extras (nullable)
    ("frame_indices", pa.list_(pa.int64())),
    ("width", pa.int64()),
    ("height", pa.int64()),
    ("video_bitrate_bps", pa.float64()),
    ("container", pa.string()),
    ("archive", pa.string()),
    ("member_path", pa.string()),
    ("member_bytes", pa.int64()),
    ("pair", pa.string()),
    ("real_source", pa.string()),
    ("prompt", pa.string()),
    ("semantic_label", pa.string()),
    ("in_label_file", pa.bool_()),
    ("pixel_path", pa.string()),
    ("pixel_bytes", pa.int64()),
    # added 2026-10-20 (Prompt 16), nullable
    ("label_source", pa.string()),        # "label_file" (GenVidBench Pair1/Pair2), "inferred_all_fake" (6.7m), "folder" (DF40 fakes)
    ("eval_only", pa.bool_()),            # 6.7m and DF40 face-sized reenactment clips
    ("framing", pa.string()),             # "full_frame" or "face_crop_native" (DF40 256x256 reenactment output)
    ("needs_real_pair", pa.bool_()),      # DF40 fakes whose real side is still pending
    ("video_id", pa.string()),
    ("n_frames_decoded", pa.int64()),
    ("nb_packets", pa.int64()),
    ("n_constant_frames", pa.int64()),
    # added 2026-10-23 (Prompt 29), nullable
    ("closed_source", pa.bool_()),        # DF26: fake made by a commercial closed-source generator (licence: evaluation only)
])
REQUIRED_NOW = ["sample_id", "source_dataset", "domain", "label", "generator_or_method",
                "extraction_recipe_version", "degradation_variant"]
REQUIRED_AFTER_EXTRACTION = REQUIRED_NOW + ["duration_sec", "resolution", "frame_rate", "codec",
                                            "frame_timestamps", "frame_indices", "width", "height"]

# GenVidBench folder -> (label, generator_or_method, pair, real_source of that pair)
GVB_FOLDERS = {
    "vript": ("real", "Vript", "Pair1", "Vript"),
    "ms": ("fake", "ModelScope", "Pair1", "Vript"),
    "pika": ("fake", "Pika", "Pair1", "Vript"),
    "t2vz": ("fake", "Text2Video-Zero", "Pair1", "Vript"),
    "vc2": ("fake", "VideoCrafter2", "Pair1", "Vript"),
    "hd_vg_130m": ("real", "HD-VG-130M", "Pair2", "HD-VG-130M"),
    "cogvideo": ("fake", "CogVideo", "Pair2", "HD-VG-130M"),
    "mora": ("fake", "Mora", "Pair2", "HD-VG-130M"),
    "musev": ("fake", "MuseV", "Pair2", "HD-VG-130M"),
    "svd": ("fake", "SVD", "Pair2", "HD-VG-130M"),
}
PAIR2_INDEX = re.compile(r"^(\d{5})___")


def parse_label_file(path: str | Path) -> dict[str, int]:
    """`<relative path> <0|1>` per line; paths may contain spaces, so split on the LAST space."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p, lab = line.rsplit(" ", 1)
        if p in out:
            raise ValueError(f"duplicate label path {p}")
        out[p] = int(lab)
    return out


def parse_classes(path: str | Path) -> dict[str, tuple[str, str]]:
    """`<index>|||<id>|||<semantic>|||<text>` -> {id: (semantic, text)}; also keyed by index."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        idx, ident, sem, text = line.split("|||", 3)
        out[ident] = (sem, text)
        out[f"#{idx}"] = (sem, text)
    return out


def pair_id_for(pair: str, member_path: str) -> str | None:
    """Pair2 clips (real HD-VG and the four fakes) share the 5-digit HD-VG index in their file names.
    Pair1 has no real/fake correspondence (reports/genvidbench-pairs.md), 6.7m has no labels: null."""
    if pair != "Pair2":
        return None
    m = PAIR2_INDEX.match(Path(member_path).name)
    return f"gvb_p2_{m.group(1)}" if m else None


def prompt_for(folder: str, member_path: str, classes: dict[str, dict]) -> tuple[str | None, str | None]:
    name = Path(member_path).stem
    if folder in ("ms", "pika", "t2vz", "vc2"):            # <gen>-<VidProM uuid>
        hit = classes["vidprom"].get(name.split("-", 1)[1])
    elif folder == "vript":                                # <YouTubeID>-Scene-NNN (Vript caption)
        hit = classes["vript"].get(name)
    elif folder in ("hd_vg_130m", "cogvideo", "mora", "musev", "svd"):
        m = PAIR2_INDEX.match(Path(member_path).name)
        hit = classes["hdvg"].get(f"#{m.group(1)}") if m else None
    else:
        hit = None
    return (hit[0], hit[1]) if hit else (None, None)


def list_archive(path: str | Path) -> list[tuple[str, int]]:
    """(member path, uncompressed bytes) for non-directory members, via lsar (works for RAR v6, 7z, zip, tar)."""
    r = subprocess.run(["lsar", "-j", str(path)], capture_output=True, text=True, check=True)
    j = json.loads(r.stdout)
    return [(e["XADFileName"], int(e.get("XADFileSize", 0))) for e in j["lsarContents"] if not e.get("XADIsDirectory")]


def inventory_rows(archive: str, members: list[tuple[str, int]], labels: dict[str, int], classes: dict[str, dict]):
    """Join archive members with the label files. Yields one dict per video member."""
    for member, size in members:
        if not member.lower().endswith(".mp4") or Path(member).name.startswith("._"):
            continue
        folder = member.split("/", 1)[0]
        if folder not in GVB_FOLDERS:
            raise ValueError(f"unknown GenVidBench folder {folder!r} in {archive}")
        label, gen, pair, real_src = GVB_FOLDERS[folder]
        key = f"{pair}/{member}"
        lab = labels.get(key)
        if lab is not None and lab != (0 if label == "real" else 1):
            raise ValueError(f"label file disagrees with folder for {key}: {lab}")
        sem, text = prompt_for(folder, member, classes)
        yield {
            "sample_id": f"gvb:{key}", "source_dataset": "GenVidBench", "domain": "full_scene",
            "label": label, "generator_or_method": gen, "pair_id": pair_id_for(pair, member),
            "extraction_recipe_version": RECIPE_VERSION, "degradation_variant": "clean",
            "archive": archive, "member_path": member, "member_bytes": size, "pair": pair,
            "real_source": real_src, "prompt": text, "semantic_label": sem, "in_label_file": lab is not None,
        }


def _clean(v):
    """pandas round-trips turn nulls into float NaN; Arrow needs None."""
    return None if isinstance(v, float) and v != v else v


def to_table(rows: list[dict]) -> pa.Table:
    cols = {f.name: [_clean(r.get(f.name)) for r in rows] for f in SCHEMA}
    return pa.Table.from_pydict(cols, schema=SCHEMA)
