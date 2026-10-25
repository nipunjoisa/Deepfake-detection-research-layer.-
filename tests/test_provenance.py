"""Encoder / library provenance in every Layer 1 output."""
import json
import re
import shutil

import pytest

from dfd.utils.provenance import KEYS, check_provenance, provenance


def test_provenance_fields():
    p = provenance()
    assert tuple(p) == KEYS
    check_provenance(p)
    assert p["torch"] and p["av"] and p["open_clip"] and p["numpy"] and p["python"]
    if shutil.which("ffmpeg"):
        assert p["ffmpeg"].lower().startswith("ffmpeg version") and p["libavcodec"]
        assert p["libx264"] is None or re.match(r"core \d+( r\d+)?( [0-9a-f]{7,})?$", p["libx264"])
    with pytest.raises(ValueError):
        check_provenance({"ffmpeg": "x"})


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not on PATH")
def test_libx264_version_is_read_from_the_encoder():
    assert provenance()["libx264"].startswith("core ")


def test_schema_requires_provenance():
    from dfd.infer.schema import SCHEMA_VERSION, SchemaError, validate_document
    doc = {"schema_version": SCHEMA_VERSION, "checkpoint": "x", "checkpoint_sha256": "0" * 64, "calibrated": True, "device": "cpu", "recipe": "r2", "n_videos": 0, "n_ok": 0, "results": []}
    with pytest.raises(SchemaError):
        validate_document(doc)
    validate_document({**doc, "provenance": provenance()})
    with pytest.raises(SchemaError):
        validate_document({**doc, "provenance": {"ffmpeg": "x"}})
