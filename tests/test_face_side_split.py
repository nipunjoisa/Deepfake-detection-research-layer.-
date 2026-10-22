"""splits/face_side_by_original_id.csv: every FF++-domain fake inherits its original's official FF++ split; no original id in two roles."""
from pathlib import Path

import pandas as pd
import pytest

CSV = Path(__file__).resolve().parents[1] / "splits" / "face_side_by_original_id.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="split file not built yet")


@pytest.fixture(scope="module")
def s():
    return pd.read_csv(CSV, dtype=str)


def test_no_original_id_in_two_roles(s):
    roles = s.groupby("original_id").role.nunique()
    assert (roles == 1).all(), roles[roles > 1].index.tolist()[:10]


def test_originals_follow_official_counts(s):
    o = s[s.method == "original"]
    assert len(o) == 1000 and o.original_id.is_unique and set(o.original_id) == {f"{i:03d}" for i in range(1000)}
    assert o.role.value_counts().to_dict() == {"train": 720, "val": 140, "test": 140}


def test_fakes_inherit_their_originals_role(s):
    o = s[s.method == "original"].set_index("original_id").role
    f = s[s.method != "original"]
    assert f.original_id.isin(o.index).all()
    assert (f.role == f.original_id.map(o)).all()
    assert set(s.role) <= {"train", "val", "test"} and s.sample_id.is_unique


def test_other_named_id_never_crosses_roles(s):
    f = s[s.other_id.notna()]
    assert (f.other_id_role == f.role).all()
