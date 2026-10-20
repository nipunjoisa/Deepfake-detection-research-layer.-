"""splits/genvidbench_r1_split_iid.csv.gz: no group crosses splits; 6.7m is eval_only; proportions about 80/10/10."""
from pathlib import Path

import pandas as pd
import pytest

CSV = Path(__file__).resolve().parents[1] / "splits" / "genvidbench_r1_split_iid.csv.gz"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="split file not built yet")


@pytest.fixture(scope="module")
def s():
    return pd.read_csv(CSV)


def test_no_group_crosses_splits(s):
    assert (s.groupby("group_id").split_iid.nunique() == 1).all()


def test_pair2_pairs_together(s):
    p2 = s[s.pair == "Pair2"]
    assert p2.group_id.str.startswith("gvb_p2_").all()
    assert (p2.groupby("group_id").split_iid.nunique() == 1).all()


def test_pair1_prompts_together(s):
    f = s[(s.pair == "Pair1") & (s.label == "fake")]
    assert (f.groupby("group_id").split_iid.nunique() == 1).all()
    assert f.groupby("group_id").generator_or_method.nunique().max() <= 4


def test_eval_only_and_proportions(s):
    assert (s.loc[s.pair == "6.7m", "split_iid"] == "eval_only").all()
    lab = s[s.pair != "6.7m"]
    assert set(lab.split_iid) == {"train", "val", "test"}
    frac = lab.split_iid.value_counts(normalize=True)
    assert abs(frac["train"] - 0.8) < 0.01 and abs(frac["val"] - 0.1) < 0.01 and abs(frac["test"] - 0.1) < 0.01
    assert s.sample_id.is_unique
