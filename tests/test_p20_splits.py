"""splits/p20: hold-out videos never in train or val; no split group crosses train / val / test_seen; hold-out definitions."""
from pathlib import Path

import pandas as pd
import pytest

DIR = Path(__file__).resolve().parents[1] / "splits" / "p20"
NAMES = ["holdout_pika", "holdout_svd", "holdout_pair1", "holdout_pair2"]
pytestmark = pytest.mark.skipif(not (DIR / "holdout_pika.csv.gz").exists(), reason="p20 split files not built")


@pytest.fixture(scope="module", params=NAMES)
def f(request):
    return request.param, pd.read_csv(DIR / f"{request.param}.csv.gz")


def test_no_holdout_video_in_train_or_val(f):
    name, d = f
    assert not (d.in_test_holdout & d.role.isin(["train", "val"])).any()
    held = {"holdout_pika": ("generator_or_method", "Pika"), "holdout_svd": ("generator_or_method", "SVD"),
            "holdout_pair1": ("pair", "Pair1"), "holdout_pair2": ("pair", "Pair2")}[name]
    assert not d[(d[held[0]] == held[1]) & d.role.isin(["train", "val", "excluded_blank"])].shape[0]


def test_no_group_crosses_roles(f):
    _, d = f
    used = d[d.role.isin(["train", "val", "test_seen"])]
    assert (used.groupby("group_id").role.nunique() == 1).all()


def test_holdout_contents(f):
    name, d = f
    ho = d[d.in_test_holdout]
    if name == "holdout_pika":
        assert set(ho[ho.label == "fake"].generator_or_method) == {"Pika"} and len(ho[ho.label == "fake"]) == 13484
        assert set(ho[ho.label == "real"].generator_or_method) == {"Vript"} and (ho[ho.label == "real"].split_iid == "test").all()
    if name == "holdout_svd":
        assert set(ho[ho.label == "fake"].generator_or_method) == {"SVD"} and len(ho[ho.label == "fake"]) == 13369
        assert set(ho[ho.label == "real"].generator_or_method) == {"HD-VG-130M"}
    if name.startswith("holdout_pair"):
        held = "Pair1" if name.endswith("1") else "Pair2"
        assert (ho.pair == held).all() and (ho.split_iid == "test").all()
        assert set(d[d.role == "train"].pair) == {"Pair2" if held == "Pair1" else "Pair1"}
    assert ho.holdout_clean.sum() <= len(ho) and (d.loc[d.holdout_clean, "in_test_holdout"]).all()
