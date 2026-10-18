"""GenVidBench label parsing, inventory join and the pair_id rule (no archives needed)."""
import pytest

from dfd.data.manifest import SCHEMA, inventory_rows, pair_id_for, parse_classes, parse_label_file, to_table


@pytest.fixture
def meta(tmp_path):
    (tmp_path / "labels.txt").write_text(
        "Pair1/ms/ms-9a1f0e5f-cb5a-5dfa-8831-9424f8632405.mp4 1\n"
        "Pair1/vript/--2IG_rxfUM-Scene-002.mp4 0\n"
        "Pair2/cogvideo/00001___a truck driving down a dirt road.mp4 1\n"
        "Pair2/hd_vg_130m/00001___2GZhVFuzmbw.6_0.mp4 0\n", encoding="utf-8")
    (tmp_path / "vidprom.txt").write_text("00001|||9a1f0e5f-cb5a-5dfa-8831-9424f8632405|||0_1_0|||speak my point|||of view\n")
    (tmp_path / "vript.txt").write_text("00001|||--2IG_rxfUM-Scene-002|||6_1_1|||The scene opens\n")
    (tmp_path / "hdvg.txt").write_text("00001|||2GZhVFuzmbw|||7_1_4|||a truck driving down a dirt road\n")
    classes = {k: parse_classes(tmp_path / f"{k}.txt") for k in ("vidprom", "vript", "hdvg")}
    return parse_label_file(tmp_path / "labels.txt"), classes


def test_label_paths_with_spaces(meta):
    labels, _ = meta
    assert labels["Pair2/cogvideo/00001___a truck driving down a dirt road.mp4"] == 1
    assert len(labels) == 4


def test_duplicate_label_rejected(tmp_path):
    (tmp_path / "l.txt").write_text("Pair1/ms/a.mp4 1\nPair1/ms/a.mp4 1\n")
    with pytest.raises(ValueError):
        parse_label_file(tmp_path / "l.txt")


def test_pair_id_rule():
    assert pair_id_for("Pair2", "cogvideo/00001___a truck driving down a dirt road.mp4") == "gvb_p2_00001"
    assert pair_id_for("Pair2", "hd_vg_130m/00001___2GZhVFuzmbw.6_0.mp4") == "gvb_p2_00001"   # real and fake share it
    assert pair_id_for("Pair1", "ms/ms-9a1f0e5f-cb5a-5dfa-8831-9424f8632405.mp4") is None    # Pair1: no pairing
    assert pair_id_for("Pair1", "vript/--2IG_rxfUM-Scene-002.mp4") is None
    assert pair_id_for("6.7m", "sora/00001___x.mp4") is None
    assert pair_id_for("Pair2", "musev/no_index.mp4") is None


def test_join(meta):
    labels, classes = meta
    members = [("ms/ms-9a1f0e5f-cb5a-5dfa-8831-9424f8632405.mp4", 10), ("vript/--2IG_rxfUM-Scene-002.mp4", 20),
               ("cogvideo/00001___a truck driving down a dirt road.mp4", 30), ("hd_vg_130m/00001___2GZhVFuzmbw.6_0.mp4", 40),
               ("ms/ms-unlabelled.mp4", 50), ("ms/._ms-junk.mp4", 1), ("ms/readme.txt", 2)]
    rows = {r["member_path"]: r for r in inventory_rows("x", members, labels, classes)}
    assert len(rows) == 5                                         # AppleDouble and non-mp4 skipped
    ms = rows["ms/ms-9a1f0e5f-cb5a-5dfa-8831-9424f8632405.mp4"]
    assert (ms["label"], ms["generator_or_method"], ms["pair"], ms["real_source"], ms["pair_id"]) == ("fake", "ModelScope", "Pair1", "Vript", None)
    assert ms["prompt"] == "speak my point|||of view" and ms["semantic_label"] == "0_1_0" and ms["in_label_file"]
    assert rows["vript/--2IG_rxfUM-Scene-002.mp4"]["label"] == "real"
    assert rows["vript/--2IG_rxfUM-Scene-002.mp4"]["prompt"] == "The scene opens"
    cog, real = rows["cogvideo/00001___a truck driving down a dirt road.mp4"], rows["hd_vg_130m/00001___2GZhVFuzmbw.6_0.mp4"]
    assert cog["pair_id"] == real["pair_id"] == "gvb_p2_00001" and cog["prompt"] == real["prompt"]
    assert real["label"] == "real" and real["generator_or_method"] == "HD-VG-130M"
    assert rows["ms/ms-unlabelled.mp4"]["in_label_file"] is False
    t = to_table(list(rows.values()))
    assert t.schema == SCHEMA and t.num_rows == 5


def test_label_folder_conflict_raises(meta):
    labels, classes = meta
    labels = dict(labels); labels["Pair1/vript/--2IG_rxfUM-Scene-002.mp4"] = 1
    with pytest.raises(ValueError):
        list(inventory_rows("x", [("vript/--2IG_rxfUM-Scene-002.mp4", 1)], labels, classes))
