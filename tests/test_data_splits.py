import shutil

import pytest

from shelfcheck.config import resolve
from shelfcheck.data.common import normalize_sku_id, read_list
from shelfcheck.data.splits import SPLIT_FILES, make_splits, verify_splits
from shelfcheck.planogram import Planogram, from_tonioni_dict
from shelfcheck.synth import tonioni_planogram


def test_sku_id_normalisation():
    assert normalize_sku_id("Training/Food/Cereal/a1.JPG") == "Food/Cereal/a1"
    assert normalize_sku_id("./Food\\Cereal\\a1.png") == "Food/Cereal/a1"


def test_splits_frozen_disjoint_and_verified(frozen):
    d = resolve(frozen, "splits_dir")
    assert verify_splits(frozen)
    val, test = set(read_list(d / "gp180_val.txt")), set(read_list(d / "gp180_test.txt"))
    assert val and test and not (val & test)
    known, unknown = set(read_list(d / "gallery_known.txt")), set(read_list(d / "gallery_unknown.txt"))
    assert known and unknown and not (known & unknown)
    assert abs(len(unknown) / (len(known) + len(unknown)) - float(frozen.splits.openset_unknown_fraction)) < 0.05
    assert not (set(read_list(d / "sku110k_train.txt")) & set(read_list(d / "sku110k_test.txt")))


def test_splits_reproducible_from_seed(frozen, tmp_path):
    again = make_splits(frozen, tmp_path / "again")
    for name in SPLIT_FILES:
        assert read_list(tmp_path / "again" / name) == read_list(resolve(frozen, "splits_dir") / name)
    assert again["seed"] == frozen.seed


def test_tampering_with_a_split_is_detected(frozen, tmp_path):
    d = tmp_path / "copy"
    shutil.copytree(resolve(frozen, "splits_dir"), d)
    assert verify_splits(splits_dir=d)
    with open(d / "gp180_test.txt", "a") as f:
        f.write("sneaky_extra_image\n")
    with pytest.raises(RuntimeError):
        verify_splits(splits_dir=d)


def test_tonioni_adapter_rows_order_and_roundtrip():
    rows = [["a/x", "a/y", "a/x"], ["b/z", "b/z"], ["c/q"]]
    sizes = {s: (1.0, 2.0) for r in rows for s in r}
    plan = from_tonioni_dict(tonioni_planogram(rows, sizes))
    assert [[s.sku for s in r] for r in plan.rows] == rows              # top row first, left to right
    assert [s.uid for _, _, s in plan.flat()] == list(range(6))
    again = Planogram.from_dict(plan.to_dict())
    assert [[s.sku for s in r] for r in again.rows] == rows
    assert Planogram.from_text(plan.to_text()).rows[0][1].sku == "a/y"
    assert [s.sku for s in Planogram.from_text("a b c").rows[0]] == ["a", "b", "c"]
