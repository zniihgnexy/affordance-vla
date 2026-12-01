"""compare.py (AFFO-33): the tool that says whether two environments computed the same thing."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "env_check"))
import capture  # noqa: E402
import compare  # noqa: E402


def test_identical_arrays_are_reported_identical():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert compare.compare_arrays(a, a.copy())["identical"]


def test_a_changed_element_gives_the_largest_difference_and_the_count():
    a = np.zeros(4)
    b = np.array([0.0, 0.5, 0.0, -2.0])
    result = compare.compare_arrays(a, b)
    assert not result["identical"]
    assert (result["max_abs_diff"], result["n_different"]) == (2.0, 2)


def test_different_shapes_are_different_without_raising():
    assert not compare.compare_arrays(np.zeros(3), np.zeros(4))["identical"]


def test_nan_at_the_same_place_is_identical():
    a = np.array([1.0, np.nan])
    assert compare.compare_arrays(a, a.copy())["identical"]


def test_compare_dirs_walks_npz_files_and_reports_a_missing_file(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    np.savez(old / "a.npz", x=np.ones(3), y=np.zeros(2))
    np.savez(new / "a.npz", x=np.ones(3), y=np.array([0.0, 1.0]))
    (old / "only_old.txt").write_text("x")
    report = compare.compare_dirs(old, new)
    assert report["a.npz"]["x"]["identical"] and not report["a.npz"]["y"]["identical"]
    assert report["only_old.txt"] == {"identical": False, "note": "missing in new"}


def test_json_files_can_be_compared_without_timings(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir(), new.mkdir()
    (old / "e.json").write_text(json.dumps({"events": [1, 2], "seconds": 1.5, "nested": [{"seconds": 3}]}))
    (new / "e.json").write_text(json.dumps({"events": [1, 2], "seconds": 9.0, "nested": [{"seconds": 4}]}))
    assert not compare.compare_dirs(old, new)["e.json"]["identical"]
    assert compare.compare_dirs(old, new, {"seconds"})["e.json"]["identical"]


def test_batches_are_flattened_to_named_arrays():
    batch = [{"image": [np.zeros((2, 2))], "lang": "open the drawer", "action": np.ones(3)}]
    flat: dict = {}
    capture._flatten(batch, "batch0", flat)
    assert sorted(flat) == ["batch0[0].action", "batch0[0].image[0]", "batch0[0].lang"]
