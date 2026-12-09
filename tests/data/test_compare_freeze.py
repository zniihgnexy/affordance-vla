import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "compare_freeze", Path(__file__).resolve().parents[2] / "scripts/local/compare_freeze.py"
)
compare_freeze = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_freeze)


def test_read_freeze_normalises_names_and_skips_editable_and_url_lines(tmp_path):
    path = tmp_path / "f.txt"
    path.write_text("PyYAML==6.0\nmsgpack_numpy==0.4.8\n-e /x/robocasa\npackaging @ file:///x\n")
    assert compare_freeze.read_freeze(str(path)) == {"pyyaml": "6.0", "msgpack-numpy": "0.4.8"}


def test_compare_lists_same_different_and_one_sided_packages():
    result = compare_freeze.compare({"a": "1", "b": "2", "c": "3"}, {"a": "1", "b": "9", "d": "4"})
    assert result == {"same": ["a"], "different": [("b", "2", "9")], "server_only": ["c"], "mac_only": ["d"]}
