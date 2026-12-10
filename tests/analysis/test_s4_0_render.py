"""AFFO-62: the pieces of the gallery renderer that need no simulator output."""
import json

from affordance_vla.analysis.s4_0_render import failure_of, markdown_table, read_rows


def test_read_rows_skips_blank_lines(tmp_path):
    (tmp_path / "episodes.jsonl").write_text(json.dumps({"index": 0}) + "\n\n" + json.dumps({"index": 1}) + "\n")
    assert [r["index"] for r in read_rows(tmp_path)] == [0, 1]


def test_failure_of_is_none_for_a_success_and_a_class_for_a_failure():
    trace = [[0, 0, 0, 0, 0.04], [8, 0, 0, 0, 0.04]]
    assert failure_of({"success": True, "task": "OpenDrawer", "trace": trace}) is None
    assert failure_of({"success": False, "task": "CoffeeSetupMug", "trace": trace}) == "open_end"
    assert failure_of({"success": False, "task": "OpenDrawer", "trace": trace}) == "stalled"


def test_markdown_table_has_a_line_per_episode():
    row = {"id": "M_seen#00", "cell": "M_seen", "what": "mug_1", "outcome": "fail", "failure": "open_end",
           "drawn": True, "why": "first 4"}
    text = markdown_table([row, {**row, "id": "M_seen#01", "drawn": False, "why": ""}])
    assert text.count("\n") == 3 and "| M_seen#00 | M_seen | mug_1 | fail | open_end | yes | first 4 |" in text
