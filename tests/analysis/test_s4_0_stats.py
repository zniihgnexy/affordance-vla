"""AFFO-62: paired differences, bootstrap interval and the S4-0 gate."""
from __future__ import annotations

from affordance_vla.analysis import s4_0_stats as st


def rows(label: str, results: list[int]) -> list[dict]:
    return [{"condition": label, "index": i, "success": bool(r), "task": "T"} for i, r in enumerate(results)]


def test_paired_drop_counts_discordant_pairs_and_the_sign_is_seen_minus_cell() -> None:
    r = rows("S", [1, 1, 1, 0, 1, 0]) + rows("C", [0, 0, 1, 0, 0, 1])
    out = st.paired_drop(r, "S", "C")
    assert (out["pairs"], out["seen_only"], out["cell_only"], out["both"], out["neither"]) == (6, 3, 1, 1, 1)
    assert abs(out["drop"] - 2 / 6) < 1e-9


def test_paired_drop_interval_is_reproducible_and_brackets_the_mean() -> None:
    r = rows("S", [1] * 40 + [0] * 20) + rows("C", [1] * 20 + [0] * 40)
    a, b = st.paired_drop(r, "S", "C"), st.paired_drop(r, "S", "C")
    assert a == b and a["ci95"][0] < a["drop"] < a["ci95"][1] and a["drop"] == 20 / 60


def test_only_common_indices_are_paired() -> None:
    r = rows("S", [1, 1, 1]) + [{"condition": "C", "index": 1, "success": False, "task": "T"}]
    assert st.paired_drop(r, "S", "C")["pairs"] == 1


def test_gate_needs_a_drop_of_fifteen_points_with_an_interval_above_zero() -> None:
    big = rows("D_seen", [1] * 45 + [0] * 15) + rows("D_hard", [1] * 25 + [0] * 35)  # 33 pt
    small = [r | {"condition": "D_near"} for r in rows("x", [1] * 40 + [0] * 20)]  # 8 pt
    noisy = rows("M_seen", [1, 0] * 3) + rows("M_hard", [0, 0, 0, 1, 0, 1])  # big drop, 6 pairs: CI crosses 0
    out = st.gate(big + small + noisy, {"D": ["D_seen", "D_hard", "D_near"], "M": ["M_seen", "M_hard"]})
    assert out["platforms"]["D"]["passing_cells"] == ["D_hard"] and out["platforms"]["D"]["passes"]
    assert not out["platforms"]["M"]["passes"] and not out["passes"]


def test_markdown_lists_every_cell() -> None:
    r = rows("A_seen", [1, 0]) + rows("A_c", [0, 0])
    text = st.markdown(st.gate(r, {"A": ["A_seen", "A_c"]}))
    assert "A_seen" in text and "A_c" in text and "pt" in text
