from affordance_vla.analysis.s4_0_kitchen_match import markdown, matched_indices, matched_summary


def _row(cond, i, ok, layout=1, style=1):
    return {"condition": cond, "index": i, "success": ok, "layout_id": layout, "style_id": style}


def test_matched_indices_requires_same_layout_and_style():
    rows = [_row("A_seen", 0, True), _row("A_x", 0, False),
            _row("A_seen", 1, True), _row("A_x", 1, False, layout=2),
            _row("A_seen", 2, True), _row("A_x", 2, False, style=3)]
    assert matched_indices(rows, "A_seen", "A_x") == {0}


def test_matched_summary_restricts_both_cells_to_matched_indices():
    rows = []
    for i in range(10):
        rows.append(_row("A_seen", i, True))
        rows.append(_row("A_x", i, i >= 5, layout=2 if i == 9 else 1))
    out = matched_summary(rows, {"A": ["A_seen", "A_x"]})["A_x"]
    assert (out["matched"], out["of"]) == (9, 10)
    assert out["seen"]["n"] == out["cell"]["n"] == 9
    assert out["cell"]["wins"] == 4
    assert "A_x" in markdown({"A_x": out})
