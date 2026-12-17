"""AFFO-85: the integration branch's scoring code reproduces the reported S5 numbers (stored inputs, CPU)."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/affordance/s6_3_reproduce_reported.py"


def _load():
    spec = importlib.util.spec_from_file_location("s6_3_reproduce_reported", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reported_s5_numbers_are_reproduced():
    results = _load().run()
    assert len(results) == 18
    assert [r["check"] for r in results if not r["match"]] == []


def test_route_b_counts_on_the_tall_thin_cell():
    mod = _load()
    summary = mod.sc.summarize(mod.rows_from_readouts("M_tall_thin"))
    assert list(summary["counts"].values()) == [41, 17, 2]
