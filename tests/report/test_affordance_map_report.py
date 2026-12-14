"""The affordance-map report (AFFO-79): banned words, quoted numbers, the two exchange files, their 30-line reader.

Reads only the tracked inputs and outputs in report/media/affordance_map_report/; no server, no GPU.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/report"))
MEDIA = ROOT / "report/media/affordance_map_report"
NOTEBOOK = ROOT / "report/2026-12-14_affordance_map_report.ipynb"

pytest.importorskip("plotly")
import amap_data as D  # noqa: E402
import amap_export as EX  # noqa: E402
import amap_numbers as N  # noqa: E402
import amap_numbers_b as NB  # noqa: E402
import amap_rim as RIM  # noqa: E402
import build_affordance_map_report as B  # noqa: E402

needs_outputs = pytest.mark.skipif(not NOTEBOOK.exists(), reason="the report has not been built")


def test_readouts_reproduce_the_registered_counts() -> None:
    tall, seen = D.load_readouts("M_tall_thin"), D.load_readouts("M_seen")
    assert D.counts(tall) == {"hit": 41, "offset": 17, "wrong": 2}
    assert D.counts(seen) == {"hit": 44, "offset": 15, "wrong": 1}
    closing, approach = D.readout_angles(tall)
    assert (round(closing, 1), round(approach, 1)) == (9.6, 10.1)


def test_quoted_numbers_match_the_stored_checks() -> None:
    v = N.numbers()
    assert (round(v["mug_landing"], 3), round(v["mug_axis"], 1)) == (0.944, 12.0)
    assert (round(v["tall_landing"], 3), round(v["tall_axis"], 1)) == (0.777, 16.5)
    assert (round(v["drawer_landing"], 3), round(v["drawer_axis"], 1)) == (0.345, 18.7)
    assert v["cf_mug"] == (104, 320) and v["cf_drawer"] == (77, 106)
    assert v["swap_mug"] == (127, 320) and v["swap_drawer"] == (96, 160)
    assert (v["image_head_hits"], v["point_head_hits"]) == (0, 5)
    assert v["b_geo_hits_file"] == v["counts"]["M_tall_thin"]["hit"]  # the scores file and the recount agree
    assert round(v["example_err_cm"], 1) == 0.9


def test_template_frame_round_trip() -> None:
    t = D.load_template()
    peak = D.template_peak(t)
    assert t.score.max() == pytest.approx(1.0) and t.points[t.score.argmax()] == pytest.approx(peak["point"])
    assert abs(float(peak["closing"] @ peak["closing"]) - 1) < 1e-5


def test_the_reader_snippet_is_short_and_reads_both_files(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    lines = [ln for ln in EX.READER.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    assert len(lines) <= 30
    for name in (EX.TEMPLATE_FILE, EX.REGISTRATION_FILE, RIM.TEMPLATE_FILE, RIM.REGISTRATION_FILE):
        shutil.copy(MEDIA / name, tmp_path / name)
    cmd = [sys.executable, "-I", "-c", EX.READER]
    run = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True)
    out = run.stdout
    assert out.count("200 template points placed") == 2 and (tmp_path / "reader_check.png").stat().st_size > 5000
    kinds = re.findall(r"^(category:\w+) 200", out, re.M)
    assert kinds == ["category:mug_handle", "category:mug_rim"]
    assert all(float(e) < 2.0 for e in re.findall(r"error ([0-9.]+) cm", out))


def test_exchange_files_hold_the_documented_fields() -> None:
    tpl = json.loads((MEDIA / EX.TEMPLATE_FILE).read_text())
    reg = json.loads((MEDIA / EX.REGISTRATION_FILE).read_text())
    n = len(tpl["score"])
    assert tpl["schema"] == "affordance_map_template/v1"
    assert all(len(tpl[k]) == n for k in ("points", "closing", "approach"))
    assert reg["schema"] == "affordance_map_registration/v1"
    assert {"origin_m", "rotation_rows", "scale"} <= set(reg["frame"])
    assert {"contact_m", "approach", "closing_axis"} <= set(reg["output"])


@needs_outputs
def test_no_banned_word_anywhere() -> None:
    raw = NOTEBOOK.read_text()
    assert not B.BANNED.search(raw), B.BANNED.search(raw)
    files = [*(MEDIA / "figs").glob("*.json"), MEDIA / "numbers.json"]
    files += [MEDIA / n for n in (EX.TEMPLATE_FILE, EX.REGISTRATION_FILE, RIM.TEMPLATE_FILE, RIM.REGISTRATION_FILE)]
    for path in files:
        assert not B.BANNED.search(path.read_text()), path.name


@needs_outputs
def test_every_figure_has_a_wide_png_and_the_notebook_ran_without_errors() -> None:
    import struct

    for png in sorted((MEDIA / "figs").glob("*.png")):
        width = struct.unpack(">I", png.read_bytes()[16:20])[0]
        assert width >= 1600, png.name
    nb = json.loads(NOTEBOOK.read_text())
    assert not [o for c in nb["cells"] for o in c.get("outputs", []) if o["output_type"] == "error"]
    shown = [c for c in nb["cells"] if c["cell_type"] == "code" and "pio.read_json" in "".join(c["source"])]
    assert len(shown) == len(B.FIGURES)


def test_source_files_stay_within_500_lines() -> None:
    for path in (ROOT / "scripts/report").glob("amap_*.py"):
        assert len(path.read_text().splitlines()) <= 500, path.name
    assert len((ROOT / "scripts/report/build_affordance_map_report.py").read_text().splitlines()) <= 500


def test_the_rim_template_is_a_ring_that_avoids_the_handle() -> None:
    tpl = json.loads((MEDIA / RIM.TEMPLATE_FILE).read_text())
    assert tpl["schema"] == "affordance_map_template/v1" and tpl["kind"] == "category:mug_rim"
    assert len(tpl["score"]) == 360 and max(tpl["score"]) == 1.0
    assert all(abs(p[2] - 1.0) < 1e-9 and abs(p[0] ** 2 + p[1] ** 2 - 1.0) < 2e-3 for p in tpl["points"])
    cos45 = 0.7071 + 1e-3  # points within 45 deg of the handle side have x above this
    near_handle = [s for p, s in zip(tpl["points"], tpl["score"]) if p[0] > cos45]
    assert near_handle and max(near_handle) == 0.0


def test_the_rim_errors_are_recomputable_from_the_files() -> None:
    reg = json.loads((MEDIA / RIM.REGISTRATION_FILE).read_text())
    e = RIM.example_rim()
    out, truth = reg["output"], reg["truth"]
    assert out["rim_height_m"] == pytest.approx(e["fit"]["height_m"])
    assert truth["rim_height_m"] == pytest.approx(e["truth"]["height_m"])
    assert 100 * (out["rim_radius_m"] - truth["rim_radius_m"]) == pytest.approx(e["radius_err_cm"])
    stats = RIM.rim_errors(D.load_readouts("M_tall_thin"))
    assert stats["with_fit"] == 59 and stats["height_cm_max_abs"] < 0.1 and stats["radius_cm_max_abs"] < 0.3


def test_the_handle_grasp_numbers_are_recounted_from_the_demonstrations() -> None:
    h = NB.H.numbers()
    assert (h["demo_grasps"], h["handle_grasps"], h["body_grasps"], h["mugs"]) == (103, 75, 28, 12)
    assert h["lower_half_count"] == 60 and round(h["t_median"], 2) == 0.39


@pytest.mark.skipif(not (RIM.RIM_SIM / "attempts.json").exists(), reason="the simulator attempts have not been pulled")
def test_the_simulator_counts_are_recounted_from_the_attempt_records() -> None:
    rows = RIM.attempts()
    ps = RIM.per_shape(rows)  # asserts success <=> reason ok on every record
    assert sum(p["attempts"] for p in ps.values()) == len(rows) == 240
    assert sum(p["success"] for p in ps.values()) == sum(1 for r in rows if r["reason"] == "ok")
    assert len({r["id"] for r in rows}) == len(rows)
    cfg = json.loads((RIM.RIM_SIM / "config.json").read_text())
    assert list(RIM.shapes()) == list(RIM.SHAPE_ORDER) and cfg  # the configuration was recorded with the run
