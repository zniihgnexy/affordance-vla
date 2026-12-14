"""AFFO-85 (S6-3): re-derive reported S5 numbers with the integration branch's code, from files that are in git (CPU, no server).

Every check feeds stored inputs through the merged scoring code (`affordance_vla.affordance.s5_score`) and compares with the number
the record reported. Three sources, all under `report/media/` (they came from the server in AFFO-71 / AFFO-72 / AFFO-79):

  1. `affordance_map_report/inputs/readouts_b_geo.json`: the route-B read-out of every benchmark frame of `M_tall_thin` and `M_seen`
     and its truth point / closing line / approach direction. Rebuilt into prediction and truth records, scored with
     `s5_score.score_frame` / `summarize`; compared with the summary the S5-2 scoring run wrote (41 / 17 / 2 on `M_tall_thin`).
  2. `affordance_map_report/inputs/numbers_sources.json` `scores_s5_2`: the per-frame rows of S5-2's scoring run. `s5_score.paired`
     (the fixed-seed bootstrap) on them is compared with the stored paired difference B-geo minus S3-2 head (+68.3 points).
  3. `s5_3_point_head/scores.json`: the same for S5-3's four methods against the S3-2 head.

Not reproducible here: anything that needs the NAS (benchmark frames, closed-loop `episodes.jsonl`, S4-1 labels and models).

  python scripts/affordance/s6_3_reproduce_reported.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from affordance_vla.affordance import s5_score as sc  # noqa: E402

MEDIA = REPO / "report/media"
READOUTS = MEDIA / "affordance_map_report/inputs/readouts_b_geo.json"
S5_2_SCORES = MEDIA / "affordance_map_report/inputs/numbers_sources.json"
S5_3_SCORES = MEDIA / "s5_3_point_head/scores.json"
CELLS = ("M_tall_thin", "M_seen")
TOL = 1e-6  # float round-trips through JSON; the counts must match exactly


def _record(point, approach, closing) -> dict:
    """A one-grasp interaction record, the fields `s5_score` reads."""
    grasp = {
        "id": "g0",
        "kind": "check",
        "point": point,
        "approach": approach,
        "closing": closing,
        "width": 0.0,
        "hold_width": 0.0,
    }
    return {
        "part": {"id": "p", "role": "object:mug", "parent_frame": "base", "source": "estimate"},
        "grasps": [grasp],
        "selected": "g0",
        "version": 1,
        "schema": "interaction_record/v1",
    }


def rows_from_readouts(cell: str) -> list[dict]:
    """Rebuild prediction and truth for each frame of `cell` from the stored read-outs and score them."""
    out = []
    for r in sorted((x for x in json.loads(READOUTS.read_text()) if x["cell"] == cell), key=lambda x: x["index"]):
        pred = {"record": None, "status": r["status"]}
        if r["point"] is not None:
            pred["record"] = _record(r["point"], r["approach"], r["closing"])
        truth = {"truth_record": _record(r["truth"], r["truth_approach"], r["truth_closing"])}
        out.append({"name": f"{cell}_{r['index']:03d}", **sc.score_frame(pred, truth)})
    return out


def _close(a, b) -> bool:
    return a == b if a is None or b is None else abs(a - b) <= TOL


def _compare(name: str, reported, recomputed, results: list[dict]) -> None:
    results.append({"check": name, "reported": reported, "recomputed": recomputed, "match": reported == recomputed})


def _flat_paired(p: dict | None) -> dict:
    return {k: [v["diff"], v["lo"], v["hi"]] for k, v in (p or {}).items() if v}


def check_summaries(results: list[dict]) -> None:
    """Source 1: counts and medians of B-geo from the read-outs vs the S5-2 scoring run's summary."""
    stored = json.loads(S5_2_SCORES.read_text())["scores_s5_2"]["cells"]
    for cell in CELLS:
        mine = sc.summarize(rows_from_readouts(cell))
        theirs = stored[cell]["summary"]["b_geo"]
        _compare(
            f"B-geo {cell}: hit / offset / wrong",
            list(theirs["counts"].values()),
            list(mine["counts"].values()),
            results,
        )
        _compare(f"B-geo {cell}: frames without a record", theirs["n_no_record"], mine["n_no_record"], results)
        for key in ("error_cm_median", "closing_deg_median", "approach_deg_median"):
            results.append(
                {
                    "check": f"B-geo {cell}: {key}",
                    "reported": theirs[key],
                    "recomputed": mine[key],
                    "match": _close(mine[key], theirs[key]),
                }
            )


def check_paired(results: list[dict]) -> None:
    """Sources 2 and 3: `s5_score.paired` on the stored per-frame rows vs the paired differences the scoring runs wrote."""
    s52 = json.loads(S5_2_SCORES.read_text())["scores_s5_2"]["cells"]
    for cell in CELLS:
        rows = s52[cell]["rows"]
        mine = sc.paired(rows["b_geo"], rows["s32"])
        _compare(
            f"S5-2 {cell}: B-geo minus S3-2 head, hit rate [diff, lo, hi]",
            _flat_paired(s52[cell]["paired"]["b_geo"])["hit"],
            _flat_paired(mine)["hit"],
            results,
        )
    s53 = json.loads(S5_3_SCORES.read_text())["cells"]["M_tall_thin"]
    for method in ("pointmap_main", "pointmap_no_vlm", "pointmap_frames_654"):
        mine = sc.paired(s53["rows"][method], s53["rows"]["s32"])
        _compare(
            f"S5-3 M_tall_thin: {method} minus S3-2 head, hit rate [diff, lo, hi]",
            _flat_paired(s53["paired"][method])["hit"],
            _flat_paired(mine)["hit"],
            results,
        )
        counts = sc.summarize(s53["rows"][method])["counts"]
        _compare(
            f"S5-3 M_tall_thin: {method} hit / offset / wrong",
            list(s53["summary"][method]["counts"].values()),
            list(counts.values()),
            results,
        )


def run() -> list[dict]:
    results: list[dict] = []
    check_summaries(results)
    check_paired(results)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="write the table here")
    args = ap.parse_args()
    results = run()
    for r in results:
        print(f"{'OK  ' if r['match'] else 'DIFF'} {r['check']}: reported {r['reported']} recomputed {r['recomputed']}")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    bad = [r for r in results if not r["match"]]
    print(f"{len(results) - len(bad)} / {len(results)} match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
