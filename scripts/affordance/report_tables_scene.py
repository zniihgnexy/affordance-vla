"""v3 report tables (markdown) from roundtrip/summary.csv and the frames' targets.json files.

1. round trip of the contact point / closing line, demo vs template targets, per frame group and variant, with and
   without the contact-depth layer (`_cd`);
2. per frame: targets, candidates, recall, precision, was the named target found / ranked first;
3. how far the true contact lies behind the visible surface (`contact_depth_gap_m`), and how many views see it;
4. by part kind / object category (single-view and two-view, with the layer).

python scripts/affordance/report_tables_scene.py --run $W/runs/affordance_module/s1_1_labels_v3
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

PAIRS = (("pixel", "pixel_cd"), ("pixel_1view", "pixel_1view_cd"), ("pixel_3d", "pixel_3d_cd"))
LATE = ("patch16", "patch16_cd", "patch16_offset", "patch16_offset_cd", "patch16_offset_3d", "patch16_offset_3d_cd")


def num(x, nd=2):
    return "" if x in ("", None) else f"{float(x):.{nd}f}"


def pct(x):
    return "" if x in ("", None) else f"{100 * float(x):.0f}%"


def pick(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out[0] if out else {}


def table(header: list[str], lines: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(map(str, ln)) + " |" for ln in lines])


def roundtrip_table(rows, frame: str, source: str, variants) -> str:
    lines = []
    for v in variants:
        r = pick(rows, variant=v, frame=frame, source=source, subset="on1", group_type="all")
        r2 = pick(rows, variant=v, frame=frame, source=source, subset="on2", group_type="all")
        lines.append(
            [
                v,
                r.get("n", ""),
                num(r.get("contact cm med")),
                num(r.get("contact cm p90")),
                pct(r.get("hit@1cm")),
                pct(r.get("hit@3cm")),
                num(r.get("closing deg med"), 1),
                num(r.get("approach deg med"), 1),
                r2.get("n", ""),
                num(r2.get("contact cm med")),
            ]
        )
    head = ["variant", "targets (on1)", "contact cm med", "p90", "<=1 cm", "<=3 cm", "closing deg", "approach deg"]
    return table(head + ["targets (on2)", "contact cm (on2)"], lines)


def frame_table(rows, variant: str) -> str:
    lines = []
    for frame in sorted({r["frame"] for r in rows}):
        r = pick(rows, variant=variant, frame=frame, source="frames")
        lines.append(
            [
                frame,
                r.get("n", ""),
                num(r.get("n_targets mean"), 1),
                num(r.get("n_candidates mean"), 1),
                pct(r.get("recall mean")),
                pct(r.get("recall_findable mean")),
                pct(r.get("precision mean")),
                pct(r.get("named_found mean")),
                pct(r.get("named_top mean")),
                pct(r.get("chance_top mean")),
            ]
        )
    head = ["frame", "frames", "targets/frame", "candidates/frame", "recall", "recall (findable)", "precision"]
    return table(head + ["named found", "named ranked 1st", "chance"], lines)


def gap_stats(run: Path) -> tuple[str, str]:
    """contact_depth_gap_m of every target (best view), and the visible fraction of the demonstrated contact."""
    gaps: dict = {}
    vis: dict = {}
    for f in sorted((run / "samples").glob("*/*/targets.json")):
        d = json.loads(f.read_text())
        frame = f.parent.name
        for t in d["targets"]:
            seen = [g for g in t["contact_depth_gap_m"] if g is not None]
            cls = "object" if t["kind"].startswith("object:") else "part"
            gap = min(seen, key=abs) if seen else np.nan
            gaps.setdefault((frame, t["source"], "all"), []).append(gap)
            gaps.setdefault((frame, t["source"], cls), []).append(gap)
            if t["source"] == "demo":
                vis.setdefault(frame, []).append(sum(t["contact_visible"]))
    lines = []
    for (frame, source, cls), g in sorted(gaps.items()):
        a = np.array(g, float)
        ok = a[np.isfinite(a)]
        has = len(ok) > 0
        q = np.percentile(np.abs(ok), [50, 90]) * 100 if has else [np.nan, np.nan]
        signed = np.median(ok) * 100 if has else np.nan
        near = np.mean(np.abs(ok) <= 0.02) if has else np.nan
        lines.append(
            [
                frame,
                f"{source} ({cls})",
                len(a),
                pct(len(ok) / max(len(a), 1)),
                num(signed),
                num(q[0]),
                num(q[1]),
                pct(near),
            ]
        )
    gap_head = ["frame", "source", "targets", "contact in a view", "gap cm (signed med)"]
    gap_head += ["|gap| med", "|gap| p90", "|gap| <= 2 cm"]
    vis_lines = []
    for frame, v in sorted(vis.items()):
        v = np.array(v)
        vis_lines.append([frame, len(v), pct((v >= 1).mean()), pct((v == 2).mean())])
    vis_head = ["frame", "demonstrated targets", "contact visible in >= 1 view", "in both views"]
    return table(gap_head, lines), table(vis_head, vis_lines)


GAP_ORDER = ("<=1cm", "<=3cm", "<=10cm", ">10cm", "no view")


def gap_error_table(run: Path, frame: str = "far", variants=("pixel_1view", "pixel_1view_cd")) -> str:
    """Single-view contact error by how far the true contact lies behind the visible surface (`gap_bin`):
    median error and the share of targets decoded within 3 cm (a target that is not decoded counts as a miss)."""
    rows = [
        r
        for r in csv.DictReader(open(run / "roundtrip" / "target_rows.csv"))
        if r["frame"] == frame and r["variant"] in variants and int(r["views_on_target"]) >= 1
    ]
    lines = []
    for gap in GAP_ORDER:
        line = [gap]
        for v in variants:
            sel = [r for r in rows if r["variant"] == v and r["gap_bin"] == gap]
            err = np.array([float(r["top_contact_m"]) if r["top_contact_m"] else np.nan for r in sel]) * 100
            ok = np.isfinite(err)
            has = ok.any()
            line += [len(sel), pct(ok.mean() if len(sel) else np.nan), num(np.median(err[ok]) if has else np.nan)]
            line += [pct(np.mean(err[ok] <= 3) if has else np.nan)]
        lines.append(line)
    cols = ("n", "decoded", "cm med (decoded)", "<=3 cm (of decoded)")
    head = ["true contact behind the visible surface by"] + [f"{v} {c}" for v in variants for c in cols]
    return table(head, lines)


def group_table(rows, frame: str, group_type: str, variants=("pixel_1view", "pixel_1view_cd", "pixel_3d_cd")) -> str:
    keys = sorted({r["group"] for r in rows if r["group_type"] == group_type and r["frame"] == frame})
    lines = []
    for k in keys:
        line = [k]
        for v in variants:
            r = pick(rows, variant=v, frame=frame, source="all", subset="on1", group_type=group_type, group=k)
            line += [r.get("n", ""), num(r.get("contact cm med")), pct(r.get("hit@3cm"))]
        lines.append(line)
    head = ["group"] + [f"{v} {c}" for v in variants for c in ("n", "cm med", "<=3 cm")]
    return table(head, lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    rows = list(csv.DictReader(open(run / "roundtrip" / "summary.csv")))
    frames = sorted({r["frame"] for r in rows})
    variants = [v for pair in PAIRS for v in pair] + list(LATE)
    out = ["## 1. Round trip (contact point and lines), by frame group, source and variant", ""]
    for frame in frames:
        for source in ("demo", "template"):
            out += [f"### frame `{frame}`, source `{source}` (targets with a pixel in >= 1 view; on2 = both views)", ""]
            out += [roundtrip_table(rows, frame, source, variants), ""]
    out += ["## 2. Per frame: candidates, recall, target selection", ""]
    for v in ("pixel_3d", "pixel_3d_cd", "patch16_offset_3d_cd"):
        out += [f"### variant `{v}`", "", frame_table(rows, v), ""]
    gap, vis = gap_stats(run)
    out += ["## 3. Contact depth gap and visibility", "", gap, "", vis, ""]
    out += ["## 3b. Single-view contact error by contact depth gap (frame `far`, on1, demo + template)", ""]
    out += [gap_error_table(run), ""]
    for gt in ("kind", "split"):
        for frame in frames:
            out += [f"## 4. By {gt}, frame `{frame}` (all sources, on1)", "", group_table(rows, frame, gt), ""]
    path = run / "roundtrip" / "tables.md"
    path.write_text("\n".join(out))
    print(path)


if __name__ == "__main__":
    main()
