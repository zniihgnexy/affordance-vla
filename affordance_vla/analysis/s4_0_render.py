"""Render the failure gallery of an S4-0 evaluation run (AFFO-62): pair strips, the overview and the all-episode table.

`render_all(eval_dir, media_dir, labels_by_platform)` reads `<eval_dir>/episodes.jsonl` and the episode folders it
points to, applies the selection rule of `s4_0_gallery` and writes JPEGs into `media_dir`:
  pairs/<cell>_<index>.jpg   seen episode (top) and the new cell's episode (bottom), the same seed, four moments
  overview.jpg               one tile per drawn episode (the contact moment), grouped by cell, border = outcome
and returns the table of every recorded episode (drawn or not) and the list of written pairs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from affordance_vla.analysis.rc365_failures import classify_failure
from affordance_vla.analysis.s4_0_draw import Episode, draw_overlay, pair_figure
from affordance_vla.analysis.s4_0_gallery import episode_table, select_episodes

JPEG_DPI = 80


def read_rows(eval_dir: Path) -> list[dict]:
    """Rows of episodes.jsonl (one per finished episode)."""
    lines = (Path(eval_dir) / "episodes.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def failure_of(row: dict) -> str | None:
    """Coarse failure class (rc365_failures) of a failed row, None for a success."""
    return None if row["success"] else classify_failure(row["task"], row["trace"])


def _episode(eval_dir: Path, row: dict) -> Episode:
    return Episode(Path(eval_dir) / row["gallery"])


def render_pairs(eval_dir: Path, rows: list[dict], chosen: dict[tuple[str, int], str], seen_of: dict[str, str],
                 media_dir: Path) -> list[dict[str, Any]]:
    """One figure per drawn non-seen episode, the seen episode of the same seed on top."""
    by_key = {(r["condition"], r["index"]): r for r in rows}
    out_dir = Path(media_dir) / "pairs"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (cell, index), why in sorted(chosen.items()):
        if cell not in seen_of or (seen_of[cell], index) not in by_key:
            continue
        new, seen = by_key[(cell, index)], by_key[(seen_of[cell], index)]
        fig = pair_figure([(_episode(eval_dir, seen), failure_of(seen)), (_episode(eval_dir, new), failure_of(new))],
                          "left", f"{cell} #{index:02d}: same seed, seen cell above, new cell below")
        path = out_dir / f"{cell}_{index:02d}.jpg"
        fig.savefig(path, dpi=JPEG_DPI, pil_kwargs={"quality": 80})
        fig.clf()
        written.append({"cell": cell, "index": index, "why": why, "file": str(path.relative_to(media_dir)),
                        "seen_outcome": "success" if seen["success"] else "fail",
                        "new_outcome": "success" if new["success"] else "fail", "failure": failure_of(new)})
    return written


def render_overview(eval_dir: Path, rows: list[dict], chosen: dict[tuple[str, int], str], media_dir: Path) -> str:
    """One tile per drawn episode at its contact moment; rows = cells, border green = success, red = fail."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["condition"], r["index"]): r for r in rows}
    cells = sorted({c for c, _ in chosen})
    columns = max(sum(1 for c, _ in chosen if c == cell) for cell in cells)
    fig, axes = plt.subplots(len(cells), columns, figsize=(1.9 * columns, 2.15 * len(cells)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for r, cell in enumerate(cells):
        for c, index in enumerate(sorted(i for k, i in chosen if k == cell)):
            row = by_key[(cell, index)]
            episode = _episode(eval_dir, row)
            over = episode.overlay("left", episode.moments()["contact"])
            ax = axes[r, c]
            ax.axis("on")
            draw_overlay(ax, over)
            colour = "limegreen" if row["success"] else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(colour)
                spine.set_linewidth(3)
            ax.set_title(f"{cell} #{index:02d}" + ("" if row["success"] else f"\n{failure_of(row)}"), fontsize=6)
    fig.suptitle("Failure gallery: every drawn episode at its contact moment (green = success, red = fail)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=2.2)
    path = Path(media_dir) / "overview.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=JPEG_DPI * 1.25, pil_kwargs={"quality": 82})
    plt.close(fig)
    return path.name


def render_all(eval_dir: Path, media_dir: Path, labels_by_platform: dict[str, list[str]]) -> dict[str, Any]:
    """Select (rule in s4_0_gallery), draw, and return {"table", "pairs", "overview", "chosen"}."""
    rows = read_rows(eval_dir)
    done = {(r["condition"]) for r in rows}
    labels = {p: [c for c in cells if c in done] for p, cells in labels_by_platform.items()}
    chosen = select_episodes(rows, labels)
    seen_of = {c: cells[0] for cells in labels.values() for c in cells[1:] if cells}
    pairs = render_pairs(Path(eval_dir), rows, chosen, seen_of, Path(media_dir))
    overview = render_overview(Path(eval_dir), rows, chosen, Path(media_dir))
    table = episode_table(rows, chosen)
    for entry in table:
        row = next(r for r in rows if (r["condition"], r["index"]) == (entry["cell"], entry["index"]))
        entry["failure"] = failure_of(row) or ""
    return {"table": table, "pairs": pairs, "overview": overview,
            "chosen": {f"{c}#{i}": w for (c, i), w in chosen.items()},
            "n_drawn": len(chosen), "n_recorded": len(rows),
            "min_distance_cm": _min_distances(Path(eval_dir), rows, chosen)}


def _min_distances(eval_dir: Path, rows: list[dict], chosen: dict[tuple[str, int], str]) -> dict[str, float]:
    """Closest gripper-to-part distance (cm) of every drawn episode."""
    by_key = {(r["condition"], r["index"]): r for r in rows}
    return {f"{c}#{i}": round(_episode(eval_dir, by_key[(c, i)]).min_distance_cm(), 1) for (c, i) in chosen}


def markdown_table(table: list[dict[str, Any]]) -> str:
    """The all-episode table as markdown (id, cell, instance / handle, result, failure class, drawn or not)."""
    lines = ["| id | cell | instance / handle | result | failure class | drawn | why |",
             "|---|---|---|---|---|---|---|"]
    for t in table:
        lines.append(f"| {t['id']} | {t['cell']} | {t['what']} | {t['outcome']} | {t['failure']} | "
                     f"{'yes' if t['drawn'] else 'no'} | {t['why']} |")
    return "\n".join(lines)

