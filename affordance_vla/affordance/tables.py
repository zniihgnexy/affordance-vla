"""Group per-sample rows into the report tables (medians, percentiles, hit rates). No I/O besides a Markdown writer."""

from __future__ import annotations

import numpy as np

CONTACT_HITS = (0.01, 0.02, 0.03)
MEDIAN_COLS = {
    "top_contact_m": ("contact cm", 100.0),
    "top_closing_deg": ("closing deg", 1.0),
    "top_approach_deg": ("approach deg", 1.0),
    "axis_signed_deg": ("axis signed deg", 1.0),
    "axis_unsigned_deg": ("axis line deg", 1.0),
    "axis_offset_m": ("axis offset cm", 100.0),
    "width_err_m": ("width err cm", 100.0),
    "travel_err": ("travel err", 1.0),
    "view_agree_median_m": ("2-view 3D cm", 100.0),
}


def _vals(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows if r.get(key) is not None], float)


def summarise(rows: list[dict]) -> dict:
    """One table row for a group of sample rows: counts, decode rate, medians / 90th percentiles of the errors (in
    the units of MEDIAN_COLS), contact hit rates over all samples (a sample with no candidate is a miss), top-1
    target rate, recall."""
    out: dict = {
        "n": len(rows),
        "decoded": float(np.mean([bool(r.get("decoded")) for r in rows])) if rows else float("nan"),
    }
    contact = [r["top_contact_m"] if r.get("top_contact_m") is not None else np.inf for r in rows]
    for t in CONTACT_HITS:
        out[f"hit@{int(round(t * 100))}cm"] = float(np.mean(np.array(contact) <= t)) if rows else float("nan")
    for key, (name, scale) in MEDIAN_COLS.items():
        v = _vals(rows, key)
        out[f"{name} med"] = float(np.median(v) * scale) if len(v) else None
        out[f"{name} p90"] = float(np.percentile(v, 90) * scale) if len(v) else None
        out[f"{name} n"] = int(len(v))
    out["recall"] = float(np.mean(_vals(rows, "recall"))) if len(_vals(rows, "recall")) else None
    out["top_is_target"] = float(np.mean(_vals(rows, "top_is_target"))) if len(_vals(rows, "top_is_target")) else None
    return out


FRAME_COLS = (
    "n_targets",
    "n_template",
    "n_candidates",
    "n_findable",
    "recall",
    "recall_findable",
    "precision",
    "named_found",
    "named_top",
    "chance_top",
)


def summarise_frames(rows: list[dict]) -> dict:
    """The frame rows of `evaluate_scene` as means over frames (NaN entries skipped), and the median rank of the named
    target's candidate among all candidates (by confidence) where it was found."""
    out: dict = {"n": len(rows)}
    for key in FRAME_COLS:
        v = np.array([r[key] for r in rows if r.get(key) is not None], float)
        v = v[~np.isnan(v)]
        out[f"{key} mean"] = float(v.mean()) if len(v) else None
    ranks = [r["named_rank"] for r in rows if r.get("named_rank") is not None]
    out["named_rank median"] = float(np.median(ranks)) if ranks else None
    return out


def group_by(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        out.setdefault(tuple(r.get(k) for k in keys), []).append(r)
    return dict(sorted(out.items(), key=lambda kv: tuple(str(x) for x in kv[0])))


def markdown(table: list[dict], columns: list[str], digits: int = 2) -> str:
    """A Markdown table of the chosen columns of a list of dicts (None -> '-')."""

    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "-"
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n"
    return head + "".join("| " + " | ".join(cell(r.get(c)) for c in columns) + " |\n" for r in table)
