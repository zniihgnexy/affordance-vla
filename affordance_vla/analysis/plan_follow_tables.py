"""Markdown tables of the Q1 re-score (AFFO-53) from `summarise_model` results; plain strings, no plotting."""
from __future__ import annotations

from collections.abc import Mapping


def pct(share: Mapping, digits: int = 0) -> str:
    """'k/n (p%) [low-high%]' of a `bootstrap_share` result."""
    if not share.get("n"):
        return "-"
    return (f"{share['k']}/{share['n']} ({100 * share['share']:.{digits}f}%) "
            f"[{100 * share['low']:.0f}-{100 * share['high']:.0f}]")


def num(mean: Mapping, digits: int = 2) -> str:
    """'m [low, high]' of a `bootstrap_mean` result."""
    if not mean.get("n"):
        return "-"
    return f"{mean['mean']:.{digits}f} [{mean['low']:.{digits}f}, {mean['high']:.{digits}f}]"


def cm(stat: Mapping) -> str:
    """Median and quartiles of a distance in metres, written in centimetres."""
    return f"{100 * stat['median']:.1f} ({100 * stat['q25']:.1f}-{100 * stat['q75']:.1f})"


def outcome_table(models: Mapping[str, dict], radius_cm: int, given: str, cell: str = "all") -> str:
    head = (f"| model | n | event | followed {radius_cm} cm | went to the original | elsewhere | no event | "
            "closest to the moved contact, cm | stalled | stall to the moved contact, cm |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
    lines = []
    for name, summary in models.items():
        if given not in summary["given"]:
            continue
        group = summary["given"][given]["all" if cell == "all" else "tasks"]
        group = group if cell == "all" else group[cell]
        o = group[f"outcome_{radius_cm}"]
        c = o["counts"]
        lines.append(f"| {name} | {group['n']} | {100 * group['event_rate']:.0f}% | {pct(o['followed'])} | "
                     f"{c['original']} | {c['elsewhere']} | {c['none']} | {cm(group['closest_moved'])} | "
                     f"{pct(group['stalled'])} | {cm(group['final_to_moved'])} |")
    return head + "\n".join(lines) + "\n"


def f_table(models: Mapping[str, dict], tasks: list[str] | None = None) -> str:
    head = ("| model | pairs | f at the first event, mean [95% CI] | median | f peak | f at the end "
            "| share f >= 0.5 |\n| --- | --- | --- | --- | --- | --- | --- |\n")
    lines = []
    for name, summary in models.items():
        if "f" not in summary:
            continue
        blocks = {"all": summary["f"]["all"]} if tasks is None else {t: summary["f"]["tasks"][t] for t in tasks
                                                                     if t in summary["f"]["tasks"]}
        for label, block in blocks.items():
            tag = name if tasks is None else f"{name} {label}"
            lines.append(f"| {tag} | {block['f']['n']} | {num(block['f'])} | {block['f']['median']:.2f} | "
                         f"{num(block['f_peak'])} | {num(block['f_final'])} | {pct(block['share_f_ge_half'])} |")
    return head + "\n".join(lines) + "\n"


def old_scoring(models: Mapping[str, list[dict]], radius: float = 0.03) -> dict[str, dict]:
    """AFFO-20's own scoring from the same records (episodes with a first event only), to check the re-score reads the
    same data: `{model: {given: {"reached_true": [k, n], "reached_moved": [k, n]}}}` at `radius` metres."""
    out: dict[str, dict] = {}
    for name, rows in models.items():
        for given in sorted({r["plan_given"] for r in rows}):
            have = [r["plan"] for r in rows if r["plan_given"] == given and r["plan"]["first_event"] is not None]
            out.setdefault(name, {})[given] = {
                "reached_true": [sum(p["distance_to_true"] <= radius for p in have), len(have)],
                "reached_moved": [sum(p["distance_to_moved"] <= radius for p in have), len(have)]}
    return out
