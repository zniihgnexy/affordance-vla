"""Markdown tables of the check results (AFFO-32): one table per check, family and radius."""

from __future__ import annotations


def _f(x, digits: int = 2) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _angle(d: dict) -> str:
    return "-" if d.get("median_deg") is None else f"{d['median_deg']:.0f}° ({d['n']})"


def retrieval_table(block: dict) -> str:
    rows = [
        "| set | accuracy [95% CI] | balanced acc. | class ratio | closing err. (n) | motion err. (n) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, r in block["sets"].items():
        lo, hi = r["accuracy_ci95"]
        ratio = r.get("class_ratio", {}).get("ratio")
        rows.append(
            f"| {name} | {r['accuracy']:.2f} [{lo:.2f}, {hi:.2f}] | {r['balanced_accuracy']:.2f} | {_f(ratio)} | "
            f"{_angle(r['closing'])} | {_angle(r['motion'])} |"
        )
    return "\n".join(rows)


def predict_table(block: dict) -> str:
    ref = block["reference"]
    lines = [
        f"Reference: closing line unchanged {_angle(ref['closing_unchanged'])}; mean motion direction "
        f"{_angle(ref['motion_mean_direction'])}; commonest type {ref['type_majority']:.2f}.",
        "",
        "| set | method | closing err. | motion err. (n) | type acc. |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, methods in block["sets"].items():
        for method, r in methods.items():
            lines.append(
                f"| {name} | {method} | {_angle(r['closing'])} | {_angle(r['motion'])} | {r['type_accuracy']:.2f} |"
            )
    return "\n".join(lines)


def check_markdown(results: dict, chosen_radius: float) -> str:
    out = [
        f"Events {results['events']} (dropped, incomplete window: {results['dropped_incomplete']}); radius chosen: "
        f"{results['radius']['chosen']} {results['radius']['score_balanced_accuracy_pretrain_loko']}",
        "",
    ]
    for fam, checks in results["families"].items():
        for tag, block in checks["check1"].items():
            out += [
                f"### Check 1, {fam}, {tag} (pretrain leave-one-kitchen-out; n={block['n']}, "
                f"majority {block['majority_rate']:.2f})",
                "",
                retrieval_table(block),
                "",
            ]
        for tag, block in checks["check2"].items():
            out += [
                f"### Check 2, {fam}, {tag} (pretrain gallery {block['gallery']}, target query {block['query']}, "
                f"shared kitchens {block['shared_kitchens']}, shared instances {block['shared_instances']}, "
                f"majority {block['majority_rate']:.2f})",
                "",
                retrieval_table(block),
                "",
            ]
        for tag, block in checks["check3"].items():
            out += [f"### Check 3, {fam}, {tag}", "", predict_table(block), ""]
    return "\n".join(out)
