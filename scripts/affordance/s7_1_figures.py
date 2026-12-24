"""S7-1 figures (AFFO-89): redundancy, usefulness, one worked example. CPU, matplotlib; reads <out>/*/summary.json.

python scripts/affordance/s7_1_figures.py --config configs/rc365/s7_1/analysis.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from affordance_vla.analysis import s7_1_samples as smp  # noqa: E402
from affordance_vla.analysis import s7_1_stats as st  # noqa: E402
from affordance_vla.analysis.s7_1_geometry import geometric_default  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
KIND_COLOUR = {"demo": "#2b6cb0", "a": "#dd6b20", "b": "#2f855a"}
KIND_NAME = {"demo": "demonstration", "a": "type (a): other instance", "b": "type (b): other grasp, same handle"}
TERTILES = ("low", "mid", "high")


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def redundancy_figure(out: Path, cfg: dict) -> None:
    res = json.loads((out / "redundancy/residuals.json").read_text())
    summ = json.loads((out / "redundancy/summary.json").read_text())
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        ("CoffeeSetupMug", "closing_deg", (0, 90, 18), "Mug: closing line vs geometric default"),
        ("OpenDrawer", "closing_deg", (0, 90, 18), "Drawer handle: closing line vs geometric default"),
        ("CoffeeSetupMug", "approach_deg", (0, 180, 18), "Mug: approach direction vs geometric default"),
    ]
    for a, (task, key, (lo, hi, nb), title) in zip(ax.ravel()[:3], panels):
        bins = np.linspace(lo, hi, nb + 1)
        data = [
            [r[key] for r in res if r["task"] == task and r["kind"] == k and r[key] is not None] for k in KIND_COLOUR
        ]
        a.hist(
            data, bins=bins, stacked=True, color=list(KIND_COLOUR.values()), label=[KIND_NAME[k] for k in KIND_COLOUR]
        )
        allv = [v for d in data for v in d]
        a.axvline(np.median(allv), color="k", lw=2)
        a.text(
            np.median(allv),
            a.get_ylim()[1] * 0.93,
            f" median {np.median(allv):.0f}°\n n = {len(allv)}",
            va="top",
            fontsize=10,
        )
        a.axvline(cfg["reading"]["close_share_deg"], color="grey", ls="--")
        a.set_title(title, fontsize=11)
        a.set_xlabel("angle to the default (degrees); 0 = the plan equals the default")
        a.set_ylabel("training samples")
    ax[0, 0].legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.8))
    a = ax[1, 1]
    sc = summ["same_contact"]
    tasks = list(sc)
    width = 0.25
    for i, nd in enumerate(("1", "2", "3")):
        vals = [sc[t]["directions_per_group"].get(nd, 0) for t in tasks]
        bars = a.bar(
            np.arange(len(tasks)) + (i - 1) * width, vals, width, label=f"{nd} direction{'s' if nd != '1' else ''}"
        )
        a.bar_label(bars, fontsize=9)
    a.set_xticks(range(len(tasks)))
    a.set_xticklabels(
        [
            f"{t}\n{sc[t]['with_differing_neighbour']} of {sc[t]['samples']} samples have a differing neighbour\n"
            f"({100 * sc[t]['share_of_with_neighbour']:.0f}% of the {sc[t]['with_neighbour']} that have a neighbour)"
            for t in tasks
        ],
        fontsize=9,
    )
    a.set_ylabel("contact groups (same instance, contacts within 1 cm)")
    a.set_title("Same contact point: how many different directions?", fontsize=11)
    a.legend(fontsize=9)
    fig.suptitle(
        "Is the plan's direction fixed by contact + instance geometry? (K-GT training samples; dashed = 30°)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "figures/redundancy.png", dpi=130)
    plt.close(fig)


def tertile_rates(items: list[dict], metric: str, min_stratum: int) -> dict:
    labelled, _ = st.label_tertiles(items, metric, lambda e: (e["group"], e["cell"]), min_stratum)
    return {
        t: [sum(e["success"] for e in labelled if e["tertile"] == t), sum(e["tertile"] == t for e in labelled)]
        for t in TERTILES
    }


def usefulness_figure(out: Path, cfg: dict) -> None:
    res = json.loads((out / "usefulness/summary.json").read_text())
    rows = st.load_rows(W / "runs/rc365_category", cfg["eval_runs"])
    items = st.episodes(rows, cfg["mug_cells"])
    fig, ax = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1.25]})
    a = ax[0]
    sets = [("both cells", items, "#4a5568")] + [
        (c, [e for e in items if e["cell"] == c], col) for c, col in zip(cfg["mug_cells"], ("#2b6cb0", "#dd6b20"))
    ]
    w = 0.26
    for i, (name, sub, col) in enumerate(sets):
        rates = tertile_rates(sub, "closing", cfg["min_stratum"])
        for j, t in enumerate(TERTILES):
            wins, n = rates[t]
            lo, hi = wilson(wins, n)
            x = j + (i - 1) * w
            a.bar(x, wins / n, w, color=col, alpha=0.85, label=name if j == 0 else None)
            a.errorbar(x, wins / n, yerr=[[wins / n - lo], [hi - wins / n]], color="k", capsize=3, lw=1)
            a.text(x, hi + 0.01, f"{wins}/{n}", ha="center", fontsize=8)
    a.set_xticks(range(3))
    a.set_xticklabels(["lowest third\nof closing-line error", "middle third", "highest third"])
    a.set_ylabel("success rate (Wilson 95 % interval)")
    a.set_title(
        "Success by tertile of the first-event closing-line error\n(tertiles in each group x cell; 7 groups pooled)",
        fontsize=11,
    )
    a.set_ylim(0, 0.62)
    a.legend(fontsize=9)
    a = ax[1]
    keys = [
        ("closing — pooled (primary)", res["main"]["closing"]),
        ("approach — pooled", res["main"]["approach"]),
        ("closing, control A (first event <= 5 cm)", res["controls"]["closing/A"]),
        ("closing, control B (position strata)", res["controls"]["closing/B"]),
        ("approach, control A", res["controls"]["approach/A"]),
        ("approach, control B", res["controls"]["approach/B"]),
    ]
    keys += [(f"closing — {c}", res["scopes"][f"cell:{c}"]["closing"]) for c in cfg["mug_cells"]]
    keys += [
        (f"closing — {g}", res["scopes"][f"group:{g}"]["closing"])
        for g in ("C0", "I-GT", "K-GT", "K-GT-Dwrong", "K-GT-Dnone", "K-Pred", "K-Pred-Reg")
    ]
    for i, (name, r) in enumerate(keys[::-1]):
        d, ci = r["difference"], r["ci95"]
        a.errorbar(
            d,
            i,
            xerr=[[d - ci[0]], [ci[1] - d]],
            fmt="o",
            color="#2b6cb0" if "pooled" in name else "#4a5568",
            capsize=3,
        )
        a.text(
            max(ci[1], 0) + 3,
            i,
            f"{d:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}]  {r['verdict']}",
            va="center",
            fontsize=8,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
    a.set_yticks(range(len(keys)))
    a.set_yticklabels([k for k, _ in keys[::-1]], fontsize=9)
    for x, ls, lab in (
        (0, "-", "0"),
        (cfg["verdict"]["none_points"], ":", "5"),
        (cfg["verdict"]["useful_points"], "--", "10"),
    ):
        a.axvline(x, color="grey", ls=ls)
    a.set_xlim(-60, 110)
    a.set_xlabel("success(lowest third) - success(highest third), points  (dotted 5, dashed 10)")
    a.set_title("Contrast, cluster-bootstrap 95 % interval, and verdict (registered rule)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "figures/usefulness.png", dpi=130)
    plt.close(fig)


def example_figure(out: Path, cfg: dict) -> dict:
    """Worked example, picked by a rule: the first mug demonstration (lowest episode id) of K-GT's data, and the
    week's standard closed-loop episode M_tall_thin #000 of K-GT."""
    s41, extract = W / cfg["s4_1"], W / cfg["extract"]
    sample = next(
        s
        for s in smp.load_samples(
            s41, extract, "CoffeeSetupMug", smp.mug_instances(extract), cfg["bundle"], tuple(cfg["exclude"])
        )
        if s.kind == "demo"
    )
    surf = smp.surface_of(sample.task, sample.instance, extract, s41)
    g = cfg["geometry"]
    d = geometric_default(
        surf.points, surf.normals, sample.contact, g["neighbour_radius_m"], g["min_neighbours"], g["bar_elongation"]
    )
    fig, ax = plt.subplots(1, 4, figsize=(20, 6.6), gridspec_kw={"width_ratios": [1, 1, 1, 0.9]})
    planes = [(0, 1, "x", "y"), (0, 2, "x", "z"), (1, 2, "y", "z")]
    scale = 0.05
    for a, (i, j, ni, nj) in zip(ax[:3], planes):
        a.scatter(surf.points[:, i], surf.points[:, j], s=2, color="#cbd5e0")
        a.scatter(*sample.contact[[i, j]], s=90, color="k", zorder=5, label="contact")
        for vec, col, ls, lab, line in (
            (sample.closing, "#2b6cb0", "-", "plan closing line", True),
            (sample.approach, "#c53030", "-", "plan approach", False),
            (d.closing, "#2f855a", "--", "default closing line", True),
            (d.approach, "#dd6b20", "--", "default approach", False),
        ):
            if line:
                for sgn in (1, -1):
                    a.plot(
                        *zip(sample.contact[[i, j]], sample.contact[[i, j]] + sgn * scale * vec[[i, j]]),
                        color=col,
                        ls=ls,
                        lw=2,
                        label=lab if sgn == 1 else None,
                    )
            else:
                a.annotate(
                    "",
                    xy=sample.contact[[i, j]] + scale * vec[[i, j]],
                    xytext=sample.contact[[i, j]],
                    arrowprops={"color": col, "ls": ls, "lw": 2, "arrowstyle": "->"},
                )
                a.plot([], [], color=col, ls=ls, label=lab)
        a.set_aspect("equal")
        a.set_xlabel(f"{ni} (m, mug body frame)")
        a.set_ylabel(f"{nj} (m)")
    ax[0].legend(fontsize=8, loc="lower left")
    ax[1].set_title(
        f"{sample.name} (mug {sample.instance.split('/')[-1]}): the first demonstration in index order", fontsize=10
    )
    rows = st.load_rows(W / "runs/rc365_category", cfg["eval_runs"])
    items = st.episodes(rows, cfg["mug_cells"])
    ep = next(e for e in items if e["group"] == "K-GT" and e["cell"] == "M_tall_thin" and e["index"] == 0)
    lab, _ = st.label_tertiles(
        [e for e in items if e["group"] == "K-GT" and e["cell"] == "M_tall_thin"],
        "closing",
        lambda e: (e["group"], e["cell"]),
        cfg["min_stratum"],
    )
    tert = next((e["tertile"] for e in lab if e["index"] == 0), "no first event")
    from affordance_vla.analysis.s7_1_geometry import direction_angle_deg, line_angle_deg

    close_res = line_angle_deg(sample.closing, d.closing)
    app_res = direction_angle_deg(sample.approach, d.approach)
    text = (
        f"PART 1  training sample\n  contact on a {'bar-like' if d.bar_like else 'wall-like'} patch\n"
        f"  closing line vs default: {close_res:.0f}°\n  approach vs default: {app_res:.0f}°\n\n"
        f"PART 2  closed loop, K-GT\n  M_tall_thin #000\n  first-event closing-line error: "
        f"{'-' if ep['closing'] is None else format(ep['closing'], '.0f') + '°'}\n  position error: "
        f"{'-' if ep['pos'] is None else format(100 * ep['pos'], '.1f') + ' cm'}\n  tertile of closing error: {tert}\n"
        f"  outcome: {'success' if ep['success'] else 'failure'}\n  failure class: {ep['cls']}"
    )
    ax[3].axis("off")
    ax[3].text(0, 1, text, va="top", family="monospace", fontsize=10)
    fig.suptitle(
        "One example through both parts: the training label's direction vs the surface-only default, and a closed-loop "
        "episode's error",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(out / "figures/example.png", dpi=120)
    plt.close(fig)
    return {
        "sample": sample.name,
        "closing_residual_deg": close_res,
        "approach_residual_deg": app_res,
        "episode": ep,
        "tertile": tert,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rc365/s7_1/analysis.yaml")
    cfg = load_config(ap.parse_args().config)
    out = W / cfg["out"]
    (out / "figures").mkdir(parents=True, exist_ok=True)
    redundancy_figure(out, cfg)
    usefulness_figure(out, cfg)
    info = example_figure(out, cfg)
    (out / "figures/example.json").write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
