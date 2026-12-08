"""The scene table, the summary, the distribution figure and the recommended scenes of the sweep (AFFO-45).

Reads `<out>/scenes/ep*.json` (written by `scripts/rc365/ring_sweep.py`) and writes `scene_table.csv`, `handles.csv`,
`summary.json`, `clearance_distribution.png` and `picks.json` to <out>, with the overlay picture of every
recommended scene, and copies the small files to the tracked media folder of the weekly report.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

MEDIA = Path("report/media/weekly_2026_12_07/ring_drawer_demo/sweep")
TOP_BLOCKERS = 6
PERCENTILES = (("min", 0), ("p10", 10), ("median", 50), ("p90", 90), ("max", 100))


def load_scenes(out: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((out / "scenes").glob("ep*.json"))]


def classify(row: dict) -> str:
    if row["is_loop"]:
        return "loop"
    return "knob" if "knob" in row["reason"] else "solid_backing"


def table(scenes: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([s["row"] for s in scenes]).sort_values("episode").reset_index(drop=True)
    df.insert(df.columns.get_loc("is_loop") + 1, "handle_class", [classify(r) for r in df.to_dict("records")])
    return df


def handle_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("handle_model").agg(scenes=("episode", "size"), handle_class=("handle_class", "first"),
                                       length_cm=("handle_length_cm", "first"),
                                       loop_depth_cm=("loop_depth_cm", "first"),
                                       post_spacing_cm=("post_spacing_cm", "first"))
    return g.reset_index().sort_values("handle_model")


def _status(row: pd.Series, name: str) -> str:
    """complete | blocked_mid | blocked_start for one candidate in one loop scene."""
    if row.get(f"{name}_complete") is True:
        return "complete"
    first = row.get(f"{name}_first_blocked")
    return "blocked_mid" if first not in ("", None) and not pd.isna(first) and float(first) > 0 else "blocked_start"


def summarise(df: pd.DataFrame, names: list[str]) -> dict:
    loops = df[df.handle_class == "loop"]
    out = {
        "scenes": int(len(df)),
        "by_class": {k: int(v) for k, v in Counter(df.handle_class).items()},
        "handle_models": int(df.handle_model.nunique()),
        "loop_scenes": int(len(loops)),
        "candidates": {},
    }
    for name in names:
        if f"{name}_min_cm" not in loops:
            continue
        sub = loops[loops[f"{name}_min_cm"].notna()]
        status = Counter(_status(r, name) for _, r in sub.iterrows())
        blockers = Counter(sub[f"{name}_blocker"]).most_common(TOP_BLOCKERS)
        out["candidates"][name] = {
            "scenes": int(len(sub)),
            "complete": status.get("complete", 0),
            "blocked_mid_travel": status.get("blocked_mid", 0),
            "blocked_from_start": status.get("blocked_start", 0),
            "min_clearance_cm": {q: round(float(np.percentile(sub[f"{name}_min_cm"], p)), 2) for q, p in PERCENTILES},
            "static_min_clearance_cm": {q: round(float(np.percentile(sub[f"{name}_static_min_cm"], p)), 2)
                                        for q, p in PERCENTILES},
            "static_blocked_scenes": int((~sub[f"{name}_static_complete"].astype(bool)).sum()),
            "nearest_geom_at_minimum": [[_geom_kind(b), n] for b, n in blockers],
        }
    both = {}
    for g2 in [n for n in names if n != "g1" and f"{n}_complete" in loops]:
        ok = loops[(loops["g1_complete"] == True) & (loops[f"{g2}_complete"] == True)]  # noqa: E712
        both[g2] = int(len(ok))
    out["both_feasible_with_g1"] = both
    return out


def _geom_kind(name: str) -> str:
    """The geom name without the fixture prefix: `stack_4_right_group_1_3_door_g2` -> `door_g2`."""
    parts = str(name).split("_")
    return "_".join(parts[-2:]) if len(parts) > 1 else str(name)


def figure(df: pd.DataFrame, names: list[str], path: Path) -> None:
    loops = df[df.handle_class == "loop"]
    names = [n for n in names if f"{n}_min_cm" in loops]
    colors = {"g1": "#1f77b4", "g2_post_pos": "#9467bd", "g2_post_neg": "#8c564b", "g2_over": "#ff7f0e"}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    ax = axes[0]
    bins = np.arange(-10, 10.5, 0.5)
    for n in names:
        ax.hist(np.clip(loops[f"{n}_min_cm"], -9.75, 9.75), bins=bins, alpha=0.55, label=n, color=colors.get(n))
    ax.axvline(0, color="r", ls=":")
    ax.set_xlabel("smallest clearance over the whole travel (cm); values beyond ±10 cm drawn at the edge")
    ax.set_ylabel("scenes")
    ax.legend(fontsize=8)
    ax.set_title(f"{len(loops)} closed-loop-bar scenes (g1 and g2_post_* coincide)", fontsize=10)
    ax = axes[1]
    for n in names:
        v = np.sort(loops[f"{n}_static_min_cm"].to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", label=n, color=colors.get(n))
    ax.axvline(0, color="r", ls=":")
    ax.set_xlabel("smallest clearance to what does not move with the drawer (cm)")
    ax.set_ylabel("share of scenes (cumulative)")
    ax.set_title("against the static scene only")
    ax.legend(fontsize=8)
    ax = axes[2]
    kinds = ("complete", "blocked_mid", "blocked_start")
    shades = ("#2ca02c", "#ffbf00", "#d62728")
    counts = {n: Counter(_status(r, n) for _, r in loops.iterrows()) for n in names}
    bottom = np.zeros(len(names))
    for kind, shade in zip(kinds, shades):
        vals = np.array([counts[n].get(kind, 0) for n in names])
        ax.bar(names, vals, bottom=bottom, color=shade, label=kind.replace("_", " "))
        bottom += vals
    ax.set_ylabel("scenes")
    ax.set_title("whole travel feasible / blocked mid-travel / blocked at start", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def pick_scenes(df: pd.DataFrame, names: list[str]) -> list[dict]:
    """2-3 scenes for the demo: (1) both g1 and the g2 variants of the config feasible along the whole travel with the
    most room, (2) a candidate feasible at the start and blocked part-way, if there is one, (3) a candidate blocked
    from the start while g1 is not (the 'upright panel' case), if there is one."""
    loops = df[df.handle_class == "loop"].copy()
    posts = [n for n in names if n.startswith("g2_post")]
    picks: list[dict] = []
    both = loops[(loops.g1_complete == True) & np.logical_and.reduce([loops[f"{n}_complete"] == True for n in posts])]  # noqa: E712
    if len(both):
        both = both.assign(room=both[[f"{n}_min_cm" for n in ["g1", *posts]]].min(axis=1))
        best = both.sort_values(["room", "episode"], ascending=[False, True]).iloc[0]
        picks.append({"role": "both_feasible", "episode": int(best.episode), "handle_model": best.handle_model,
                      "why": f"g1 and {', '.join(posts)} feasible along the whole travel; "
                             f"smallest clearance of the three {best.room:.1f} cm"})
    for n in names:
        if f"{n}_first_blocked" not in loops:
            continue
        mid = loops[[_status(r, n) == "blocked_mid" for _, r in loops.iterrows()]]
        if len(mid):
            best = mid.sort_values("episode").iloc[0]
            picks.append({"role": "blocked_mid_travel", "episode": int(best.episode), "handle_model": best.handle_model,
                          "candidate": n, "why": f"{n} feasible at the start, first blocked at progress "
                                                 f"{best[f'{n}_first_blocked']} by {best[f'{n}_blocker']}"})
            break
    for n in names:  # g1 first; a later candidate only counts where g1 is feasible
        start = loops[[(_status(r, n) == "blocked_start") and (n == "g1" or r["g1_complete"] is True)
                       for _, r in loops.iterrows()]]
        if len(start):
            best = start.assign(m=start[f"{n}_min_cm"]).sort_values(["m", "episode"]).iloc[0]
            others = "" if n == "g1" else "g1 feasible, "
            picks.append({"role": "blocked_from_start", "episode": int(best.episode), "handle_model": best.handle_model,
                          "candidate": n, "why": f"{others}{n} blocked from the start by {best[f'{n}_blocker']} "
                                                 f"({best[f'{n}_min_cm']:+.1f} cm)"})
            break
    done = loops[loops.g1_complete == True]  # noqa: E712
    if len(done) and "g1_static_min_cm" in done:
        tight = done.sort_values(["g1_static_min_cm", "episode"]).iloc[0]
        picks.append({"role": "tightest_static", "episode": int(tight.episode), "handle_model": tight.handle_model,
                      "candidate": "g1", "why": f"g1 feasible but the smallest margin to a fixed part of any scene: "
                                                f"{tight.g1_static_min_cm:+.2f} cm to {tight.g1_static_blocker}"})
    seen, out = set(), []
    for p in picks:
        if p["episode"] not in seen:
            seen.add(p["episode"])
            out.append(p)
    return out


def build_report(out: Path, cfg: dict, ds: Path, repo: Path) -> None:
    scenes = load_scenes(out)
    df = table(scenes)
    names = list(cfg["candidates"])
    df.to_csv(out / "scene_table.csv", index=False)
    handle_table(df).to_csv(out / "handles.csv", index=False)
    summary = summarise(df, names)
    errors = sorted(p.name for p in (out / "errors").glob("*")) if (out / "errors").exists() else []
    summary["failed_scenes"] = errors
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    figure(df, names, out / "clearance_distribution.png")
    picks = pick_scenes(df, names) if (df.handle_class == "loop").any() else []
    (out / "picks.json").write_text(json.dumps(picks, indent=1))
    print(json.dumps(summary, indent=1))
    print(json.dumps(picks, indent=1))
    media = repo / MEDIA
    media.mkdir(parents=True, exist_ok=True)
    for name in ("scene_table.csv", "handles.csv", "summary.json", "picks.json", "clearance_distribution.png"):
        shutil.copy(out / name, media / name)
    if picks:
        _overlays(picks, out, media, cfg, ds)


def _overlays(picks: list[dict], out: Path, media: Path, cfg: dict, ds: Path) -> None:
    from affordance_vla.sim import robocasa365 as rc
    from affordance_vla.sim.ring_overlay import draw_overlay
    from affordance_vla.sim.ring_scene import scene_result

    env = rc.make_env(ds)
    for p in picks:
        ep = p["episode"]
        rc.reset_to_episode(env, rc.load_episode(ds, ep, actions=False))
        res = scene_result(env, ep, cfg)
        png = out / "overlays" / f"overlay_ep{ep:04d}.png"
        title = f"episode {ep} ({p['role']}): {res['part'].drawer}, handle {res['part'].model_name}"
        draw_overlay(env, res["part"], res["record"].motion, res["grasps"], res["feasibility"], cfg, png, title)
        shutil.copy(png, media / png.name)
        print(f"overlay {png}")
    env.close()
