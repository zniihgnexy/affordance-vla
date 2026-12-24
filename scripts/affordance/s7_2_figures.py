"""S7-2: the figures of the record (server, CPU only; two steps because matplotlib is not in the simulator env).

Example scene, picked by a rule written in the record before the results: among the scenes with two kept directions
whose closing lines differ by at least 30 degrees, the one with the smallest source episode; in it the pair with the
largest difference (ties: the variants in alphabetical order). It is told along map -> record -> plan -> action ->
outcome in two large figures; the third figure holds the run's numbers. Files in `<out>/figures/`: `frames/*.png` (step
`frames`), `example_plan.png`, `example_action.png`, `numbers.png`, `example.json` (step `draw`).

  # step 1, simulator env: render the four action frames of both episodes offscreen (software rendering)
  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s7_2_figures.py --config configs/affordance/s7_2_directions.yaml --step frames
  # step 2, project env (matplotlib): the three figures
  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s7_2_figures.py --config configs/affordance/s7_2_directions.yaml --step draw
  ... --scene 14 --pair roll:-45 roll:60            # another scene or pair (both steps; written to example.json)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.analysis import s7_2_stats as st
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
CAMERA, HAND_CAMERA, SIZE = "robot0_agentview_left", "robot0_eye_in_hand", 480
STEPS_FROM_CLOSE = {"approach": -30, "closing": 0, "carry": 45}  # the closing command is the executed close_step
FRAME_NAMES = (*STEPS_FROM_CLOSE, "end")


def pick(
    rows: list[dict], min_deg: float, tol: float, scene: int | None, pair: list[str] | None
) -> tuple[int, list[dict]]:
    """The example by the rule above, or the scene / pair asked for."""
    pairs = st.scene_pairs(rows)
    if scene is None:
        scene = min(ep for ep, ps in pairs.items() if any(a >= min_deg - tol for _, _, a in ps))
    if pair is None:
        pair = list(max(sorted(pairs[scene], key=lambda p: (p[0], p[1])), key=lambda p: p[2])[:2])
    chosen = [
        next(r for r in rows if r["source_episode"] == scene and r["variant"] == v and r.get("kept")) for v in pair
    ]
    return scene, chosen


def render_frames(cfg: dict, work: Path, out: Path, chosen: list[dict]) -> None:
    """Step 1: four frames per episode (approach, closing command in the hand camera, carry, end) as PNG."""
    from PIL import Image

    from affordance_vla.sim import robocasa365 as rc

    d = cfg["directions"]
    base = rc.dataset_dir(work / cfg["data_root"], d["task"], d["source_split"])
    env = rc.make_env(base)
    (out / "figures/frames").mkdir(parents=True, exist_ok=True)
    for rec in chosen:
        z = np.load(out / "counterfactual/samples" / d["task"] / rec["sample"] / "sample.npz")
        meta = rc.load_episode(base, rec["source_episode"], actions=False)
        episode = {"states": z["states"], "actions": z["actions"], "model": meta["model"], "ep_meta": meta["ep_meta"]}
        rc.reset_to_episode(env, episode)
        n, close = len(z["states"]), rec["close_exec"]
        steps = {name: int(np.clip(close + delta, 0, n - 1)) for name, delta in STEPS_FROM_CLOSE.items()} | {
            "end": n - 1
        }
        for name, step in steps.items():
            rc.set_state(env, z["states"][step])
            rgb = rc.render_view(env, HAND_CAMERA if name == "closing" else CAMERA, SIZE)["rgb"]
            Image.fromarray(rgb).save(out / "figures/frames" / f"{rec['sample']}_{name}_{step}.png")


def read_frames(out: Path, rec: dict) -> list[tuple[str, np.ndarray]]:
    from PIL import Image

    found = {}
    for name in FRAME_NAMES:
        path = next((out / "figures/frames").glob(f"{rec['sample']}_{name}_*.png"))
        found[name] = (f"{name} (step {path.stem.rsplit('_', 1)[1]})", np.asarray(Image.open(path).convert("RGB")))
    return [found[name] for name in FRAME_NAMES]


def draw_figures(cfg: dict, out: Path, rows: list[dict], scene: int, chosen: list[dict]) -> None:
    """Step 2: the three figures."""
    from affordance_vla.viz import s7_2_example as fig
    from affordance_vla.viz.category_pages import load_event, load_frame

    d = cfg["directions"]
    episodes = []
    for rec in chosen:
        sdir = out / "counterfactual/samples" / d["task"] / rec["sample"]
        label = load_frame(sdir / "labels_moved", "lead30")
        episodes.append(
            {
                "rec": rec,
                "ev": load_event(sdir / "labels_moved"),
                "map_rgb": label["rgb"][0],
                "map_view": label["views"][0],
                "frames": read_frames(out, rec),
            }
        )
    a, b = (e["rec"]["variant"] for e in episodes)
    diff = next(p[2] for p in st.scene_pairs(rows)[scene] if {p[0], p[1]} == {a, b})
    head = [
        f"S7-2: scene {scene}, one contact point, two directions: {a} and {b}",
        f"closing lines {diff:.0f} deg apart; both kept (task check); {d['task']}, pretrain demonstration {scene}",
    ]
    fig.example_plan_figure(out / "figures/example_plan.png", episodes, head)
    fig.example_action_figure(out / "figures/example_action.png", episodes, head)
    summary = json.loads((out / "report/summary.json").read_text())
    pair_deg = [p[2] for ps in st.scene_pairs(rows).values() for p in ps]
    err_deg = [r["closing_err_deg"] for r in rows if r.get("kept")]
    title = [f"S7-2: {summary['attempts']} attempts in {summary['scenes']['scenes']} scenes", "the run's numbers"]
    fig.numbers_figure(out / "figures/numbers.png", summary, pair_deg, err_deg, title)
    example = {"scene": scene, "variants": [a, b], "closing_difference_deg": float(diff)}
    (out / "figures/example.json").write_text(json.dumps(example, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--step", choices=["frames", "draw"], required=True)
    ap.add_argument("--scene", type=int)
    ap.add_argument("--pair", nargs=2)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    d = cfg["directions"]
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    rows = st.load_attempts(out)
    scene, chosen = pick(rows, d["pair_min_deg"], d["pair_tolerance_deg"], args.scene, args.pair)
    if args.step == "frames":
        render_frames(cfg, work, out, chosen)
    else:
        draw_figures(cfg, out, rows, scene, chosen)
    print(args.step, "done:", scene, [r["variant"] for r in chosen])


if __name__ == "__main__":
    main()
