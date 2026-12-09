"""Local RoboCasa365 simulator: replay a recorded demonstration in the MuJoCo viewer with its interaction labels, list
what is downloaded, make stills, and check this Mac against what was recorded. Start it with scripts/local/rc365.sh:
    bash scripts/local/rc365.sh list-demos
    bash scripts/local/rc365.sh demo   --task TurnOffStove --episode 0 --labels
    bash scripts/local/rc365.sh shot   --task TurnOffStove --episode 0 --out runs/rc365_demo/TurnOffStove_0.png
    bash scripts/local/rc365.sh check-labels --task TurnOffStove --episode 0
    bash scripts/local/rc365.sh check-render --task TurnOffStove --episode 0
    bash scripts/local/rc365.sh list    <evaluation run>                       # the recorded policy rollouts
    bash scripts/local/rc365.sh rollout <evaluation run> --task OpenDrawer --episode 0 [--given moved]   # MuJoCo window
    bash scripts/local/rc365.sh rollout <evaluation run> --task OpenDrawer --episode 0 --out clip.mp4    # no window
    bash scripts/local/rc365.sh check-frame <run> --task OpenDrawer --episode 0   # base frame of the recorded plans
    bash scripts/local/rc365.sh record-fake --task OpenDrawer --episode 0 --out runs/rc365_rollout_fake  # test data
Defaults come from configs/sim/rc365_local.yaml (--config picks another file, --set key=value overrides an entry).
Labels are simulator truth (ORACLE), computed here by the same code as the server extraction, not model predictions.
A rollout is shown from the simulator states the server's evaluation recorded (AFFO-20 `record_states`); no policy
runs here, and `record-fake` writes a FAKE one from a demonstration (marked as such) to try the viewer before real
ones exist.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.sim import rc365_demo as demo  # noqa: E402
from affordance_vla.sim import rc365_label_draw as draw  # noqa: E402
from affordance_vla.sim import rc365_rollout_draw as rdraw  # noqa: E402
from affordance_vla.sim import robocasa365 as rc  # noqa: E402

DEFAULT_CONFIG = REPO / "configs/sim/rc365_local.yaml"
# git-ignored runs/ live once, in the main clone, so every task worktree sees the same labels and server records
HOME = Path(os.environ.get("RC365_MAIN", REPO))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["list-demos", "demo", "shot", "check-labels", "check-render", "list", "rollout",
                                        "check-frame", "record-fake"])
    ap.add_argument("path", nargs="?", type=Path, help="list / rollout: an evaluation run (or a folder of runs)")
    ap.add_argument("--given", help="rollout: true or moved, when both were recorded; record-fake: which plan to write")
    ap.add_argument("--condition", help="rollout: A or B, when both were recorded")
    ap.add_argument("--task", help="e.g. TurnOffStove (list-demos: only this task)")
    ap.add_argument("--episode", type=int, help="episode number in the bundle (default: the config's)")
    ap.add_argument("--split", help="pretrain or target (default: the config's)")
    ap.add_argument("--labels", action="store_true", help="demo: draw and explain the interaction labels")
    ap.add_argument("--strip", action="store_true", help="shot: close-ups before / at / after the touch instead")
    ap.add_argument("--out", type=Path, help="shot / check-*: output file (png or json); rollout: .mp4 or .png, no "
                    "window; record-fake: the folder to write into")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return ap


def open_task(config: dict, args, offscreen: bool):
    """(env, ds, episode number, split, spec) for the chosen task, scene rebuilt for the episode."""
    if not args.task or args.task not in config["tasks"]:
        raise SystemExit(f"--task is one of {', '.join(config['tasks'])}")
    split = args.split or config["split"]
    ep = config["episode"] if args.episode is None else args.episode
    ds = rc.dataset_dir(demo.resolve_root(config), args.task, split)
    env = rc.make_env(ds, offscreen=offscreen)
    return env, ds, ep, split, config["tasks"][args.task]


def labels_for(env, ds, ep: int, split: str, task: str, spec: dict, config: dict):
    cache = HOME / config["labels"]["cache"]
    return demo.episode_result(env, ds, spec, split, task, ep, cache)


def cmd_list(config: dict, args) -> None:
    rows = [r for r in demo.list_demos(demo.resolve_root(config)) if not args.task or r["task"] == args.task]
    if not rows:
        raise SystemExit(f"no demonstrations under {demo.resolve_root(config)}; run scripts/local/fetch_rc365_data.sh")
    print(f"{'split':9s}{'task':28s}{'episodes':>9s}  folder")
    for r in rows:
        print(f"{r['split']:9s}{r['task']:28s}{r['episodes']:9d}  {r['path']}")


def cmd_demo(config: dict, args) -> None:
    from affordance_vla.sim.live_view import LiveView

    env, ds, ep, split, spec = open_task(config, args, offscreen=False)
    episode = rc.load_episode(ds, ep, actions=False)
    rc.reset_to_episode(env, episode)
    demo.explain_task(args.task, episode, split, ep, args.labels)
    drawing = None
    if args.labels:
        print("[labels] computing from the replayed demonstration (first time only, then cached) ...", flush=True)
        result = labels_for(env, ds, ep, split, args.task, spec, config)
        drawing = draw.drawing_from_result(result, config["labels"]["window"])
        if drawing is None:
            print("  no touch of a handle, knob or object found in this episode; replaying without labels")
        rc.reset_to_episode(env, episode)
    view = LiveView(float(config["viewer"]["realtime"]))
    finished = demo.replay(env, episode, drawing, view, args.labels)
    print(f"[end] {len(episode['states'])} states replayed; success check on the last state: {demo.success_text(env)}")
    if finished and config["viewer"]["hold"] and view.is_open:
        view.hold(*(() if drawing is None else (drawing.markers, drawing.lines)))
    view.close()


def cmd_shot(config: dict, args) -> None:
    from affordance_vla.sim import rc365_shot as shot

    env, ds, ep, split, spec = open_task(config, args, offscreen=True)
    episode = rc.load_episode(ds, ep, actions=False)
    rc.reset_to_episode(env, episode)
    result = labels_for(env, ds, ep, split, args.task, spec, config)
    drawing = draw.drawing_from_result(result, config["labels"]["window"])
    if drawing is None:
        raise SystemExit("no touch found in this episode: nothing to draw")
    import cv2

    lang = episode["ep_meta"].get("lang", "")
    title = f"{args.task} ep {ep} ({split}): \"{lang}\" - labels are simulator truth (ORACLE)"
    picture = config["picture"]
    image = (shot.strip(env, episode, drawing, picture, tuple(picture["strip_offsets"]), title) if args.strip
             else shot.touch_still(env, episode, drawing, picture, title))
    out = args.out or HOME / "runs/rc365_demo" / f"{args.task}_{ep}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image[..., ::-1])
    print(f"[shot] {out} ({image.shape[1]}x{image.shape[0]}); contact at step {drawing.step}")
    for stage in ("approach", "contact", "motion"):
        print(f"  {stage}: {drawing.notes[stage]}")


def cmd_check_labels(config: dict, args) -> None:
    from affordance_vla.sim.rc365_check import compare_events

    env, ds, ep, split, spec = open_task(config, args, offscreen=False)
    mine = labels_for(env, ds, ep, split, args.task, spec, config)
    ref = HOME / config["labels"]["server_reference"] / "episodes" / f"{split}_{args.task}_{ep:04d}.json"
    if not ref.is_file():
        raise SystemExit(f"no server record {ref} (pull it from $W/runs/rc365_labels/extract_v1/episodes/)")
    report = {"task": args.task, "split": split, "episode": ep, **compare_events(mine, json.loads(ref.read_text()))}
    print(json.dumps(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


def cmd_check_render(config: dict, args) -> None:
    from affordance_vla.sim.rc365_check import render_psnr

    env, ds, ep, split, _ = open_task(config, args, offscreen=True)
    episode = rc.load_episode(ds, ep, actions=False)
    rc.reset_to_episode(env, episode)
    c = config["check"]
    report = {"task": args.task, "split": split, "episode": ep,
              **render_psnr(env, ds, ep, episode, c["frames"], int(c["size"]), c["cameras"])}
    print(json.dumps(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


def cmd_list_rollouts(config: dict, args) -> None:
    from affordance_vla.sim import rc365_rollout as ro

    if not args.path:
        raise SystemExit("list needs the evaluation run: bash scripts/local/rc365.sh list runs/robocasa365_eval/<run>")
    rollouts = ro.find_rollouts(args.path)
    if not rollouts:
        raise SystemExit(f"no recorded rollouts under {args.path} (an evaluation with record_states writes "
                         "<run>/states/)")
    print(ro.table(rollouts))


def cmd_rollout(config: dict, args) -> None:
    from affordance_vla.sim import rc365_rollout as ro
    from affordance_vla.sim import rc365_rollout_render as render

    if not (args.path and args.task and args.episode is not None):
        raise SystemExit("rollout needs <evaluation run> --task T --episode k (see `list`)")
    rollout = ro.select(ro.find_rollouts(args.path), args.task, args.episode, args.given, args.condition)
    episode = ro.load_states(rollout)
    splits = (config["split"], "target" if config["split"] == "pretrain" else "pretrain")
    env = render.open_env(demo.resolve_root(config), args.task, splits, offscreen=args.out is not None)
    print(f"[rollout] {rollout.run}: {rollout.name} ({rollout.plan_kind} plan, {len(episode['states'])} states)")
    print(f"[legend] {rdraw.LEGEND}")
    if args.out:
        cfg = config["rollout"]
        for line in render.render_offscreen(env, rollout, episode, args.out, config["picture"], int(cfg["size"]),
                                            int(cfg["every"])):
            print(line)
        for step, text in ro.narration(rollout, episode["actions"]):
            print(f"  step {step:4d}: {text}")
    else:
        from affordance_vla.sim.live_view import LiveView

        view = LiveView(float(config["viewer"]["realtime"]))
        render.play_window(env, rollout, episode, view, bool(config["viewer"]["hold"]))
    print("\n".join(ro.summary_lines(rollout)))


def cmd_check_frame(config: dict, args) -> None:
    from affordance_vla.sim import rc365_rollout as ro
    from affordance_vla.sim import rc365_rollout_check as check
    from affordance_vla.sim import rc365_rollout_render as render

    if not (args.path and args.task and args.episode is not None):
        raise SystemExit("check-frame needs <evaluation run> --task T --episode k (see `list`)")
    rollout = ro.select(ro.find_rollouts(args.path), args.task, args.episode, args.given or "true", args.condition)
    splits = (config["split"], "target" if config["split"] == "pretrain" else "pretrain")
    env = render.open_env(demo.resolve_root(config), args.task, splits, offscreen=False)
    report = check.check_frame(env, rollout, ro.load_states(rollout))
    print(json.dumps(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1))


def cmd_record_fake(config: dict, args) -> None:
    from affordance_vla.sim import rc365_rollout_fake as fake

    env, ds, ep, split, spec = open_task(config, args, offscreen=False)
    episode = rc.load_episode(ds, ep, actions=False)
    result = labels_for(env, ds, ep, split, args.task, spec, config)
    if not result["events"]:
        raise SystemExit("no touch found in this episode: nothing to plan")
    out = args.out or HOME / config["rollout"]["fake_dir"]
    for given in ([args.given] if args.given else ["true", "moved"]):
        cfg = config["rollout"]
        folder = fake.record_fake(env, ds, episode, ep, args.task, result, given, out, int(cfg["query_every"]),
                                  float(cfg["shift_m"]))
        print(f"[record-fake] {folder} (a FAKE: states and actions of the demonstration, no policy)")


def main() -> None:
    args = parser().parse_args()
    config = load_config(args.config, args.set)
    {"list-demos": cmd_list, "demo": cmd_demo, "shot": cmd_shot, "check-labels": cmd_check_labels,
     "check-render": cmd_check_render, "list": cmd_list_rollouts, "rollout": cmd_rollout,
     "check-frame": cmd_check_frame, "record-fake": cmd_record_fake}[args.command](config, args)


if __name__ == "__main__":
    main()
