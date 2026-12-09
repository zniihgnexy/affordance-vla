"""Draws the R1 pages of S4-1 from the run folder (instance pages, counterfactual pages) and the numbers behind them.

Called by `scripts/affordance/s4_1_review_figures.py --stage pages`. Reads the run folder on the NAS (labels of the
target split, counterfactual samples, `review/selection.json`); writes PNGs and `numbers.json` into `media`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.affordance import category as cat
from affordance_vla.sim import rc365_cf as simcf
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.viz import category_cf_pages as cfp
from affordance_vla.viz import category_pages as pages

KIND = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}
CHECK = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}


def commit_of(out: Path | None = None) -> str:
    """The commit of the code that draws the page, marked when the working tree has uncommitted code changes. The
    commits of the data generation are in the run folder's `run_record.json`."""
    import subprocess

    repo = Path(__file__).resolve().parents[2]

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()

    dirty = git("status", "--porcelain", "--", "affordance_vla", "scripts", "configs", "tests")
    return (git("rev-parse", "--short=9", "HEAD") or "?") + (" + uncommitted code changes" if dirty else "")


def label_numbers(ev: dict) -> dict:
    """Label against the demonstrated truth of one demonstration: contact distance (cm), closing and approach (deg)."""
    return {
        "contact_cm": 100 * float(np.linalg.norm(ev["body_point_base"] - ev["demo_contact_base"])),
        "closing_deg": pages.angle_deg(ev["closing"], ev["demo_closing_base"]),
        "approach_deg": pages.angle_deg(ev["approach"], ev["demo_approach_base"], line=False),
    }


def instance_pages(cfg: dict, out: Path, media: Path) -> list[dict]:
    sel = json.loads((out / "labels_target/selection.json").read_text())
    rows = []
    for key, entry in sel.items():
        task, asset = key.split("/", 1)
        short = asset.split("/")[-1]
        model = cat.load_model(out / "model" / f"{KIND[task]}.npz")
        check = json.loads((out / f"transfer/{KIND[task]}_target_check.json").read_text())["per_instance"].get(short)
        demos = []
        for ep in entry["drawn"]:
            root = out / "labels_target" / task / f"episode_{ep:06d}"
            if (root / "category_event.npz").exists():
                demos.append({"ep": ep, "event": pages.load_event(root), "frame": pages.load_frame(root, "far")})
        if not demos:
            rows.append({"task": task, "instance": asset, "demos": len(entry["episodes"]), "drawn": [], "page": None})
            continue
        nums = [label_numbers(d["event"]) for d in demos]
        shape = json.loads(str(demos[0]["event"]["shape"]))
        verdict = (
            "no per-instance row in the transfer check"
            if check is None
            else ("PASS" if check["passed"] else "FAIL: misses " + ", ".join(check["missed"]))
        )
        numbers = {
            "transfer check (AFFO-15 line: landing >= 0.80, closing axis median <= 20 deg)": (
                "n/a"
                if check is None
                else f"landing {check['landing']:.3f}, axis {check['axis_deg']:.1f} deg, grasps {check['grasps']} -> {verdict}"  # noqa: E501
            ),
            "label vs demonstrated truth (drawn demos)": ", ".join(
                f"ep{d['ep']}: {n['contact_cm']:.1f} cm / {n['closing_deg']:.0f} / {n['approach_deg']:.0f} deg"
                for d, n in zip(demos, nums)
            ),
            "shape (cm)": f"height {100 * shape['height_m']:.1f}, length {100 * shape['length_m']:.1f}, width {100 * shape['width_m']:.1f}, handle reach {100 * shape['handle_reach_m']:.1f}",  # noqa: E501
            "demonstrations of this instance in the bundle": f"{len(entry['episodes'])}, drawn: {entry['drawn']}",
        }
        head = [
            f"task {task} | condition: held-out instance (target split) | instance {asset} | group category:{KIND[task]} | seed {cfg['seed']} | commit {commit_of(out)} | transfer: {verdict}",  # noqa: E501
            "Figure annotations in English; 3D in the robot base frame, cm and degrees. Red = category label, green = demonstrated truth, yellow = filled from truth.",  # noqa: E501
        ]
        png = pages.instance_page(media / f"instance_{task}_{short}.jpg", asset, head, model.field, demos, numbers)
        rows.append(
            {
                "task": task,
                "instance": asset,
                "demos": len(entry["episodes"]),
                "drawn": entry["drawn"],
                "page": png.name,
                "transfer": check,
                "shape": shape,
                "label": {
                    "contact_cm": float(np.median([n["contact_cm"] for n in nums])),
                    "closing_deg": float(np.median([n["closing_deg"] for n in nums])),
                },
            }
        )
    return rows


def original(cfg: dict, work: Path, out: Path, task: str, ep: int) -> dict:
    """The source demonstration of a counterfactual: video, base-frame gripper path, gripper command, record, event."""
    ds = rc.dataset_dir(work / cfg["data_root"], task, "pretrain")
    df = pd.read_parquet(ds / f"data/chunk-000/episode_{ep:06d}.parquet", columns=["observation.state", "action"])
    state, act = np.stack(df["observation.state"].values), np.stack(df["action"].values)
    result = json.loads((work / cfg["extract"] / f"episodes/pretrain_{task}_{ep:04d}.json").read_text())
    ev = int(simcf.pick_event(result, task)["step"])
    close = simcf.closing_step(np.concatenate([act[:, 11:12]] * 7, axis=1), ev)
    root = out / "labels" / task / f"episode_{ep:06d}"
    return {
        "video": ds / f"videos/chunk-000/observation.images.robot0_agentview_left/episode_{ep:06d}.mp4",
        "rel": state[:, 7:10],
        "grip": act[:, 11],
        "close": close,
        "event": pages.load_event(root),
        "record": cfp.load_record(root / "far/truth.json"),
    }


def sample_type(row: dict) -> str:
    """The type of a counterfactual in words: (a) another instance of the category in the same scene, (b) another
    grasp on the same instance."""
    if str(row["family"]).startswith("swap_"):
        return f"(a) another instance of the same category, {row['instance']}"
    return "(b) another grasp on the same handle"


def cf_success_page(cfg, work, out, media, sid: str) -> dict:
    row = next(r for r in _rows(out) if r["sample"] == sid)
    sdir = out / "counterfactual/samples" / row["task"] / sid
    orig = original(cfg, work, out, row["task"], row["source_episode"])
    z = np.load(sdir / "sample.npz")
    n, close = len(z["actions"]), int(row["close_exec"])
    key = cfp.keyframe_steps(close, n)
    key_o = cfp.keyframe_steps(orig["close"], len(orig["rel"]))
    ev_cf = pages.load_event(sdir / "labels_moved")
    rows = cfp.record_rows(orig["record"], cfp.load_record(sdir / "labels_moved/far/truth.json"), orig["event"], ev_cf)
    verdict = [
        f"KEPT: environment success at step {row['success_step']}, exact replay (max state deviation {row['replay_state_dev']:.1e}), holds before the grasp: {row['holds']}",  # noqa: E501
        f"variant {row['family']} = {row['value']:+g}; grasp side: {row['source_side']} -> {row['side']}; instruction changed: {row['changed']}",  # noqa: E501
        f"instruction: {row['instruction']}",
        f"arrival error at the grasp: {100 * row['arrival_err'][0]:.1f} cm, {np.degrees(row['arrival_err'][1]):.1f} deg; gripper opened at the same steps as the source, shifted by the holds",  # noqa: E501
        f"replay: python scripts/affordance/s4_1_replay_counterfactual.py --config configs/affordance/s4_1_category.yaml --sample {sid}",  # noqa: E501
    ]
    head = [
        sid,
        f"task {row['task']} | sample type: {sample_type(row)} ({row['family']}) | source demo pretrain ep {row['source_episode']} | seed {row['seed']} | commit {commit_of(out)} | result: kept",  # noqa: E501
        "Left camera. Grey = original demonstration, orange = counterfactual (gripper path), red = category label.",
    ]
    png = cfp.cf_page(
        media / f"cf_{sid}.jpg",
        head,
        cfp.read_frames(orig["video"], key_o),
        cfp.read_frames(sdir / "video_robot0_agentview_left.mp4", key),
        rows,
        orig["rel"],
        z["state"][:, 7:10],
        orig["close"],
        close,
        orig["grip"],
        z["actions"][:, 6],
        verdict,
        True,
    )
    return {"sample": sid, "page": png.name, "kept": True}


def cf_failed_page(cfg, work, out, media, sid: str) -> dict:
    row = next(r for r in _rows(out) if r["sample"] == sid)
    f = np.load(out / "counterfactual/review/failed_frames" / f"{sid}.npz")
    orig = original(cfg, work, out, row["task"], row["source_episode"])
    key_o = cfp.keyframe_steps(orig["close"], len(orig["rel"]))
    arr = row["arrival_err"]
    reached = row["hold_converged"]
    reason = (
        "the gripper did not reach the new grasp pose (hold ended unconverged): record fine, motion did not follow"
        if not reached
        else "the gripper reached the new grasp pose, the task failed after contact (the grasp did not hold or the carry failed)"  # noqa: E501
    )
    rows = [
        (["attempted change", "-", f"{row['family']} = {row['value']:+g}", "", "deg / m", "object", "variant"], None),
        (
            [
                "arrival error",
                "-",
                f"{100 * arr[0]:.1f} cm, {np.degrees(arr[1]):.1f} deg",
                "",
                "",
                "world",
                "executed path (sim)",
            ],
            pages.FILLED,
        ),
    ]
    verdict = [
        f"FAILED (not kept): environment check false at the end; holds {row['holds']}, hold converged: {reached}",
        f"cause: {reason}",
        f"variant {row['family']} = {row['value']:+g}; grasp side: {row['source_side']} -> {row['side']}",
        "No category record is written for a failed attempt; the actions are in counterfactual/failed/ (replayed for these frames).",  # noqa: E501
    ]
    head = [
        sid + " (failed attempt)",
        f"task {row['task']} | sample type: {sample_type(row)} ({row['family']}) | source demo pretrain ep {row['source_episode']} | seed {row['seed']} | commit {commit_of(out)} | result: failed",  # noqa: E501
        "Left camera. Grey = original demonstration, orange = the attempt (gripper path).",
    ]
    keys = [int(k) for k in f["keys"]]
    png = cfp.cf_page(
        media / f"cf_fail_{sid}.jpg",
        head,
        cfp.read_frames(orig["video"], key_o),
        list(f["frames"]),
        rows,
        orig["rel"],
        f["state"][:, 7:10],
        orig["close"],
        keys[1],
        orig["grip"],
        f["actions"][:, 6],
        verdict,
        False,
    )
    return {"sample": sid, "page": png.name, "kept": False}


def _rows(out: Path) -> list[dict]:
    return [r for p in sorted((out / "counterfactual/attempts").glob("*/*.json")) for r in json.loads(p.read_text())]


def thumbnail_sheet(out: Path, media: Path, drawn: set[str]) -> Path:
    """Every kept sample (frame 40 steps after the closing command, left camera) on one sheet; drawn ones are marked."""
    import matplotlib.pyplot as plt

    rows = [r for r in _rows(out) if r.get("kept")]
    cols = 12
    n_rows = -(-len(rows) // cols)
    fig, axs = plt.subplots(n_rows, cols, figsize=(2.0 * cols, 2.3 * n_rows), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, r in zip(axs.ravel(), rows):
        sdir = out / "counterfactual/samples" / r["task"] / r["sample"]
        frame = cfp.read_frames(sdir / "video_robot0_agentview_left.mp4", [int(r["close_exec"]) + 40])[0]
        ax.imshow(frame)
        mark = "DRAWN" if r["sample"] in drawn else "not drawn"
        colour = "#1f7a4f" if mark == "DRAWN" else "#555"
        ax.set_title(
            f"{r['sample'].replace('cf_', '').replace('CoffeeSetupMug', 'Mug').replace('OpenDrawer', 'Drw')}\n{mark}",
            fontsize=5,
            color=colour,
        )
    fig.suptitle("All kept counterfactual samples (left camera, 40 steps after the closing command)", fontsize=11)
    fig.tight_layout()
    path = media / "thumbnails_kept.jpg"
    fig.savefig(path, dpi=80, pil_kwargs={"quality": 70})
    plt.close(fig)
    return path


def draw_pages(cfg: dict, work: Path, out: Path, media: Path) -> None:
    import matplotlib.pyplot as plt

    from affordance_vla.viz import category_scene_pages as sp

    plt.rcParams["savefig.pil_kwargs"] = {"quality": 80}  # every page is a JPEG (round 2: media size)
    media.mkdir(parents=True, exist_ok=True)
    review = out / "counterfactual/review"
    sel = json.loads((review / "selection.json").read_text())
    numbers: dict = {"instances": instance_pages(cfg, out, media), "cf_pages": []}
    numbers["s40_scenes"] = sp.scene_pages(cfg, out, media, commit_of(out))
    for cell, item in sel["cells"].items():
        for sid in item["kept"]:
            numbers["cf_pages"].append({"cell": cell} | cf_success_page(cfg, work, out, media, sid))
        for sid in item["failed"]:
            numbers["cf_pages"].append({"cell": cell} | cf_failed_page(cfg, work, out, media, sid))
    summary = json.loads((out / "counterfactual/summary.json").read_text())
    cfp.generation_table_figure(summary, media / "generation_table.jpg")
    drawn = {sid for item in sel["cells"].values() for sid in item["kept"] + item["failed"]}
    thumbnail_sheet(out, media, drawn)
    numbers |= {"summary": summary, "selection": sel}
    for name in ("coverage.json", "coverage_target.json", "truth_check.json", "run_record.json"):
        if (out / name).exists():
            numbers[name[:-5]] = json.loads((out / name).read_text())
    for name in ("s4_0_variants.json", "mug_handle_target_check.json", "drawer_handle_target_check.json"):
        if (out / "transfer" / name).exists():
            numbers["transfer_" + name[:-5]] = json.loads((out / "transfer" / name).read_text())
    (media / "numbers.json").write_text(json.dumps(numbers, indent=1, default=float))
