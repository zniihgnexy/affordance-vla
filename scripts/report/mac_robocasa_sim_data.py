"""Reads what `scripts/local/rc365_report_media.sh` wrote and the cached labels, for the Mac RoboCasa365 appendix
notebook and the weekly section. Plain Python (+ numpy through the label code); no simulator needed."""

from __future__ import annotations

import json
from pathlib import Path

from affordance_vla.sim import rc365_label_draw as draw

TASKS = (
    "CoffeeSetupMug",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceSinkToCounter",
    "OpenDrawer",
    "OpenCabinet",
    "TurnOffStove",
    "TurnOnSinkFaucet",
)
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
LABEL_TASKS = ("CoffeeSetupMug", "OpenDrawer", "OpenCabinet", "TurnOffStove", "TurnOnSinkFaucet")


def load(media: Path, name: str):
    path = media / name
    if not path.is_file():
        raise SystemExit(f"missing {path}: run scripts/local/rc365_report_media.sh first")
    return json.loads(path.read_text())


def task_notes(cache: Path, task: str, episode: int = 0, split: str = "pretrain", window: str = "end") -> dict:
    """language, contact step and the three explanation sentences of one episode, from its cached label record."""
    result = json.loads((cache / f"{split}_{task}_{episode:04d}.json").read_text())
    drawing = draw.drawing_from_result(result, window)
    return {"lang": result.get("lang"), "step": None if drawing is None else drawing.step,
            "notes": {} if drawing is None else drawing.notes, "steps": result.get("steps")}


def psnr_table(media: Path) -> str:
    rows = ["| task | frames compared | left cam (dB) | right cam (dB) | wrist cam (dB) | mean (dB) | min (dB) |",
            "|---|---|---|---|---|---|---|"]
    for task in TASKS:
        r = load(media, f"render_{task}.json")
        cams = " | ".join(f"{r[c]:.1f}" for c in CAMERAS)
        rows.append(f"| {task} | {len(r['steps'])} | {cams} | {r['mean']:.1f} | {r['min']:.1f} |")
    return "\n".join(rows)


def label_table(media: Path) -> str:
    head = "| task | episode | same fields | largest diff. (not contact points) | contact points | differing fields |"
    rows = [head, "|---|---|---|---|---|---|"]
    for task in LABEL_TASKS:
        for ep in (0, 1, 2):
            r = load(media, f"labels_{task}_{ep}.json")
            rows.append(f"| {task} | {ep} | {'yes' if r['identical_structure'] else 'NO'} | {r['max_abs_diff']:.2e} | "
                        f"{1000 * r['contact_points_max_diff']:.2f} mm | {', '.join(r['differing']) or 'none'} |")
    return "\n".join(rows)


def footprint_table(media: Path) -> str:
    f = load(media, "footprint.json")
    total = f["assets"] + f["code_and_packages"] + f["demonstrations"]
    return "\n".join([
        "| what | GB on this Mac |", "|---|---|",
        "| conda env: none new; the project's one Mac env `affordance-vla-sim` is used as it is | 0 |",
        f"| RoboCasa assets (textures, fixtures, objects), zips deleted after unpacking | {f['assets']:.1f} |",
        f"| robosuite + RoboCasa code, 3 extra packages next to the env (`pydeps/`) | {f['code_and_packages']:.2f} |",
        f"| demonstrations (8 tasks, pretrain split) | {f['demonstrations']:.1f} |",
        f"| **total** | **{total:.1f}** (limit 30) |"])


def _count(lines: list[str], prefix: str) -> int:
    line = next((ln for ln in lines if ln.startswith(prefix)), ": ")
    return len(line.split(": ", 1)[1].split(", "))


def freeze_summary(path: Path) -> str:
    """The 'differs' lines of the sim env against the server's RoboCasa env, and the counts of the rest."""
    if not path.is_file():
        return "(freeze_vs_server.txt missing)"
    lines = path.read_text().splitlines()
    keep = [ln for ln in lines if ln.startswith(("identical", "differs"))]
    keep.append(f"only on the server: {_count(lines, 'server only')} packages (CUDA wheels, lerobot, datasets, ...); "
                f"only in the sim env: {_count(lines, 'mac only')} packages (LIBERO's, ...)")
    return "\n".join(keep)
