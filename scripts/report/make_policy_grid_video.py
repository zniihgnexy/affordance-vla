"""Grid video of recorded policy episodes: per task one success and one failure, labelled, played at 2x speed.

Runs where the evaluation's videos are (the server; needs ffmpeg). Reads <eval-dir>/episodes.jsonl and
<eval-dir>/videos/<Task>_<condition>_<index>.mp4 (written by scripts/rc365/run_eval_base_gpu.sh for the first
episodes of each task and condition). A task without a recorded success shows two failures, one without a failure
two successes.
    python scripts/report/make_policy_grid_video.py --eval-dir $W/runs/robocasa365_eval/affo16_eval_base_48000 \
        --out /tmp/base_policy_grid.mp4
Writes the mp4, a still (<out>_still.jpg) and the chosen episodes (<out>.json).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CELL, BAR, COLS, CONTROL_HZ, VIDEO_FPS = 256, 26, 4, 20, 10
TASKS = ["OpenDrawer", "OpenCabinet", "TurnOnSinkFaucet", "TurnOffStove",
         "CoffeeSetupMug", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceSinkToCounter"]


def choose(records: dict, videos: Path, skip: set[str]) -> list[tuple[str, str, int]]:
    """Per task (success, failure) among the recorded episodes, conditions in the order A, C, B."""
    cells = []
    for task in TASKS:
        have = [(task, c, i) for c in "ACB" for i in range(10)
                if (videos / f"{task}_{c}_{i:03d}.mp4").exists() and f"{task}_{c}_{i:03d}" not in skip]
        wins = [k for k in have if records[k]["success"]]
        losses = [k for k in have if not records[k]["success"]]
        pair = (wins[:1] + losses[:1]) if wins and losses else (wins or losses)[:2]
        cells += pair
    return cells


def filter_chain(n: int, record: dict, seconds: float) -> str:
    task, ok = record["task"].replace("PickPlace", "PnP "), record["success"]
    outcome = f"OK {record['steps'] / CONTROL_HZ:.0f}s" if ok else "FAIL"
    text = f"{task}  {record['condition']}{record['index']}  {outcome}"
    colour = "0x2e9e44" if ok else "0xc8322d"
    return (f"[{n}:v]fps={VIDEO_FPS},scale={CELL}:{CELL},tpad=stop_mode=clone:stop_duration={seconds},"
            f"trim=duration={seconds},setpts=0.5*(PTS-STARTPTS),pad={CELL}:{CELL + BAR}:0:{BAR}:color=0x111111,"
            f"drawbox=x=0:y=0:w={CELL}:h={BAR}:color={colour}@0.9:t=fill,"
            f"drawtext=fontfile={FONT}:text='{text}':fontsize=12:fontcolor=white:x=6:y=7[v{n}]")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip", nargs="*", default=["PickPlaceCounterToStove_C_000"],
                    help="videos to leave out (default: the one whose second half is noise)")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.eval_dir / "episodes.jsonl")]
    records = {(r["task"], r["condition"], r["index"]): r for r in rows}
    cells = choose(records, a.eval_dir / "videos", set(a.skip))
    seconds = max(records[k]["steps"] for k in cells) / CONTROL_HZ  # longest chosen episode, real time
    args = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    for task, cond, idx in cells:
        args += ["-i", str(a.eval_dir / "videos" / f"{task}_{cond}_{idx:03d}.mp4")]
    chains = [filter_chain(n, records[k], seconds) for n, k in enumerate(cells)]
    layout = "|".join(f"{(k % COLS) * CELL}_{(k // COLS) * (CELL + BAR)}" for k in range(len(cells)))
    graph = ";".join(chains) + ";" + "".join(f"[v{k}]" for k in range(len(cells)))
    graph += f"xstack=inputs={len(cells)}:layout={layout},fps={2 * VIDEO_FPS}[out]"
    args += ["-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-preset", "slow", "-crf", "30",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)]
    subprocess.run(args, check=True)
    still = a.out.with_name(a.out.stem + "_still.jpg")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "12", "-i", str(a.out),
                    "-frames:v", "1", "-q:v", "4", str(still)], check=True)
    json.dump([list(k) for k in cells], open(a.out.with_suffix(".json"), "w"))
    print("wrote", a.out, still, len(cells), "episodes")


if __name__ == "__main__":
    main()
