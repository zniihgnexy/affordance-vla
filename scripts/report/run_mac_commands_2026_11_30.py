"""Run every Mac command of the review of 30 Nov - 6 Dec 2026 (offscreen, CPU, no window) and record what happened.

    python scripts/report/run_mac_commands_2026_11_30.py                 # all commands, in order
    python scripts/report/run_mac_commands_2026_11_30.py --only m3 m7    # some of them (results of the others are kept)
    python scripts/report/run_mac_commands_2026_11_30.py --list

From the repository root, with `PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH`. Results (command, exit code, seconds,
the last lines of the output) go to report/media/weekly_2026_11_30/run_on_mac/results.json, which the notebook's last section
reads. The commands that need the server (m11-m13) fail when it cannot be reached; that is recorded as it happened.
Window versions of these commands are NOT run here (an agent does not open windows); the notebook lists them for a person.
"""

# ruff: noqa: E501  (the command table is data, one command per line)
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weekly_2026_11_30_run_on_mac import NOISE  # noqa: E402

OUT = ROOT / "report/media/weekly_2026_11_30/run_on_mac"
RESULTS = OUT / "results.json"
TAIL_LINES = 6
SERVER_RUN = "runs/robocasa365_eval/affo20_R2_plan_A"  # AFFO-20's recorded states, fetched by m12

# id, section of the notebook, one-line meaning, command (repository root), timeout in seconds
COMMANDS = (
    ("m1", "6", "what demonstrations are on the Mac", "bash scripts/local/rc365.sh list-demos", 120),
    ("m2", "6", "a still: demonstration + interaction label (knob)",
     f"bash scripts/local/rc365.sh shot --task TurnOffStove --episode 0 --out {OUT.relative_to(ROOT)}/shot_TurnOffStove_0.png", 300),
    ("m3", "6", "close-ups before / at / after the touch (drawer)",
     f"bash scripts/local/rc365.sh shot --task OpenDrawer --episode 0 --strip --out {OUT.relative_to(ROOT)}/strip_OpenDrawer_0.png", 300),
    ("m4", "6", "Mac labels against the server's labels", "bash scripts/local/rc365.sh check-labels --task TurnOffStove --episode 0", 300),
    ("m5", "6", "rendered state against the recorded video", "bash scripts/local/rc365.sh check-render --task TurnOffStove --episode 0", 600),
    ("m6", "6", "which rollouts can be played (the FAKE one)", "bash scripts/local/rc365.sh list runs/rc365_rollout_fake", 120),
    ("m7", "6", "play a FAKE rollout into an mp4, no window",
     f"bash scripts/local/rc365.sh rollout runs/rc365_rollout_fake --task OpenDrawer --episode 0 --given moved --out {OUT.relative_to(ROOT)}/rollout_fake.mp4", 600),
    ("m8", "5", "closed loop on the desk, plan contact exact",
     "python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.0 --episodes 4", 900),
    ("m9", "5", "closed loop on the desk, plan contact 4 cm off",
     "python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.04 --episodes 4", 900),
    ("m10", "5", "the 96-episode success against shift curve", "python scripts/local/closed_loop.py libero-curve", 1800),
    ("m11", "all", "are Mac, GitHub and server on the same main?", "bash scripts/local/sync_status.sh", 300),
    ("m12", "2", "pull the server's small results (AFFO-20 states)", "bash scripts/local/fetch_results.sh", 1800),
    ("m13", "2", "which AFFO-20 rollouts can be played", f"bash scripts/local/rc365.sh list {SERVER_RUN}", 120),
    ("m14", "3", "the interaction sphere drawn on a replayed drawer demonstration, against the server's picture",
     "bash -c 'source envs/local/rc365_env.sh; export W=$RC365_MAIN PYTHONPATH=\"$RC365_PYTHONPATH:$PWD\"; "
     "\"$RC365_PYTHON\" scripts/data/rc365_interaction_overlay.py --task OpenDrawer --split pretrain --episode 0 --mode stills "
     f"--out {OUT.relative_to(ROOT)}/sphere' && python scripts/report/compare_stills.py {OUT.relative_to(ROOT)}/sphere/pretrain_OpenDrawer_0000_0_r10_stills.png "
     "report/media/weekly_2026_11_30/interaction_sphere/demo/pretrain_OpenDrawer_0000_0_r10_stills.png", 600),
)


def run_one(command: str, timeout: int) -> dict:
    env_path = "/opt/anaconda3/envs/affordance-vla-sim/bin"
    started = time.time()
    try:
        done = subprocess.run(
            ["bash", "-c", f"export PATH={env_path}:$PATH; {command}"], cwd=ROOT, capture_output=True, text=True, timeout=timeout
        )
        code, text = done.returncode, done.stdout + done.stderr
    except subprocess.TimeoutExpired as err:
        code, text = -1, f"timed out after {timeout} s\n{(err.stdout or b'').decode(errors='replace')[-800:]}"
    lines = [ln for ln in text.splitlines() if ln.strip() and not any(n in ln for n in NOISE)]
    return {"exit_code": code, "seconds": round(time.time() - started, 1), "tail": [ln[:300] for ln in lines[-TAIL_LINES:]]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="ids to run (default: all)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for cid, section, meaning, command, _ in COMMANDS:
            print(f"{cid:4} sec {section:3} {meaning}\n       {command}")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    for cid, section, meaning, command, timeout in COMMANDS:
        if args.only and cid not in args.only:
            continue
        print(f"[{cid}] {command}", flush=True)
        outcome = run_one(command, timeout)
        results[cid] = {"section": section, "meaning": meaning, "command": command, **outcome,
                        "ran_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        print(f"    exit {outcome['exit_code']} in {outcome['seconds']} s", flush=True)
        RESULTS.write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
