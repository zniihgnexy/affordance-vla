"""Part of section 2 of the review of 30 Nov - 6 Dec 2026: AFFO-20's recorded rollouts played back on the Mac (AFFO-41).

The evaluation of AFFO-20 saved, for the first episodes of every cell, the simulator state of every step, the actions and the plan
given at each policy query (`$W/runs/robocasa365_eval/affo20_*_plan_{A,B}/states/`). They were pulled to the Mac (m13 in section 8) and
played offscreen with `rc365.sh rollout ... --out` (m16-m19); `rc365.sh check-frame` (m20) checked the base frame of the plans. The clips
are in report/media/weekly_2026_11_30/plan_obedience/mac/; the numbers in the table are lines of those commands' output, read from
report/media/weekly_2026_11_30/run_on_mac/results.json and frame_*.json when the notebook is built.
"""

import json
import re

CLIPS = "report/media/weekly_2026_11_30/plan_obedience/mac"
RESULTS = "report/media/weekly_2026_11_30/run_on_mac/results.json"
PAIRS = (  # task, run command ids of the true and the moved clip, what to look at
    ("OpenDrawer", "m16", "m17"),
    ("PickPlaceCounterToStove", "m18", "m19"),
)

MEASUREMENT_NOTE = r"""
> **Read the findings of this section with a caveat (VLA Lead's acceptance note of 7 Dec on AFFO-20, and AFFO-42).**
> "Moving the plan did not move the action" may be partly caused by the measurement; the share is unknown. Three reasons:
> 1. **Denominator.** Episodes without a first event were dropped from the reach rate's denominator. In the part tasks a first event counts only when a finger touches any handle or knob, so a gripper that follows a moved plan into empty space is not scored.
> 2. **Plan source.** The plan handed to the policy at evaluation uses task-average approach and closing directions and a category-mean contact offset; training used each demonstration's own values.
> 3. **Target jumps.** In the part tasks the nearest handle is chosen again at every query before the event, so the plan can jump from one handle to another.
>
> The recomputation on all episodes (AFFO-42, Q1) has not been run; it waits for the project lead's decision. Until then "the action does not follow the plan in the kitchen" is **open**, not shown.
"""

COMMANDS_MD = r"""
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH      # repository root, the Mac's one environment
# the recorded rollouts (all small); `bash scripts/local/fetch_results.sh` pulls them with everything else, but the whole fetch is 1.8 GB (> 1 GB: needs the project lead's word)
rsync -a -e 'ssh -o BatchMode=yes' --exclude videos --exclude client_logs --exclude server.log \
    'estar:/mnt/nas/xinyizheng/affordance_vla/runs/robocasa365_eval/affo20_R*_plan_*' runs/robocasa365_eval/
bash scripts/local/rc365.sh list runs/robocasa365_eval/affo20_R2_plan_A                                  # which rollouts can be played
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/affo20_R2_plan_A --task OpenDrawer --episode 0 \
    --given moved --out runs/rc365_demo/R2_OpenDrawer_moved.mp4                                          # offscreen clip (no --out: a window, for a person)
bash scripts/local/rc365.sh check-frame runs/robocasa365_eval/affo20_R2_plan_A --task OpenDrawer --episode 0   # the base-frame check
```
"""


def _rollout_row(result: dict) -> str:
    text = "\n".join(result["tail"])
    verdict = re.search(r"\[result\] (success|failure) after (\d+) steps", text)
    true_cm = re.search(r"to the true contact at the first event: ([\d.]+) cm", text)
    moved_cm = re.search(r"to the moved contact at the first event: ([\d.]+) cm", text)
    given = re.search(r"\[plan\] given: (\w+)", text).group(1)
    return (f"| {result['command'].split('--task ')[1].split()[0]} | {given} | {verdict.group(1)} after {verdict.group(2)} steps "
            f"| {true_cm.group(1)} cm | {moved_cm.group(1)} cm |")


def _frame_table(root) -> str:
    rows = []
    for path in sorted((root / CLIPS).glob("frame_*.json")):
        r = json.loads(path.read_text())
        cosine = f"{r['motion_cosine']:.2f}" if "motion_cosine" in r else "-"
        part = f"{r['contact_to_part_m'] * 100:.1f} cm" if "contact_to_part_m" in r else "-"
        rows.append(f"| {r['rollout']} | {r['queries_with_plan']} | {r['contact_error_m_max'] * 1000:.3f} mm | {part} | {cosine} |")
    return "\n".join(rows)


def plan_obedience_mac_cells(md, code, root) -> None:
    results = json.loads((root / RESULTS).read_text())
    md(r"""
### On the Mac: real rollouts of the evaluation, played offscreen

Same start, R2, condition A, the plan the policy was given drawn into the scene. Left of each clip: the robot's wide camera; right: a close-up of the plan's
contact. Green dot: the true contact; red dot: the contact of the moved plan the policy received (10 cm away); grey line: the offset; orange arrow: approach;
blue: closing line; green arrow: where the part moves. **Real:** the recorded simulator states and actions of the evaluation. **ORACLE:** the plan.
No model runs on the Mac. Each pair is the same start state with the true plan (left) and the moved plan (right).
""")
    for task, true_id, moved_id in PAIRS:
        md(f"*{task}, episode 0: true plan, then moved plan*")
        code(f'display(Video(ROOT / "{CLIPS}/R2_{task}_ep0_true.mp4", width=640))')
        code(f'display(Video(ROOT / "{CLIPS}/R2_{task}_ep0_moved.mp4", width=640))')
    rows = "\n".join(_rollout_row(results[key]) for _, t, m in PAIRS for key in (t, m))
    md(f"""
| Task (episode 0) | Plan given | Outcome | Gripper to the true contact at the first event | to the moved contact |
|---|---|---|---|---|
{rows}

*What the pairs show.* With the true plan the gripper closes within 1.5 cm of the contact and the task succeeds (OpenDrawer, PickPlaceCounterToStove). With the plan moved
10 cm the first event is 5 to 6 cm from both contacts, neither close, and the task fails: the gripper was neither led to the moved contact nor did it return to the true one.
*Inference:* the moved plan disturbs the policy more than it steers it; this agrees with the section's record but, as the note above says, the reach rates behind it are not yet recomputed.
Two pairs of one cell (one seed, one start state each) are demonstrations of the viewer and of the behaviour, not statistics.
""")
    md(f"""
**The two checks AFFO-25 left open, made on real rollouts** (`rc365.sh check-frame`, m20 in section 8; 6 true-plan rollouts of R2 condition A):

- **Layout of the plan vector:** `PLAN_SLICES` in `affordance_vla/sim/rc365_rollout_draw.py` and `SLICES` in AFFO-20's `affordance_vla/plan/rc365_plan.py` are identical (reach_far 0:3, reach_near 3:6, approach 6:9, closing 9:12, motion 12:15, turn 15:18, kind 18:21).
- **Base frame:** the plan's frame has the base body's *rotation* but its *origin is the arm mount*, 0.700 m above the origin of the body `mobilebase0_base` (the viewer rotates only directions, and takes points from the recorded world contact, so nothing was drawn wrong). With that origin, `R @ contact + origin` reproduces the recorded world contact at every query to the precision below. The viewer's base rotation is therefore the plan's.

| Rollout | Queries with a plan | Largest error of `R @ contact + origin` vs recorded world contact | Contact to the touched part | Cosine: plan motion vs part displacement |
|---|---|---|---|---|
{_frame_table(root)}

The motion direction agrees exactly for the drawer (cosine 1.00, two episodes); for the cabinet door it is 0.75 (*inference:* the door swings, so its displacement over the episode is not the tangent at the contact). In the faucet and knob rollouts the touched part is 29 cm and 26 cm
from the plan's contact: the gripper touched a different handle or knob than the plan named, which is the target-jump and measurement issue of the note above, not a frame error.
""")
    md(COMMANDS_MD)
