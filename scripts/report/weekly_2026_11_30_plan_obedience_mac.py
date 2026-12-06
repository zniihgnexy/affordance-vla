"""Part of section 2 of the review of 30 Nov - 6 Dec 2026: AFFO-20's recorded rollouts played back on the Mac (AFFO-41).

The evaluation of AFFO-20 saved, for the first episodes of every cell, the simulator state of every step, the actions and the
plan given at each policy query (`$W/runs/robocasa365_eval/affo20_*_plan_{A,B}/states/`). `scripts/local/fetch_results.sh` pulls them
to the Mac and `scripts/local/rc365.sh rollout ... --out clip.mp4` plays them offscreen. The clips are written to
report/media/weekly_2026_11_30/plan_obedience/mac/ by scripts/report/render_mac_rollouts_2026_11_30.py. If that folder holds no clips
(the server could not be reached), the section says so and shows nothing in their place.
"""

CLIPS = "report/media/weekly_2026_11_30/plan_obedience/mac"
NOTES = f"{CLIPS}/checks.md"  # what was found when the two checks of AFFO-25 were made on the real rollouts


COMMANDS_MD = r"""
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH      # repository root, the Mac's one environment
bash scripts/local/fetch_results.sh                                # the server's small results incl. AFFO-20's recorded states into runs/
bash scripts/local/rc365.sh list runs/robocasa365_eval/affo20_R2_plan_A                                  # which rollouts can be played
bash scripts/local/rc365.sh rollout runs/robocasa365_eval/affo20_R2_plan_A --task OpenDrawer --episode 0 \
    --given moved --out runs/rc365_demo/R2_OpenDrawer_moved.mp4                                          # offscreen clip (a window without --out: for a person)
```
"""


def plan_obedience_mac_cells(md, code, root) -> None:
    clips = sorted((root / CLIPS).glob("*.mp4")) if (root / CLIPS).is_dir() else []
    md(r"""
### On the Mac: the real rollouts of the evaluation, played offscreen

The same start, the plan the policy was given drawn into the scene (green dot: the true contact; red dot: the contact of the moved
plan the policy received; grey: the offset; orange arrow: approach; blue: closing line; green arrow: where the part moves). **Real:**
the recorded simulator states and actions of the evaluation; **ORACLE:** the plan. No model runs on the Mac.
""")
    if not clips:
        md(r"""
**Not played in this review.** The server could not be reached on 6 Dec 2026 (ssh to the A6000 server timed out on every attempt over several hours,
the host answers ping but not the ssh port), so the recorded `states/` of AFFO-20 could not be pulled to the Mac, and no real
rollout was played here. Until they are pulled, the viewer is shown on a **FAKE** rollout (a demonstration's own states, marked fake: it tests the
viewer, not a policy), and the two checks AFFO-25 left open for the real rollouts are only half done:

- **Layout of the plan vector:** checked in the code, not on a rollout: `PLAN_SLICES` in `affordance_vla/sim/rc365_rollout_draw.py` and `SLICES` in AFFO-20's
  `affordance_vla/plan/rc365_plan.py` are identical (reach_far 0:3, reach_near 3:6, approach 6:9, closing 9:12, motion 12:15, turn 15:18, kind 18:21).
- **Base coordinate frame:** not checked; it needs a real rollout (the drawn contact must sit on the handle for the true plan).
""")
        code('display(Video(ROOT / "report/media/weekly_2026_11_30/mac_sim/rollout_fake_OpenDrawer_moved.mp4", width=640))')
        md(COMMANDS_MD)
        return
    for clip in clips:
        md(f"*{clip.stem.replace('_', ' ')}*")
        code(f'display(Video(ROOT / "{CLIPS}/{clip.name}", width=640))')
    notes = root / NOTES
    md(notes.read_text() if notes.exists() else "*(checks not written)*")
    md(COMMANDS_MD)
