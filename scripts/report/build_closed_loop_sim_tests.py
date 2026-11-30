"""Build report/experiments/2026-11-30_closed_loop_sim_tests.ipynb (cells only; execute it, see below).

Usage from the repository root, in the Mac simulator env (affordance-vla-sim); no window opens, CPU only:
    python scripts/report/build_closed_loop_sim_tests.py report/experiments/2026-11-30_closed_loop_sim_tests.ipynb
    python -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-11-30_closed_loop_sim_tests.ipynb
Every simulation cell runs real closed-loop episodes (about 1 minute or less each) and writes its media to
report/media/weekly_2026_11_30/closed_loop/ (tracked). Needs scripts/local/fetch_sim_data.sh to have run.
The weekly-review section with the same results is scripts/report/weekly_2026_11_30_closed_loop.py (AFFO-22 assembles it).
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md("""
# Closed-loop simulator tests that run in the notebook (no replay, no window)
**VLA direction** · LIBERO-PRO Object-swap · 30 Nov 2026 · AFFO-34 · Mac, CPU, env `affordance-vla-sim`

- **What is new:** every cell below *runs* the simulator step by step: a controller reads the state, picks the action, the action is
  executed, repeat; the task's own goal check decides. Nothing is a recording. Frames are drawn offscreen by MuJoCo's own renderer, so
  no window opens and `mjpython` is not needed.
- **Real:** the simulator, the controller's motion, the goal check. **ORACLE:** the controller is not a policy. It goes to the contact
  points of the ORACLE plan (offsets measured on the demonstrations, read from simulator state), so it stands for "an action that obeys the plan".
- **Pipeline link:** the plan's contact point → the action. The question: is the contact point in the plan what decides whether the
  action succeeds? If a plan can only be 1-2 cm off before the grasp fails, the plan's contact has to be precise, and that is what the map
  head must deliver.
- RoboCasa365 (execute by the interaction labels) is the second half of this test and waits for AFFO-24 to reach `main` (section at the end).
""")

code("""
import json
import sys
import time
from pathlib import Path

from IPython.display import Image, Video, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
sys.path.insert(0, str(ROOT))
from affordance_vla.config import load_config
from affordance_vla.sim.closed_loop import write_video
from affordance_vla.sim.closed_loop_libero import prepare_libero, run_libero_grasp
from affordance_vla.sim.closed_loop_sweep import libero_grasp_sweep, shift_direction, success_table
from affordance_vla.sim.episode import make_env
from report import closed_loop_helpers as C

config = load_config(ROOT / "configs/sim/closed_loop.yaml")
prepare_libero(config)
SUITE = config["closed_loop"]["libero"]["suite"]
MEDIA = ROOT / "report/media/weekly_2026_11_30/closed_loop"
MEDIA.mkdir(parents=True, exist_ok=True)
""")

md("""
## 1. One closed-loop episode: grasp where the plan says, carry, place
Task 2 of `libero_object_swap` ("pick up the salad dressing and place it in the basket", the target swapped places with another
object), start state 0. The controller goes above the plan's grasp point, descends, closes, lifts, carries to the plan's release point,
opens and retreats; the loop ends when it has finished, then 30 idle steps let the object settle before the task's own goal check.
""")
code("""
t0 = time.time()
suite, task, env = make_env(SUITE, 2, int(config["scene"]["seed"]), cameras=False)
episode = run_libero_grasp(config, env, suite, 2, 0)
write_video(episode.frames, MEDIA / "plan_grasp_task2_ep0.mp4", fps=10, label="plan contact, shift 0 cm")
print(f"task goal: {'REACHED' if episode.success else 'not reached'} after {episode.steps} steps "
      f"(object in the gripper after the lift: {episode.extras['held']}); {time.time() - t0:.0f} s of wall time")
print("phases (first step):", ", ".join(f"{name} {step}" for name, step in episode.phases))
Video(str(MEDIA / "plan_grasp_task2_ep0.mp4"), embed=True, width=420)
""")
md("""
**What it shows:** with the plan's exact contact points the scripted action solves the task in about 120 steps (6 s of simulated time),
and the task's own check agrees. Over all ten tasks of the suite, 5 start states each, 9 tasks succeeded 5/5; task 9 (orange juice) is
carried but ends outside the basket in 0/5 (not diagnosed).
""")

md("""
## 2. Same start, the grasp point moved sideways: 0, 2, 4, 6 cm
The contact point of the plan is shifted in the table plane before the controller uses it (here along +y); everything else is
unchanged. Same start state, four closed-loop episodes side by side.
""")
code("""
t0 = time.time()
shifts = [0.0, 0.02, 0.04, 0.06]
episodes = C.film_shifts(config, SUITE, 2, 0, shifts, MEDIA / "shift_compare_task2_ep0.mp4", shift_deg=90.0)
print({f"{s * 100:.0f} cm": ("success" if e.success else "failure") for s, e in zip(shifts, episodes)},
      f"{time.time() - t0:.0f} s")
Video(str(MEDIA / "shift_compare_task2_ep0.mp4"), embed=True, width=1000)
""")

md("""
## 3. The curve: grasp-point shift → success rate (live run, one task)
Task 2, one start state per shift direction (+x, +y, -x, -y), shifts 0 / 2 / 4 / 6 cm: 16 closed-loop episodes without frames, run now.
""")
code("""
t0 = time.time()
live = libero_grasp_sweep(config, SUITE, [2], [0, 1, 2, 3], [0.0, 0.02, 0.04, 0.06], out_dir=None, echo=lambda *_: None)
for line in success_table(live, ["shift_m"]):
    print(f"shift {line['shift_m'] * 100:.0f} cm: {line['wins']}/{line['n']} succeeded")
print(f"{len(live)} episodes, {time.time() - t0:.0f} s")
fig = C.curve_figure(live, "live run: task 2, 4 start states per shift")
fig.savefig(MEDIA / "curve_live_task2.png", dpi=110)
""")

md("""
## 4. The curve over three tasks and eight start states (saved CLI run, 96 episodes, 4 min)
Tasks 0, 2, 4, start states 0-7 (each shift direction twice). Produced by
`python scripts/local/closed_loop.py libero-curve`; its results are kept in `report/media/weekly_2026_11_30/closed_loop/libero_curve_full.json`.
""")
code("""
full = json.loads((MEDIA / "libero_curve_full.json").read_text())
fig = C.curve_figure(full, "96 episodes: tasks 0, 2, 4 x 4 shifts x 8 start states")
fig.savefig(MEDIA / "curve_full.png", dpi=110)
for line in success_table(full, ["shift_m"]):
    print(f"shift {line['shift_m'] * 100:.0f} cm: {line['wins']}/{line['n']} = {line['rate']:.0%}  (95% {line['low']:.0%}-{line['high']:.0%})")
print("\\nat 2 cm, by direction of the shift:")
for line in C.direction_table(full, 0.02):
    print(f"  {line['direction']}: success {line['success']}, object in the gripper after the lift {line['held']}")
""")
md("""
**What we found** (all numbers from the runs above):

- **Exact plan contact: 24/24. 2 cm off: 16/24 (67 %). 4 cm and 6 cm off: 0/24 and 0/24.** Every failure ended with the object not in the
  gripper after the lift (success and "held" are equal in all 96 episodes): the gripper closed beside the object.
- **Direction matters at 2 cm:** shifted along -x 6/6, along +x 4/6, +y 4/6, -y 2/6 (6 episodes each, three tasks). *Inference:* the
  fingers close along one horizontal axis, so a sideways error is tolerated differently along the two axes; not tested separately.
- **What it means for the pipeline:** in this simulator, the plan's contact point decides the action. With a plan accurate to 2 cm the
  action succeeds about two times in three; at 4 cm it does not succeed at all. An action head that obeys the plan is only as good as
  the contact the map head gives it, and the map head's error should be compared with this 2-4 cm window (the predicted-contact error
  of AFFO-9 and the plan predictors is the number to put next to it).
- **Limits:** the controller reads simulator state and the plan is ORACLE (from the demonstrations), so this is an upper bound for a
  plan-obeying action, not a policy result; three tasks of one suite; shifts only in the table plane.
""")

md("""
## 5. RoboCasa365: execute by the interaction labels (not done yet)
Waits for AFFO-24 (interaction labels and the RoboCasa365 Mac environment) to reach `main`. Planned: a scripted end-effector controller that
follows the labels (contact point, approach direction, closing line, motion after contact, knob axis and sign) on TurnOffStove, TurnOnSinkFaucet,
OpenDrawer and OpenCabinet, then four pick-and-place tasks, with perturbed contact points and a flipped motion sign as controls. The runner
used above (`affordance_vla/sim/closed_loop.py`) is shared, so only the controller and the environment setup are new.
""")

md("""
## Commands (repository root, env `affordance-vla-sim`, no window)
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.04    # one task; results and mp4 under runs/closed_loop/
python scripts/local/closed_loop.py libero-curve                                                    # 3 tasks x 4 shifts x 8 start states, 4 min
python scripts/local/closed_loop.py libero-curve --tasks 2 --shifts 0 0.02 --episodes 4 --name my_run
```
To watch the same scripted grasp live in a MuJoCo window (for a person; agents do not open windows):
`bash scripts/local/sim.sh grasp --suite libero_object_swap --task 2`
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
