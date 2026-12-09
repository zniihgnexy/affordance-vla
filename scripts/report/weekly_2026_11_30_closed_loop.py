"""Section of the review of the London week 30 Nov - 6 Dec 2026: closed-loop simulator tests that run in a notebook (AFFO-34).

Imported by the notebook builder (AFFO-22), which owns the notebook and provides `ROOT`, `Image` and `display`. The numbers are
those of report/experiments/2026-11-30_closed_loop_sim_tests.ipynb (96 closed-loop episodes, results in
report/media/weekly_2026_11_30/closed_loop/libero_curve_full.json). Media are made by that notebook.
"""

MEDIA = "report/media/weekly_2026_11_30/closed_loop"


def closed_loop_cells(md, code) -> None:
    md(r"""
## Closed-loop simulator tests that run on the Mac without a window (AFFO-34)

**Pipeline position:** plan → action. The action here is a scripted controller that goes to the contact points of the **ORACLE** plan
(grasp and release offsets measured on the demonstrations, read from simulator state); **real:** the simulator, every step of the
motion, the task's own goal check. Nothing is replayed: each action is computed from the state the previous one produced, and no
window opens (offscreen frames, CPU). **The question:** is the contact point in the plan what decides whether the action succeeds?

The same start state, the plan's grasp point moved sideways by 0 / 2 / 4 / 6 cm (left to right), four closed-loop episodes:
""")
    code(f'Video(str(ROOT / "{MEDIA}/shift_compare_task2_ep0.mp4"), embed=True, width=1000)')
    code(f'display(Image(filename=ROOT / "{MEDIA}/curve_full.png", width=560))')
    md(r"""
### What we found

- **Exact plan contact 24/24, 2 cm off 16/24 (67 %), 4 cm off 0/24, 6 cm off 0/24** (tasks 0, 2, 4 of `libero_object_swap`, start
  states 0-7, 95 % Wilson at 2 cm: 47-82 %). Every failure is a miss: the object is not in the gripper after the lift (success and
  "held" coincide in all 96 episodes).
- At 2 cm the direction matters: -x 6/6, +x 4/6, +y 4/6, -y 2/6. *Inference:* the fingers close along one horizontal axis.
- Unperturbed, over all ten tasks (5 start states each): 9 tasks 5/5; task 9 (orange juice) is carried but ends outside the basket, 0/5, not diagnosed.
- **What it means:** the plan's contact decides the action. A plan-obeying action tolerates about 2 cm and fails at 4 cm, so the map
  head's contact error has to be compared with that window. **Limits:** the controller reads state and the plan is ORACLE, so this is
  an upper bound for an action that obeys the plan, not a policy result; three tasks of one suite; shifts in the table plane only.
- RoboCasa365 (execute by the interaction labels, with perturbed contacts and a flipped motion sign) is not done: it waits for AFFO-24 to reach `main`.

### Try it (Mac, repository root, no window, CPU; the notebook `report/experiments/2026-11-30_closed_loop_sim_tests.ipynb` runs the same in cells)

```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/local/closed_loop.py libero-grasp --suite libero_object_swap --task 2 --shift 0.04   # one task, mp4 under runs/closed_loop/
python scripts/local/closed_loop.py libero-curve                                                   # the 96-episode curve, 4 min
bash scripts/local/sim.sh grasp --suite libero_object_swap --task 2                                # the same grasp in a MuJoCo window (for a person)
```
""")
