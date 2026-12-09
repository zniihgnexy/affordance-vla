"""Closing sections of the review of 30 Nov - 6 Dec 2026: infrastructure (7), decisions, timeline and next week (9).

Imported by build_weekly_2026_11_30.py. The decisions are the rows of docs/HANDOVER.md section 5 dated 30 Nov - 6 Dec; the
infrastructure facts are those of EXPERIMENTS.md section 12 and the delivery comments of AFFO-24 and AFFO-33. Nothing that
was not delivered gets a result here: those items only say what they are and their issue number.
"""


def infrastructure_cells(md) -> None:
    md(r"""
## 7 · Infrastructure (no pipeline result; what the experiments stand on)

- **RoboCasa365 full dataset on the server:** 410 packages, 501 GB, all unpacked and size-checked, no failed package (finished 30 Nov 18:51 UTC; the NAS has 5.9 TB left). Record: `EXPERIMENTS.md` section 12. Before, only the eight atomic tasks were on the Mac and a part on the server.
- **RoboCasa365 on the Mac (AFFO-24):** simulator, assets (24 GB) and the eight tasks' demonstrations (0.8 GB), 25.6 GB in total, in the project's one Mac environment (section 6).
- **One environment per project (project lead, 30 Nov):** on the Mac only `affordance-vla-sim`; on the server the four environments are being merged into `affordance-vla` as far as their pins allow (AFFO-33). The first part (equivalence checks) is accepted; the second part, with a GPU check and the deletion of the old four, waits for release.
- **No windows from agents (30 Nov):** checks and notebook cells render offscreen; commands that open a MuJoCo window are written down for a person (section 8).
- **Mac and server agree:** `bash scripts/local/sync_status.sh` reports whether Mac, GitHub and server hold the same `main` (section 8).
""")


DECISIONS = (
    ("30 Nov", "Weekly review from this week: pipeline framing, simulator demos first, Mac commands run (AFFO-22, AFFO-23 1A) and RoboCasa365 installed on the Mac (2A)", "the project lead's six requirements"),
    ("30 Nov", "14A: the second training seed (R0, R2) only if the paired test in AFFO-20 shows a difference", "do not pay for it if nothing is visible"),
    ("30 Nov", "16A: pass criterion of step 1 rewritten: the gripper follows a moved plan, and a right plan beats R0 on seen and unseen instances; generalisation to unseen shapes moves to segment 5", "the base policy does not drop on unseen instances (AFFO-19), the old criterion measured a more accurate action"),
    ("30 Nov", "17A: the proposal is not touched for now; AFFO-3 and AFFO-14 closed", "project lead"),
    ("30 Nov", "18A: interaction sphere = the 3D relation (surface points, interaction surface, clearance, over time) inside radius r around the gripper or contact", "project lead's choice"),
    ("30 Nov", "21A: 3D interaction geometry is used in layers (A CPU only → AFFO-20 result → B and D together, about 30 GPU hours extra → C), each layer a switch, paired comparison per layer", "to say which layer a gain comes from"),
    ("30 Nov", "22A, 23A: the local figure skill's bug fixed; the detailed pipeline figure goes into `main`", "project lead"),
    ("30 Nov", "24B: the server's environments are merged into one, not switched before AFFO-20 is accepted", "the paired comparison with the base policy must not be disturbed by an environment change"),
    ("30 Nov", "25A: watching a real policy's closed-loop rollouts on the Mac waits for AFFO-20's result (AFFO-35); policy on the server GPU, simulator on the Mac, for watching only", "project lead"),
    ("30 Nov", "26A: the four old server environments are deleted only after the equivalence checks and one GPU run (at most 0.5 GPU hours) pass", "project lead"),
    ("30 Nov", "One conda environment per project on the Mac (`affordance-vla-sim`); agents open no MuJoCo window", "project lead; windows are the project lead's working screen"),
    ("1 Dec", "27A: add the object family to the 3D interaction descriptor from the full dataset (AFFO-36, CPU only)", "103 of 104 object grasps in AFFO-32 were mug handles"),
    ("3 Dec", "Change of direction (section 1): the contribution is a representation for action that generalises within a category; affordance-based counterfactuals; no new experiments for now", "two doubts checked and found right"),
)


def decision_cells(md) -> None:
    rows = "\n".join(f"| {d} | {what} | {why} |" for d, what, why in DECISIONS)
    md(f"""
## 9 · Decisions of the week, timeline, next week

**Decisions (30 Nov – 3 Dec)** — full text and dates in `docs/HANDOVER.md` section 5.

| Date | Decision | Why |
|---|---|---|
{rows}
""")


def timeline_cells(md) -> None:
    md(r"""
**Timeline (London time).**

| Day | What happened |
|---|---|
| Mon 30 Nov | Weekly template and Mac plan approved; RoboCasa365 on the Mac (AFFO-24), its rollout viewer (AFFO-25) and the closed-loop tests on the desk (AFFO-34 part 1) accepted; one server environment, first part (AFFO-33); the full dataset finished downloading in the evening |
| Tue 1 Dec | AFFO-32 (sphere on parts) accepted; 27A: AFFO-36 (sphere on objects) starts |
| Wed 2 Dec | AFFO-20 (plan obedience) and AFFO-36 delivered (records dated 2 Dec); their acceptance wake-ups fail on the account's usage limit and are not run until 6 Dec |
| Thu 3 Dec | Change of direction; proposal briefing for the project meeting |
| Sun 6 Dec | The two acceptances re-armed; this review (AFFO-41) |

**Next week.** No new experiment is issued yet (decision of 3 Dec). Open: the acceptance of AFFO-20 (its section loses the "under review" mark
when VLA Lead has accepted it; AFFO-36 was accepted on 9 Dec); the next step follows the project lead's choice on the revised plan. Not delivered and without a result in this review: AFFO-35
(real-policy rollouts on the Mac), the RoboCasa365 part of AFFO-34, AFFO-33 second part, the second seed of 14A.
""")
