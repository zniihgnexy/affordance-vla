"""AFFO-73 acceptance 4: recompute section 3's numbers from the episodes.jsonl files with plain Python (no repo import).

Reads AFFO-66's four groups and this issue's K-Pred-Reg; computes successes, paired differences and the retained gain with the
pre-registered bootstrap (indices resampled with random.Random(20261210), 10000 draws, 2.5 / 97.5 nearest-rank percentiles), the pick
classes (<= 3 cm / 3-10 / > 10 cm from the plan's contact to the true handle point) and compares everything with summary.json.
  python scripts/rc365/s5_4_recompute.py [--w /mnt/nas/xinyizheng/affordance_vla]
"""

import argparse
import json
import math
import random
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--w", default="/mnt/nas/xinyizheng/affordance_vla")
W = Path(ap.parse_args().w)
E1, E4 = W / "runs/rc365_category/s5_1_v1/eval", W / "runs/rc365_category/s5_4_v1/eval"
SEED, N = 20261210, 10000


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


R = {g: rows(E1 / g / "episodes.jsonl") for g in ("C0", "I-GT", "K-GT", "K-Pred")}
R["K-Pred-Reg"] = rows(E4 / "K-Pred-Reg" / "episodes.jsonl")
S = json.loads((E4 / "summary.json").read_text())


def out(g, cell):
    return {r["index"]: int(bool(r["success"])) for r in R[g] if r["condition"] == cell}


def pct(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, max(0, math.ceil(q / 100 * len(sorted_values)) - 1))]


def samples(idx):
    rng = random.Random(SEED)
    return [[idx[rng.randrange(len(idx))] for _ in idx] for _ in range(N)]


def paired(a, b, cell):
    ya, yb = out(a, cell), out(b, cell)
    idx = sorted(set(ya) & set(yb))
    d = {i: ya[i] - yb[i] for i in idx}
    boots = sorted(sum(d[i] for i in s) / len(s) for s in samples(idx))
    return sum(d.values()) / len(idx), [pct(boots, 2.5), pct(boots, 97.5)]


def retained(p, cell):
    yp, yg, yr = out(p, cell), out("K-GT", cell), out("C0", cell)
    idx = sorted(set(yp) & set(yg) & set(yr))
    num = sum(yp[i] - yr[i] for i in idx) / len(idx)
    den = sum(yg[i] - yr[i] for i in idx) / len(idx)
    vals = []
    for s in samples(idx):
        d = sum(yg[i] - yr[i] for i in s) / len(s)
        if d > 0:
            vals.append(sum(yp[i] - yr[i] for i in s) / len(s) / d)
    vals.sort()
    return (
        num,
        den,
        (num / den if den > 0 else None),
        ([pct(vals, 2.5), pct(vals, 97.5)] if den > 0 and vals else None),
        len(vals) / N,
    )


def pick(row):
    plan = row.get("plan") or {}
    c, t = plan.get("pred_contact_world"), (plan.get("start") or {}).get("point_world")
    if c is None or t is None:
        return "nothing decoded"
    d = math.dist(c, t)
    return "hit" if d <= 0.03 else "position off" if d <= 0.10 else "wrong target"


bad = 0


def check(name, mine, theirs, tol=1e-9):
    global bad
    ok = (mine is None and theirs is None) or (mine is not None and theirs is not None and abs(mine - theirs) <= tol)
    bad += not ok
    if not ok:
        print("DIFF", name, mine, theirs)


n = 0
for cell in ("M_seen", "M_tall_thin"):
    for g in ("C0", "I-GT", "K-GT", "K-Pred", "K-Pred-Reg"):
        o = out(g, cell)
        check(f"wins {g} {cell}", sum(o.values()), S["rates"][g][cell]["wins"])
        n += 1
        print(f"{g:11s} {cell:12s} {sum(o.values())}/{len(o)}")
    for a, b in (
        ("K-Pred-Reg", "C0"),
        ("K-Pred-Reg", "K-GT"),
        ("K-Pred-Reg", "K-Pred"),
        ("K-Pred", "C0"),
        ("K-Pred", "K-GT"),
        ("K-GT", "C0"),
    ):
        d, ci = paired(a, b, cell)
        s = S["paired"][cell][f"{a}-{b}"]
        check(f"diff {a}-{b} {cell}", d, s["difference"])
        check(f"ci lo {a}-{b} {cell}", ci[0], s["ci95"][0])
        check(f"ci hi {a}-{b} {cell}", ci[1], s["ci95"][1])
        n += 3
        print(f"  {a}-{b}: {100 * d:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]")
    for g in ("K-Pred", "K-Pred-Reg"):
        num, den, ret, ci, share = retained(g, cell)
        s = S["retained"][cell][g]
        check(f"num {g}", num, s["pred_minus_ref"])
        check(f"den {g}", den, s["gt_minus_ref"])
        check(f"ret {g} {cell}", ret, s["retained"])
        check(f"share {g}", share, s["ci_share_of_resamples"])
        n += 4
        if ci:
            check(f"ci lo {g}", ci[0], s["ci95"][0])
            check(f"ci hi {g}", ci[1], s["ci95"][1])
            n += 2
        print(f"  retained {g} {cell}: {ret} {ci} share {share:.2f}")
    for g in ("K-Pred", "K-Pred-Reg"):
        cnt = {}
        for r in R[g]:
            if r["condition"] == cell:
                cnt[pick(r)] = cnt.get(pick(r), 0) + 1
        s = S["groups"][g][cell]["pick"]
        for k in ("hit", "position off", "wrong target", "nothing decoded"):
            check(f"pick {g} {cell} {k}", cnt.get(k, 0), s[k])
            n += 1
        print(f"  pick {g} {cell}: {cnt}")
print(n, "values compared,", bad, "differences")
