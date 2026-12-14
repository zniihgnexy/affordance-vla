"""Evaluate ONE group of S5-1 on its cells: one policy server, at most 12 simulator clients (AFFO-66).

The groups, their checkpoints and cells are in configs/rc365/s5_1/eval.yaml (override: `--cells M_seen`, `key=value`); the
scenes are S4-0's (configs/rc365/s4_0/conditions.yaml, base seed 4000). Slices of `chunk` episodes are dealt out in index order
across the cells, so an interrupted run still holds complete pairs for the first indices; finished episodes are skipped on a
restart. Writes <out>/{config.json, episodes.jsonl, summary.json, server.log, client_logs/, replay/, <cell>/<task>_<index>/...}.
Run through the queue (scripts/rc365/run_s5_1_eval_gpu.sh), one group per job; by hand, in the robocasa365 environment
(source envs/server/robocasa365_env.sh):
  "$RC365_PYTHON" scripts/rc365/s5_1_eval.py --group K-GT --out <dir> [--cells ...] [clients=12]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import eval_policy as base  # noqa: E402  (server start, free port, row reader: the AFFO-16 harness, unchanged)
from s4_0_eval import slices  # noqa: E402  (the S4-0 slice rule)

from affordance_vla.config import load_config, resolved  # noqa: E402
from affordance_vla.sim.rc365_variants import load_variants  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
MAX_CLIENTS = 12  # AFFO-66: simulator processes at once on the server


def summarise(rows: list[dict], labels: list[str]) -> dict:
    """Successes per cell, a plain count (the statistics are scripts/rc365/s5_1_report.py)."""
    return {label: {"n": sum(r["condition"] == label for r in rows),
                    "success": sum(r["condition"] == label and bool(r["success"]) for r in rows)} for label in labels}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO / "configs/rc365/s5_1/eval.yaml"))
    parser.add_argument("--group", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cells", help="comma-separated labels (default: the group's cells in the config)")
    parser.add_argument("overrides", nargs="*", help="key=value overrides of eval.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if cfg["clients"] > MAX_CLIENTS:
        raise SystemExit(f"AFFO-66 allows at most {MAX_CLIENTS} simulator clients, asked for {cfg['clients']}")
    if args.group not in cfg["groups"]:
        raise SystemExit(f"no such group {args.group!r}; the config has {sorted(cfg['groups'])}")
    group = cfg["groups"][args.group]
    conditions = str(REPO / cfg["conditions"])
    cond = load_config(conditions)
    variants = load_variants(conditions, args.cells.split(",") if args.cells else group["cells"])
    labels = [v.label for v in variants]
    ckpt = str(W / group["ckpt"])
    preds = None if group.get("preds") is None else W / group["preds"]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {**resolved(cfg, args.config, args.overrides, REPO), "group": args.group, "ckpt": ckpt, "cells": labels,
            "conditions": conditions, "base_seed": cond["base_seed"], "preds": None if preds is None else str(preds)}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    results = out / "episodes.jsonl"

    port = base.free_port()
    server = base.start_server(ckpt, port, out / "server.log", plan_aware=group["plan_aware"])
    running: list[subprocess.Popen] = []
    try:
        done = {(r["condition"], r["index"]) for r in base.read_rows(results)}
        pending = slices(labels, cfg["episodes"], cfg["chunk"], done)
        print(f"{args.group}: {len(pending)} slices to run, {cfg['clients']} clients", flush=True)
        env = {**os.environ, "PYTHONPATH": f"{base.STARVLA}:{REPO}:{os.environ.get('PYTHONPATH', '')}"}
        while pending or running:
            running = [p for p in running if p.poll() is None]
            while pending and len(running) < cfg["clients"]:
                label, start, stop = pending.pop(0)
                log = out / "client_logs" / f"{label}_{start}.log"
                log.parent.mkdir(exist_ok=True)
                command = [sys.executable, str(REPO / "scripts/rc365/s5_1_client.py"), "--conditions", conditions,
                           "--group", args.group, "--cell", label, "--start", str(start), "--stop", str(stop),
                           "--port", str(port), "--base-seed", str(cond["base_seed"]), "--n-act", str(cfg["n_act"]),
                           "--models", str(W / cfg["models"]), "--out", str(out)]
                if preds is not None:
                    command += ["--preds", str(preds)]
                running.append(subprocess.Popen(command, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT))
            time.sleep(5)
    finally:
        for proc in running:
            proc.terminate()
        server.terminate()
        server.wait()
    summary = summarise(base.read_rows(results), labels)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
