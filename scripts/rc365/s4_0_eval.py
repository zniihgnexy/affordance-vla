"""Evaluate a starVLA checkpoint on the S4-0 hard test set: one policy server, at most 12 simulator clients (AFFO-62).

Cells are defined in configs/rc365/s4_0/conditions.yaml; the ones evaluated, and the settings (episodes, clients, chunk,
n_act), are in configs/rc365/s4_0/eval.yaml (override: `--cells M_seen,M_tall_thin`, `key=value`). Slices of `chunk`
episodes are dealt out in index order across the cells, so an interrupted run still holds complete pairs for the first
indices. Finished episodes are skipped on a restart. Writes <out>/{config.json, episodes.jsonl, summary.json, table.md,
server.log, client_logs/, <cell>/<task>_<index>/...}.
Run through the queue (scripts/rc365/run_s4_0_eval_gpu.sh); by hand, in the robocasa365 environment
(source envs/server/robocasa365_env.sh):
  "$RC365_PYTHON" scripts/rc365/s4_0_eval.py --ckpt <steps_N_pytorch_model.pt> --out <dir> [--cells ...] [clients=12]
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

from affordance_vla.analysis.s4_0_stats import gate, markdown  # noqa: E402
from affordance_vla.config import load_config, resolved  # noqa: E402
from affordance_vla.sim.rc365_variants import load_variants  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
MAX_CLIENTS = 12  # AFFO-62: simulator processes at once on the server


def slices(labels: list[str], episodes: int, chunk: int, done: set[tuple[str, int]]) -> list[tuple[str, int, int]]:
    out = []
    for start in range(0, episodes, chunk):
        stop = min(start + chunk, episodes)
        out += [(label, start, stop) for label in labels if any((label, i) not in done for i in range(start, stop))]
    return out


def labels_by_platform(variants) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for v in variants:
        out.setdefault(v.platform, []).append(v.label)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(REPO / "configs/rc365/s4_0/eval.yaml"))
    parser.add_argument("--conditions", default=str(REPO / "configs/rc365/s4_0/conditions.yaml"))
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cells", help="comma-separated labels, e.g. M_seen,M_tall_thin (default: all)")
    parser.add_argument("overrides", nargs="*", help="key=value overrides of eval.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    if cfg["clients"] > MAX_CLIENTS:
        raise SystemExit(f"AFFO-62 allows at most {MAX_CLIENTS} simulator clients, asked for {cfg['clients']}")
    cond = load_config(args.conditions)
    variants = load_variants(args.conditions, args.cells.split(",") if args.cells else cfg["cells"])
    labels = [v.label for v in variants]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {**resolved(cfg, args.config, args.overrides, REPO), "ckpt": args.ckpt, "conditions": args.conditions,
            "cells": labels, "base_seed": cond["base_seed"]}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    results = out / "episodes.jsonl"

    port = base.free_port()
    server = base.start_server(args.ckpt, port, out / "server.log")
    running: list[subprocess.Popen] = []
    try:
        done = {(r["condition"], r["index"]) for r in base.read_rows(results)}
        pending = slices(labels, cfg["episodes"], cfg["chunk"], done)
        print(f"{len(pending)} slices to run, {cfg['clients']} clients", flush=True)
        env = {**os.environ, "PYTHONPATH": f"{base.STARVLA}:{REPO}:{os.environ.get('PYTHONPATH', '')}"}
        while pending or running:
            running = [p for p in running if p.poll() is None]
            while pending and len(running) < cfg["clients"]:
                label, start, stop = pending.pop(0)
                log = out / "client_logs" / f"{label}_{start}.log"
                log.parent.mkdir(exist_ok=True)
                command = [sys.executable, str(REPO / "scripts/rc365/s4_0_client.py"), "--conditions", args.conditions,
                           "--cell", label, "--start", str(start), "--stop", str(stop), "--port", str(port),
                           "--base-seed", str(cond["base_seed"]), "--n-act", str(cfg["n_act"]), "--out", str(out)]
                running.append(subprocess.Popen(command, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT))
            time.sleep(5)
    finally:
        for proc in running:
            proc.terminate()
        server.terminate()
        server.wait()
    rows = base.read_rows(results)
    summary = gate(rows, labels_by_platform(variants))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "table.md").write_text(markdown(summary) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
