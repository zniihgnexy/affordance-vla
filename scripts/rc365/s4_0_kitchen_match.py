"""Kitchen-matched re-analysis of the S4-0 evaluation (AFFO-62): the paired drop on the episodes whose kitchen
(layout and style) equals the seen cell's. Writes <eval>/kitchen_match.json and kitchen_match.md.
    python scripts/rc365/s4_0_kitchen_match.py --eval $W/runs/rc365_category/s4_0_v1/eval
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.s4_0_kitchen_match import markdown, matched_summary  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.sim.rc365_variants import load_variants  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config(REPO / "configs/rc365/s4_0/eval.yaml", [])
    labels: dict[str, list[str]] = {}
    for v in load_variants(REPO / "configs/rc365/s4_0/conditions.yaml", cfg["cells"]):
        labels.setdefault(v.platform, []).append(v.label)
    rows = [json.loads(x) for x in (args.eval / "episodes.jsonl").read_text().splitlines() if x.strip()]
    summary = matched_summary(rows, labels)
    (args.eval / "kitchen_match.json").write_text(json.dumps(summary, indent=2))
    (args.eval / "kitchen_match.md").write_text(markdown(summary) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
