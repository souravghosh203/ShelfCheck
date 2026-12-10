#!/usr/bin/env python
"""F5: inject seeded planogram violations (swap / remove / insert) and write the known answers.

    python scripts/inject_violations.py --planogram planograms/s1_10.json --rate 0.15 --seed 7 --out out/s1_10_violated.json
    python scripts/inject_violations.py --planogram my_plan.txt --rate 0.2 --seed 1 --out out/edited.json

Outputs   <out>                 the edited planogram (our JSON format, usable by scripts/demo_cli.py)
          <out>.truth.json      the injected edits = the correct answer (which slots must be flagged, and how)
          <out>.txt             the edited planogram as one-row-per-line text (easy to read and hand-edit)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.planogram import Planogram  # noqa: E402
from shelfcheck.utils import write_json  # noqa: E402
from shelfcheck.violations import inject_violations  # noqa: E402


def load_any(path: str, north_is_up: bool) -> Planogram:
    p = Path(path)
    return Planogram.from_text(p.read_text(), p.stem) if p.suffix == ".txt" else Planogram.load(p, north_is_up)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--planogram", required=True)
    ap.add_argument("--rate", type=float, default=None, help="share of slots affected (default: config violations.rate)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = cfg_from_args(a)
    plan = load_any(a.planogram, bool(cfg.planogram.north_is_up))
    edited, edits = inject_violations(plan, a.rate if a.rate is not None else float(cfg.violations.rate),
                                      a.seed if a.seed is not None else int(cfg.violations.seed), dict(cfg.violations.mix))
    out = Path(a.out)
    edited.save(out)
    out.with_suffix(".txt").write_text(edited.to_text() + "\n")
    write_json(str(out) + ".truth.json", {"source": str(a.planogram), "rate": a.rate, "seed": a.seed,
                                          "edits": [e.to_dict() for e in edits]})
    c = {k: sum(e.kind == k for e in edits) for k in ("swap", "remove", "insert")}
    print(f"{len(edits)} edits ({c}) on {plan.n_slots} slots -> {out}")


if __name__ == "__main__":
    main()
