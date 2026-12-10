#!/usr/bin/env python
"""Audit ONE shelf photo against a planogram (the live-demo / viva entry point, requirements F1-F7).

    python scripts/demo_cli.py --image shelf.jpg --planogram planograms/s1_10.json --out out/
    python scripts/demo_cli.py --image shelf.jpg --planogram my_plan.txt --out out/          # hand-written plan
    python scripts/demo_cli.py --image shelf.jpg --out out/                                  # no planogram: just facings
    # test harness: break the planogram on purpose and see whether the audit notices
    python scripts/demo_cli.py --image shelf.jpg --planogram p.json --inject 0.15 --inject-seed 3 --out out/

A planogram is the Tonioni GP-180 JSON, our own JSON (scripts/inject_violations.py writes it), or plain text:
one row per line, top row first, SKU ids separated by ' | ' (or commas / spaces when ids contain no spaces), ``#`` starts a comment.

Writes into --out:   <name>_annotated.jpg   boxes: green ok, orange wrong, red missing, purple unknown, blue extra
                     <name>_report.json     full report (schema shelfcheck.report/1)
                     <name>_report.csv      one line per planogram slot
                     <name>_3d.html         the animated 3D shelf (open it in a browser; works offline)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.data.common import read_image, write_image  # noqa: E402
from shelfcheck.planogram import Planogram  # noqa: E402
from shelfcheck.runtime import make_pipeline  # noqa: E402
from shelfcheck.utils import log, seed_everything, setup_logging, write_json  # noqa: E402
from shelfcheck.viewer import export_html  # noqa: E402
from shelfcheck.violations import inject_violations  # noqa: E402
from shelfcheck.viz import draw_report  # noqa: E402


def load_planogram(path: str, north_is_up: bool) -> Planogram:
    p = Path(path)
    if p.suffix == ".txt":
        return Planogram.from_text(p.read_text(), p.stem)
    return Planogram.load(p, north_is_up)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--image", required=True)
    ap.add_argument("--planogram", default=None)
    ap.add_argument("--out", default="out")
    ap.add_argument("--detector", default=None, help="checkpoint path or 'classical' (default runs/detector/best.pt)")
    ap.add_argument("--recognizer", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--inject", type=float, default=0.0, help="inject this share of violations into the planogram before auditing")
    ap.add_argument("--inject-seed", type=int, default=None)
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--no-3d", action="store_true")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    seed_everything(cfg.seed)
    img = read_image(a.image)
    plan = load_planogram(a.planogram, bool(cfg.planogram.north_is_up)) if a.planogram else None
    truth = None
    if plan is not None and a.inject > 0:
        plan, edits = inject_violations(plan, a.inject, a.inject_seed if a.inject_seed is not None else int(cfg.violations.seed), dict(cfg.violations.mix))
        truth = [e.to_dict() for e in edits]
        log.info("injected %d violations into the planogram", len(edits))
    pipe = make_pipeline(cfg, a.detector, a.recognizer, a.device)
    stem = Path(a.image).stem
    rep = pipe.run(img, plan, image_name=Path(a.image).name)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_image(out / f"{stem}_annotated.jpg", draw_report(img, rep, labels=not a.no_labels, unknown_noncompliant=bool(cfg.shelf.unknown_counts_as_noncompliant)))
    d = rep.to_dict()
    if truth is not None:
        d["injected_truth"] = truth
    write_json(out / f"{stem}_report.json", d)
    (out / f"{stem}_report.csv").write_text(rep.to_csv())
    if not a.no_3d:
        export_html(out / f"{stem}_3d.html", d)
    c = rep.counts()
    print(f"{rep.n_facings if hasattr(rep, 'n_facings') else len(rep.facings)} facings in {rep.n_rows_detected} rows | "
          + (f"compliance {rep.compliance_pct(bool(cfg.shelf.unknown_counts_as_noncompliant)):.1f}%  ok {c['correct']}  wrong {c['misplaced']}  "
             f"missing {c['missing']}  unknown {c['unknown']}  extra {c['extra']}" if plan is not None else "no planogram supplied")
          + f" | {rep.timing_ms.get('total_ms', 0) / 1000:.2f} s")
    print("wrote", ", ".join(sorted(p.name for p in out.glob(f"{stem}_*"))), "->", out)


if __name__ == "__main__":
    main()
