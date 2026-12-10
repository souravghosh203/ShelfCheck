#!/usr/bin/env python
"""Interactive demo (Gradio): audit a shelf photo, add / remove a SKU live, edit the planogram, see it in 3D.

    python scripts/demo_app.py                      # real data / checkpoints, local URL printed
    python scripts/demo_app.py --share              # public link (Colab)
    python scripts/demo_app.py --config configs/synthetic.yaml --detector classical

Tabs
  Audit      upload a shelf photo (or pick a GP-180 test image) and a planogram (JSON, or one row per line of SKU ids),
             optionally inject violations to see whether the audit notices them; shows the annotated photo, the
             compliance score, the slot table and the animated 3D shelf.
  Catalogue  add a NEW product from ONE reference photo (no retraining; the indexing time is shown, brief A6 <= 30 s)
             and remove products again; then re-run the audit and watch 'unknown' turn into the new SKU.
"""
import argparse
import html
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.data.common import read_image  # noqa: E402
from shelfcheck.planogram import Planogram  # noqa: E402
from shelfcheck.runtime import make_pipeline  # noqa: E402
from shelfcheck.utils import Timer, seed_everything, setup_logging  # noqa: E402
from shelfcheck.viewer import build_html  # noqa: E402
from shelfcheck.violations import inject_violations  # noqa: E402
from shelfcheck.viz import draw_report  # noqa: E402


def make_app(cfg, pipe):
    import gradio as gr

    from shelfcheck.eval import protocol as P

    try:
        test_items = {it.image_id: it for it in P.gp180_items(cfg, "test")}
    except Exception:                                                              # noqa: BLE001 (no data on this machine)
        test_items = {}
    last: dict = {}

    def parse_plan(file, text, name):
        if text and text.strip():
            return Planogram.from_text(text, name or "typed")
        if file is not None:
            p = Path(file if isinstance(file, str) else file.name)
            return Planogram.from_text(p.read_text(), p.stem) if p.suffix == ".txt" else Planogram.load(p, bool(cfg.planogram.north_is_up))
        return None

    def iframe(rep_dict):
        doc = build_html(rep_dict, inline_vendor=True)
        return (f'<iframe sandbox="allow-scripts" style="width:100%;height:760px;border:0;border-radius:12px" '
                f'srcdoc="{html.escape(doc, quote=True)}"></iframe>')

    def audit(image, sample_id, plan_file, plan_text, inject_rate, inject_seed):
        if image is None and sample_id and sample_id in test_items:
            image = read_image(test_items[sample_id].image_path)
            if plan_file is None and not (plan_text or "").strip():
                plan_file = str(test_items[sample_id].planogram_path)
        if image is None:
            raise gr.Error("Upload a shelf photo (or choose a test image).")
        img = np.asarray(image)[..., :3]
        plan = parse_plan(plan_file, plan_text, sample_id or "uploaded")
        edits = []
        if plan is not None and inject_rate > 0:
            plan, edits = inject_violations(plan, float(inject_rate), int(inject_seed), dict(cfg.violations.mix))
        rep = pipe.run(img, plan, image_name=sample_id or "uploaded.jpg")
        d = rep.to_dict()
        if edits:
            d["injected_truth"] = [e.to_dict() for e in edits]
        last["report"] = d
        ann = draw_report(img, rep, labels=True, unknown_noncompliant=bool(cfg.shelf.unknown_counts_as_noncompliant))
        c = rep.counts()
        if plan is None:
            summary = f"**{len(rep.facings)} product facings** in {rep.n_rows_detected} rows. No planogram supplied, so no compliance score."
        else:
            summary = (f"### Compliance {rep.compliance_pct(bool(cfg.shelf.unknown_counts_as_noncompliant)):.1f}%\n"
                       f"correct **{c['correct']}** · misplaced **{c['misplaced']}** · missing **{c['missing']}** · unknown **{c['unknown']}** · extra **{c['extra']}**"
                       + (f"\n\nInjected {len(edits)} violations (seed {int(inject_seed)}); every one should appear in the table below." if edits else ""))
        summary += f"\n\nTime: {rep.timing_ms['total_ms'] / 1000:.2f} s (detect {rep.timing_ms['detect_ms'] / 1000:.2f}, recognise {rep.timing_ms['recognise_ms'] / 1000:.2f})."
        rows = [[s.row + 1, s.col + 1, s.expected.split("/")[-1], s.status, (s.detected or "").split("/")[-1],
                 "" if s.score is None else round(float(s.score), 3)] for s in rep.slots if s.status != "correct"]
        tmp = Path(tempfile.mkdtemp()) / "shelf_report.json"
        tmp.write_text(json.dumps(d))
        return ann, summary, rows, str(tmp), iframe(d)

    def add_sku(name, image):
        if image is None or not (name or "").strip():
            raise gr.Error("Give the new product a name and one reference photo.")
        with Timer() as t:
            pipe.recognizer.add_sku(name.strip(), np.asarray(image)[..., :3])
        return f"Added **{name.strip()}** in {t.ms / 1000:.2f} s (brief A6: <= 30 s). Catalogue size: {len(pipe.recognizer.sku_ids())} products. Re-run the audit."

    def remove_sku(name):
        ok = pipe.recognizer.remove_sku((name or "").strip())
        return (f"Removed {name}." if ok else f"{name!r} is not in the catalogue.") + f" Catalogue size: {len(pipe.recognizer.sku_ids())}."

    with gr.Blocks(title="ShelfCheck") as app:
        gr.Markdown("# ShelfCheck: planogram compliance with open-set SKU recognition")
        with gr.Tab("Audit"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(label="Shelf photo", type="numpy")
                    sample = gr.Dropdown(sorted(test_items), label="…or a GP-180 test image (uses its planogram)", value=None) if test_items else gr.State(None)
                    plan_file = gr.File(label="Planogram (.json or .txt, one row per line)", type="filepath")
                    plan_text = gr.Textbox(label="…or type it: one row per line, top row first, SKU ids separated by ' | '", lines=4)
                    with gr.Row():
                        rate = gr.Slider(0, 0.4, value=0.0, step=0.05, label="Inject violations (share of slots)")
                        seed = gr.Number(value=int(cfg.violations.seed), precision=0, label="Seed")
                    go = gr.Button("Audit shelf", variant="primary")
                with gr.Column():
                    out_img = gr.Image(label="Annotated shelf (green ok, orange wrong, red missing, purple unknown, blue extra)")
                    summary = gr.Markdown()
                    table = gr.Dataframe(headers=["row", "col", "expected", "status", "detected", "score"], label="Non-compliant slots")
                    report_file = gr.File(label="Report JSON (drop it on the 3D viewer, or use scripts/export_3d.py)")
            viewer = gr.HTML(label="3D shelf")
            go.click(audit, [image, sample, plan_file, plan_text, rate, seed], [out_img, summary, table, report_file, viewer])
        with gr.Tab("Catalogue"):
            gr.Markdown("Add a new product from **one** reference image: no retraining, just indexing.")
            with gr.Row():
                n_in = gr.Textbox(label="New SKU name")
                i_in = gr.Image(label="One front-view reference photo", type="numpy")
            add_btn = gr.Button("Add SKU", variant="primary")
            add_out = gr.Markdown()
            add_btn.click(add_sku, [n_in, i_in], add_out)
            rm_in = gr.Textbox(label="SKU to remove (exact id)")
            rm_btn = gr.Button("Remove SKU")
            rm_out = gr.Markdown()
            rm_btn.click(remove_sku, rm_in, rm_out)
    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--detector", default=None)
    ap.add_argument("--recognizer", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    seed_everything(cfg.seed)
    pipe = make_pipeline(cfg, a.detector, a.recognizer, a.device)
    make_app(cfg, pipe).launch(share=a.share, server_port=a.port)


if __name__ == "__main__":
    main()
