#!/usr/bin/env python
"""Serve the existing viewer3d workbench and the ShelfCheck inference API locally.

    python scripts/serve_viewer.py
    python scripts/serve_viewer.py --device cpu
    python scripts/serve_viewer.py --detector path/to/best.pt --detector-arch fasterrcnn_resnet50_fpn_v2
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shelfcheck.config import load_config  # noqa: E402
from shelfcheck.data.common import write_image  # noqa: E402
from shelfcheck.planogram import Planogram  # noqa: E402
from shelfcheck.runtime import default_detector_ckpt, make_pipeline  # noqa: E402
from shelfcheck.utils import seed_everything, setup_logging, write_json  # noqa: E402
from shelfcheck.viz import draw_report  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
pipeline = None
unknown_noncompliant = True
AUDITS = ROOT / "results" / "audits"


@app.get("/")
def viewer():
    return send_from_directory(ROOT / "viewer3d", "index.html")


@app.get("/api/health")
def health():
    return jsonify({"ready": pipeline is not None,
                    "detector": getattr(pipeline.detector, "name", None) if pipeline else None,
                    "recognizer": pipeline.recognizer.name if pipeline else None})


@app.get("/api/sample")
def sample_report():
    report_path = ROOT / "results" / "real_demo" / "192_report.json"
    if not report_path.is_file():
        return jsonify(error="No saved real inference report is available."), 404
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["artifacts"] = {"json": "/api/sample/report.json", "csv": "/api/sample/report.csv",
                           "annotated": "/api/sample/annotated.jpg"}
    return jsonify(report)


@app.get("/api/sample/<path:filename>")
def sample_artifact(filename: str):
    if filename not in {"report.json", "report.csv", "annotated.jpg"}:
        return jsonify(error="Unknown sample artifact."), 404
    return send_from_directory(ROOT / "results" / "real_demo", "192_" + filename)


@app.post("/api/audit")
def audit():
    if pipeline is None:
        return jsonify(error="Model dependencies are not installed; running in saved-report viewing mode."), 503
    import cv2
    import numpy as np

    image_file = request.files.get("image")
    if image_file is None or not image_file.filename:
        return jsonify(error="Choose a shelf image to audit."), 400
    raw = np.frombuffer(image_file.read(), dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify(error="The uploaded file is not a readable image."), 400
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    plan = None
    plan_file = request.files.get("planogram")
    plan_text = request.form.get("planogram_text", "").strip()
    try:
        if plan_text:
            plan = Planogram.from_text(plan_text, "typed-planogram")
        elif plan_file and plan_file.filename:
            content = plan_file.read().decode("utf-8-sig")
            if Path(plan_file.filename).suffix.lower() == ".txt":
                plan = Planogram.from_text(content, Path(plan_file.filename).stem)
            else:
                data = json.loads(content)
                if not isinstance(data, dict):
                    raise ValueError("planogram JSON must contain an object")
                if "rows" in data:
                    plan = Planogram.from_dict(data)
                else:
                    # Reuse the project reader for Tonioni GP-180 graph JSON.
                    temp = AUDITS / (uuid.uuid4().hex + "_planogram.json")
                    temp.parent.mkdir(parents=True, exist_ok=True)
                    temp.write_text(content, encoding="utf-8")
                    plan = Planogram.load(temp, bool(app.config["NORTH_IS_UP"]))
                    temp.unlink(missing_ok=True)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return jsonify(error=f"Could not read planogram: {exc}"), 400

    image_name = Path(image_file.filename).name
    rep = pipeline.run(img, plan, image_name=image_name)
    report = rep.to_dict(unknown_noncompliant)
    if plan is None:
        report["compliance_pct"] = None
    annotated = draw_report(img, rep, labels=True, unknown_noncompliant=unknown_noncompliant)
    audit_id = uuid.uuid4().hex
    out = AUDITS / audit_id
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "report.json", report)
    (out / "report.csv").write_text(rep.to_csv(), encoding="utf-8")
    write_image(out / "annotated.jpg", annotated)
    report["artifacts"] = {"json": f"/api/audits/{audit_id}/report.json",
                           "csv": f"/api/audits/{audit_id}/report.csv",
                           "annotated": f"/api/audits/{audit_id}/annotated.jpg"}
    return jsonify(report)


@app.get("/api/audits/<audit_id>/<path:filename>")
def audit_artifact(audit_id: str, filename: str):
    if filename not in {"report.json", "report.csv", "annotated.jpg"}:
        return jsonify(error="Unknown audit artifact."), 404
    return send_from_directory(AUDITS / audit_id, filename, as_attachment=filename != "annotated.jpg")


def main():
    global pipeline, unknown_noncompliant
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--detector", default=None, help="checkpoint path; default discovers runs/**/best.pt")
    parser.add_argument("--detector-arch", default="fasterrcnn_mobilenet_v3_large_fpn")
    parser.add_argument("--recognizer", default="dinov2")
    parser.add_argument("--device", default="auto", help="auto, cuda, or cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--sample-only", action="store_true",
                        help="serve the saved real report and viewer without loading models (auditing is disabled)")
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    cfg.detector.arch = args.detector_arch
    cfg.detector.weights = "none"
    seed_everything(cfg.seed)
    unknown_noncompliant = bool(cfg.shelf.unknown_counts_as_noncompliant)
    app.config["NORTH_IS_UP"] = bool(cfg.planogram.north_is_up)
    if args.sample_only:
        print("Sample-only mode: loading the saved inference report; image auditing is disabled.")
    else:
        checkpoint = args.detector or str(default_detector_ckpt(cfg))
        if not Path(checkpoint).is_file():
            parser.error(f"Detector checkpoint not found: {checkpoint}")
        index = ROOT / cfg.paths.index_dir / args.recognizer
        if not index.is_dir() or not any(index.iterdir()):
            parser.error(f"{args.recognizer} index not found or empty: {index}")
        pipeline = make_pipeline(cfg, checkpoint, args.recognizer, args.device)
    print(f"ShelfCheck ready: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=False)


if __name__ == "__main__":
    main()
