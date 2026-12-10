"""Export the animated 3D shelf viewer (``viewer3d/viewer.src.html``) as a standalone HTML file.

The viewer is one page of HTML/JS built on Three.js. It plays the five pipeline stages (detect, recognise,
structure, align to the planogram, verdict) on a 3D retail shelf built from a ``shelfcheck.report/1`` JSON
(``ShelfReport.to_dict()``), plus an optional simulated "add a SKU" stage. ``build_html`` embeds the report and
(optionally) the vendored Three.js, so the output is a single file that opens offline by double-click.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VIEWER_DIR = ROOT / "viewer3d"
SRC = VIEWER_DIR / "viewer.src.html"
VENDOR = VIEWER_DIR / "vendor"

_HEAD = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
         '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
         '<style>:root{padding:env(safe-area-inset-top,0px) 0 env(safe-area-inset-bottom,0px)}'
         'body{margin:0;font:14px system-ui,sans-serif}[hidden]{display:none!important}</style>\n</head>\n<body>\n')
_TAIL = "\n</body>\n</html>\n"


def _json_for_script(obj) -> str:
    """JSON that is safe inside <script type="application/json">: '<' is escaped so '</script>' or '<!--' cannot occur."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def build_html(report: dict | None = None, inline_vendor: bool = True) -> str:
    """Return the full HTML page. ``report=None`` gives the built-in synthetic demo shelf."""
    if not SRC.exists():
        raise FileNotFoundError(f"viewer source not found: {SRC}")
    src = SRC.read_text(encoding="utf-8")
    if report is not None and not (isinstance(report, dict) and "image" in report and ("rows" in report or "facings" in report)):
        raise ValueError("not a shelfcheck.report/1 dictionary (use ShelfReport.to_dict() or the demo_cli JSON output)")
    marker_data = '<script id="shelf-data" type="application/json">null</script>'
    if marker_data not in src or "<!--VENDOR-->" not in src:
        raise ValueError("viewer.src.html is missing its data or vendor marker")
    if report is not None:
        src = src.replace(marker_data, '<script id="shelf-data" type="application/json">' + _json_for_script(report) + "</script>")
    if inline_vendor:
        parts = []
        for f in ("three.min.js", "OrbitControls.js"):
            p = VENDOR / f
            if not p.exists():
                raise FileNotFoundError(f"vendored script missing: {p}")
            parts.append("<script>" + p.read_text(encoding="utf-8").replace("</script", "<\\/script") + "</script>")
        src = src.replace("<!--VENDOR-->", "\n".join(parts))
    else:
        src = src.replace("<!--VENDOR-->", "")
    return _HEAD + src + _TAIL


def export_html(path: str | Path, report: dict | None = None, inline_vendor: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_html(report, inline_vendor), encoding="utf-8")
    return path
