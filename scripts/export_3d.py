#!/usr/bin/env python
"""Build the animated 3D shelf viewer as a standalone HTML file.

    python scripts/export_3d.py                                   # viewer3d/index.html with the built-in demo shelf
    python scripts/export_3d.py --report out/shelf_report.json    # your own audit result, from scripts/demo_cli.py
    python scripts/export_3d.py --report r.json --out out/r_3d.html --no-inline-vendor

The output is one file (Three.js is embedded unless --no-inline-vendor) that opens offline by double-click.
In the browser you can also drop any report JSON onto the page to view it without re-exporting.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.viewer import VIEWER_DIR, export_html  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=None, help="report JSON written by scripts/demo_cli.py (default: demo shelf)")
    ap.add_argument("--out", default=None, help="output HTML (default viewer3d/index.html, or <report>_3d.html)")
    ap.add_argument("--no-inline-vendor", action="store_true", help="load Three.js from the CDN / vendor folder instead of embedding it")
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text()) if a.report else None
    out = Path(a.out) if a.out else (Path(a.report).with_name(Path(a.report).stem + "_3d.html") if a.report else VIEWER_DIR / "index.html")
    p = export_html(out, rep, inline_vendor=not a.no_inline_vendor)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
