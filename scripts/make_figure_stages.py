#!/usr/bin/env python
"""Compose the four-stage screenshot of the animated 3D audit used as Fig. 1 of the report.

    python scripts/make_figure_stages.py                          # demo shelf -> report/figures/viewer3d_stages.png
    python scripts/make_figure_stages.py --report out/shelf_report.json
Needs:  pip install playwright && playwright install chromium
"""
import argparse
import asyncio
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shelfcheck.viewer import export_html  # noqa: E402

TIMES = [(3.0, "1 Detect"), (8.0, "2 Recognise"), (17.0, "3 Align to planogram"), (22.5, "4 Verdict")]


async def shoot(html: Path, tmp: Path, size=(1180, 760)) -> list[Path]:
    from playwright.async_api import async_playwright
    out = []
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--use-gl=swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": size[0], "height": size[1]}, color_scheme="light")
        await pg.goto(html.resolve().as_uri())
        await pg.wait_for_function("window.__shelf && window.__shelf.state().items > 0", timeout=60000)
        await pg.wait_for_timeout(1500)                      # let the page's autoplay replay start, then stop it
        await pg.evaluate("window.__shelf.play(false)")
        for t, _ in TIMES:
            await pg.evaluate(f"window.__shelf.setT({t})")
            await pg.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            f = tmp / f"s_{t}.png"
            await pg.screenshot(path=str(f), clip={"x": 16, "y": 62, "width": 884, "height": 580})
            out.append(f)
        await b.close()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=None)
    ap.add_argument("--out", default=str(ROOT / "report" / "figures" / "viewer3d_stages.png"))
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text()) if a.report else None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = asyncio.run(shoot(export_html(tmp / "p.html", rep), tmp))
        tiles = []
        for f, (_, label) in zip(files, TIMES):
            im = cv2.resize(cv2.imread(str(f)), (640, 420), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (640, 24), (30, 34, 42), -1)
            cv2.putText(im, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(a.out, grid)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
