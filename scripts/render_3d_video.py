#!/usr/bin/env python
"""Render the animated 3D shelf audit to an MP4 (for slides, the report's supplementary material, the viva).

    pip install playwright && playwright install chromium        # once
    python scripts/render_3d_video.py                              # demo shelf -> viewer3d/shelfcheck_3d_demo.mp4
    python scripts/render_3d_video.py --report out/shelf_report.json --out out/audit.mp4

The viewer's timeline is a pure function of time, so the frames are rendered deterministically one by one (the
camera slowly orbits the shelf), then encoded with ffmpeg. Software WebGL is used when no GPU exists, so
rendering takes a few minutes.
"""
import argparse
import asyncio
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.viewer import VIEWER_DIR, export_html  # noqa: E402


async def render(html: Path, frames_dir: Path, fps: int, size: tuple[int, int], orbit_deg: float, t_end: float | None, light: bool) -> int:
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        browser = await p.chromium.launch(args=["--use-gl=swiftshader", "--use-angle=swiftshader", "--ignore-gpu-blocklist", "--enable-webgl"])
        page = await browser.new_page(viewport={"width": size[0], "height": size[1]}, color_scheme="light" if light else "dark")
        await page.goto(html.resolve().as_uri())
        await page.wait_for_function("window.__shelf && window.__shelf.state().items > 0", timeout=60000)
        await page.wait_for_timeout(1500)                    # the page schedules an autoplay replay shortly after load: let it fire, then stop it
        await page.evaluate("window.__shelf.play(false)")
        T = float(t_end or await page.evaluate("window.__shelf.T()"))
        n = int(T * fps)
        for i in range(n + 1):
            t = i / fps
            az = math.radians(orbit_deg) * math.sin(2 * math.pi * 0.5 * t / T)         # one gentle left-right sweep
            await page.evaluate(f"window.__shelf.orbit({az}); window.__shelf.setT({t})")
            await page.evaluate("new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            await page.screenshot(path=str(frames_dir / f"f_{i:05d}.jpg"), type="jpeg", quality=90)
            if i % (fps * 5) == 0:
                print(f"  frame {i}/{n}  (t = {t:.1f} s)", flush=True)
        await browser.close()
    return n + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=None, help="report JSON from scripts/demo_cli.py (default: demo shelf)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--orbit-deg", type=float, default=28.0, help="peak camera sweep around the shelf")
    ap.add_argument("--seconds", type=float, default=None, help="render only the first N seconds of the timeline")
    ap.add_argument("--light", action="store_true", help="light theme (default: dark)")
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg is required to encode the video")
    w, h = (int(v) for v in a.size.lower().split("x"))
    out = Path(a.out) if a.out else VIEWER_DIR / "shelfcheck_3d_demo.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    rep = json.loads(Path(a.report).read_text()) if a.report else None
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        page = export_html(tmp / "page.html", rep, inline_vendor=True)
        n = asyncio.run(render(page, tmp, a.fps, (w, h), a.orbit_deg, a.seconds, a.light))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", str(tmp / "f_%05d.jpg"),
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-movflags", "+faststart", str(out)], check=True)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {n} frames at {a.fps} fps)")


if __name__ == "__main__":
    main()
