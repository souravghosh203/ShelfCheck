#!/usr/bin/env python
"""Build (and save) the gallery index of one or more recognisers from the studio images.

    python scripts/build_index.py --recognizer dinov2                  # known 80 % gallery (open-set protocol)
    python scripts/build_index.py --recognizer sift orb handcrafted resnet50 clip
    python scripts/build_index.py --recognizer dinov2 --gallery all    # full gallery, for the closed-set reference
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.recognition import RECOGNIZERS, index_path  # noqa: E402
from shelfcheck.runtime import get_recognizer  # noqa: E402
from shelfcheck.utils import setup_logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--recognizer", nargs="+", default=None, help=f"one or more of {RECOGNIZERS}")
    ap.add_argument("--gallery", choices=["known", "all"], default="known")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    for name in a.recognizer or [cfg.recognition.active]:
        r = get_recognizer(cfg, name, a.device, a.gallery, rebuild=True)
        print(f"{name:16s} {len(r.sku_ids()):5d} products  {r.memory_bytes() / 1e6:8.1f} MB  -> {index_path(cfg, name)}")


if __name__ == "__main__":
    main()
