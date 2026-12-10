#!/usr/bin/env python
"""F1: fine-tune the class-agnostic product detector on SKU-110K (<= 2 GPU-hours, stops itself at the budget).

    python scripts/train_detector.py                       # uses configs/default.yaml
    python scripts/train_detector.py --set train.epochs=4 --set train.max_gpu_minutes=90

Writes runs/detector/{best.pt,last.pt,train_log.json}. Resumable: re-run the same command after a Colab disconnect.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.detection.train import train  # noqa: E402
from shelfcheck.utils import setup_logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--run-name", default="detector")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--max-iters", type=int, default=None, help="stop after N iterations (debugging)")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    ckpt = train(cfg, a.run_name, resume=not a.no_resume, max_iters=a.max_iters)
    print("best checkpoint:", ckpt)


if __name__ == "__main__":
    main()
