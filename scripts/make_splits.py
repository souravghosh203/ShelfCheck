#!/usr/bin/env python
"""Freeze the seeded data splits and write splits/SHA256SUMS.txt (requirement C4).

Run ONCE, right after downloading the data and BEFORE any tuning, then commit the splits/ folder:

    python scripts/make_splits.py
    git add splits && git commit -m "Freeze splits (before tuning)"

Every other script verifies the hashes and refuses to run if a list was edited afterwards.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve  # noqa: E402
from shelfcheck.data.splits import make_splits, verify_splits  # noqa: E402
from shelfcheck.utils import setup_logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--force", action="store_true", help="overwrite splits that already exist (breaks C4 if tuning already started!)")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    d = resolve(cfg, "splits_dir")
    if (d / "SHA256SUMS.txt").exists() and not a.force:
        ok = verify_splits(cfg, raise_on_error=False)
        print(f"splits already frozen in {d} (hashes {'OK' if ok else 'DO NOT MATCH'}); use --force to re-draw them.")
        return
    m = make_splits(cfg)
    print("splits written to", d)
    for k, v in m["counts"].items():
        print(f"  {k:22s} {v:6d}   sha256 {m['sha256'][k][:16]}...")


if __name__ == "__main__":
    main()
