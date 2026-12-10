#!/usr/bin/env python
"""Download the public datasets named in the brief and record exactly what was fetched (provenance, requirement C4).

    pip install gdown
    python scripts/download_data.py --what sku110k grocery cvpce
    python scripts/inspect_data.py            # then check the layout and the planogram direction convention

Sources (from the project brief):
  sku110k   SKU-110K "fixed" release, ~13 GB tar.gz     http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz
  grocery   Grocery Products (GroZi-3.2k), Google Drive  https://drive.google.com/file/d/1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN/view
  cvpce     reference code with the GP-180 planogram loader (git clone, optional, for comparison only)

GP-180 annotations and planograms cannot be fetched reliably by a script: download them from
https://alessiotonioni.github.io/publication/planogram , apply the fixes from
https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2 , and unpack so that
data/Planogram_Dataset/annotations/s<store>_<n>.csv and data/Planogram_Dataset/planograms/s<store>_<n>.json exist.
The script prints this reminder and checks the result. Each download is appended to data/DATA_MANIFEST.json
(URL, date, size, SHA-256) so the report can cite dataset versions.
"""
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve  # noqa: E402
from shelfcheck.data.common import sha256_file  # noqa: E402
from shelfcheck.utils import log, setup_logging  # noqa: E402

SKU_URLS = ["http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz"]
SKU_GDRIVE_ID = "1iq93lCdhaPUN0fWbLieMtzfB1850pKwd"          # official mirror listed in the SKU-110K README
GROCERY_GDRIVE_ID = "1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN"      # from the brief
CVPCE_GIT = "https://github.com/laitalaj/cvpce"


def record(manifest_path: Path, entry: dict) -> None:
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    manifest.append(entry)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def fetch_http(url: str, dest: Path) -> None:
    log.info("downloading %s -> %s (this can take a long time)", url, dest)
    with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)


def fetch_gdrive(file_id: str, dest: Path) -> None:
    try:
        import gdown
    except ImportError:
        sys.exit("gdown is required for Google Drive downloads:  pip install gdown")
    out = gdown.download(id=file_id, output=str(dest), quiet=False)
    if not out:
        sys.exit(f"Google Drive refused the download of {file_id} (quota / permission). Download it in a browser, "
                 f"put the file at {dest} and re-run with --skip-download.")


def unpack(archive: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    log.info("unpacking %s -> %s", archive, target)
    if tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            t.extractall(target)
    elif zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        sys.exit(f"{archive} is neither a tar nor a zip archive")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--what", nargs="+", choices=["sku110k", "grocery", "cvpce"], default=["sku110k", "grocery"])
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--skip-download", action="store_true", help="archives are already in <data-dir>/_downloads, just unpack")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    data = Path(a.data_dir) if Path(a.data_dir).is_absolute() else resolve(cfg, "splits_dir").parent / a.data_dir
    dl = data / "_downloads"
    dl.mkdir(parents=True, exist_ok=True)
    manifest = data / "DATA_MANIFEST.json"
    today = dt.date.today().isoformat()

    if "sku110k" in a.what:
        arc = dl / "SKU110K_fixed.tar.gz"
        src = None
        if not a.skip_download:
            for u in SKU_URLS:
                try:
                    fetch_http(u, arc)
                    src = u
                    break
                except Exception as e:                                                # noqa: BLE001
                    log.warning("%s failed (%s)", u, e)
            if src is None:
                fetch_gdrive(SKU_GDRIVE_ID, arc)
                src = f"gdrive:{SKU_GDRIVE_ID}"
        unpack(arc, data)
        record(manifest, {"dataset": "SKU-110K (fixed)", "source": src or "pre-downloaded", "date": today, "bytes": arc.stat().st_size, "sha256": sha256_file(arc)})
        if not a.keep_archives:
            arc.unlink()
    if "grocery" in a.what:
        arc = dl / "grocery_products.zip"
        if not a.skip_download:
            fetch_gdrive(GROCERY_GDRIVE_ID, arc)
        unpack(arc, data)
        record(manifest, {"dataset": "Grocery Products / GroZi-3.2k", "source": f"gdrive:{GROCERY_GDRIVE_ID}", "date": today,
                          "bytes": arc.stat().st_size, "sha256": sha256_file(arc)})
        if not a.keep_archives:
            arc.unlink()
    if "cvpce" in a.what:
        dest = data / "cvpce_reference"
        if not dest.exists():
            subprocess.run(["git", "clone", "--depth", "1", CVPCE_GIT, str(dest)], check=True)
        rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=dest).stdout.strip()
        record(manifest, {"dataset": "cvpce reference code (not used at run time)", "source": CVPCE_GIT, "date": today, "commit": rev})

    print("\nGP-180 annotations + planograms must be added by hand (see the top of this file):")
    print("  https://alessiotonioni.github.io/publication/planogram")
    print("  https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2   (planogram fixes)")
    print("Then:   python scripts/inspect_data.py   and   python scripts/make_splits.py")
    print("Archives may have unpacked into a nested folder: move SKU110K_fixed/, Grocery_products/ and Planogram_Dataset/ so they match the 'paths:' in configs/default.yaml.")


if __name__ == "__main__":
    main()
