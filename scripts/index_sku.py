#!/usr/bin/env python
"""F6: add a NEW product to (or remove one from) the gallery index - no retraining, seconds not minutes.

    # add: one reference image + the SKU id it should be reported under
    python scripts/index_sku.py --image new_product.jpg --sku-id "Food/Snacks/new_chips"
    # add every image of a folder (SKU id = file name)
    python scripts/index_sku.py --folder new_products/
    # remove
    python scripts/index_sku.py --remove "Food/Snacks/new_chips"
    # list what the index holds
    python scripts/index_sku.py --list | head

Viva workflow ("the examiner removes two products and has you add them back"):
    python scripts/index_sku.py --remove "<id1>" --remove "<id2>"        # shelf now reports them as UNKNOWN
    python scripts/index_sku.py --image <studio1.jpg> --sku-id "<id1>"   # re-index, prints the time taken
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args  # noqa: E402
from shelfcheck.data.common import normalize_sku_id, read_image  # noqa: E402
from shelfcheck.recognition import index_path  # noqa: E402
from shelfcheck.runtime import get_recognizer  # noqa: E402
from shelfcheck.utils import setup_logging  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--recognizer", default=None)
    ap.add_argument("--image", help="reference (studio) image of the new product")
    ap.add_argument("--sku-id", help="id the product is reported under (default: file name without extension)")
    ap.add_argument("--folder", help="add every image in this folder")
    ap.add_argument("--remove", action="append", default=[], help="SKU id to remove (repeatable)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    name = a.recognizer or cfg.recognition.active
    rec = get_recognizer(cfg, name, a.device)
    changed = False
    for sku in a.remove:
        ok = rec.remove_sku(normalize_sku_id(sku))
        print(("removed " if ok else "not in index: ") + sku)
        changed |= ok
    todo = []
    if a.image:
        todo.append((Path(a.image), normalize_sku_id(a.sku_id or Path(a.image).stem)))
    if a.folder:
        todo += [(p, normalize_sku_id(p.stem)) for p in sorted(Path(a.folder).iterdir())
                 if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    for path, sku in todo:
        ms = rec.add_sku(sku, read_image(path))
        print(f"indexed {sku!r} from {path.name} in {ms / 1000:.2f} s  (index now {len(rec.sku_ids())} products)")
        changed = True
    if changed:
        rec.save(index_path(cfg, name))
        print("index saved to", index_path(cfg, name))
    if a.list:
        print("\n".join(sorted(rec.sku_ids())))
    if not (changed or a.list):
        print(f"{name}: {len(rec.sku_ids())} products, {rec.memory_bytes() / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
