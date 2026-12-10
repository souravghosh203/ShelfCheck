#!/usr/bin/env python
"""Check that the downloaded datasets have the layout the code expects, BEFORE freezing splits or training.

    python scripts/inspect_data.py                       # real data under data/
    python scripts/inspect_data.py --config configs/synthetic.yaml

It verifies / reports
  * SKU-110K: annotation files, image counts, unreadable images (the known-bad list is excluded from the splits)
  * Grocery Products: number of gallery images found (the brief says 3,235 studio images) and skipped folders
  * GP-180: 70 annotated shelf images, boxes per image, planogram rows/slots, annotation ids that are missing
    from the gallery (these would be silently counted as 'unmatched', so they must be understood)
  * the planogram direction convention (``planogram.north_is_up``): the dataset planogram is aligned with the
    ground-truth boxes both ways and the convention that reproduces the true layout is reported. If it says
    ``north_is_up: false`` is better, set it in configs/default.yaml and re-run.
Writes results/data_report.json (cite it in the report's dataset section).
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from shelfcheck.config import add_common_args, cfg_from_args, resolve  # noqa: E402
from shelfcheck.data.common import read_image  # noqa: E402
from shelfcheck.data.gallery import scan_gallery  # noqa: E402
from shelfcheck.data.gp180 import load_gt, load_planogram, scan_gp180  # noqa: E402
from shelfcheck.data.sku110k import KNOWN_BAD, load_annotations  # noqa: E402
from shelfcheck.eval import protocol as P  # noqa: E402
from shelfcheck.utils import log, setup_logging, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--decode", type=int, default=20, help="decode this many images per dataset to catch corrupt files")
    a = ap.parse_args()
    setup_logging()
    cfg = cfg_from_args(a)
    rep: dict = {}
    problems: list[str] = []

    # ---------------------------------------------------------------- SKU-110K
    root = resolve(cfg, "sku110k_root")
    sku = {}
    for split in ("train", "val", "test"):
        f = root / "annotations" / f"annotations_{split}.csv"
        if not f.exists():
            problems.append(f"missing {f}")
            continue
        ann = load_annotations(f)
        n_boxes = sum(len(v["boxes"]) for v in ann.values())
        present = sum((root / "images" / n).exists() for n in list(ann)[:200])
        sku[split] = {"images": len(ann), "boxes": int(n_boxes), "boxes_per_image": round(n_boxes / max(1, len(ann)), 1),
                      "images_found_in_first_200": present, "known_bad_excluded": sorted(n for n in ann if n in KNOWN_BAD)}
        if present < min(200, len(ann)):
            problems.append(f"SKU-110K {split}: only {present}/200 sampled images exist under {root / 'images'}")
    rep["sku110k"] = sku
    expected = {"train": 8219, "val": 588, "test": 2936}
    for k, v in sku.items():
        if v["images"] != expected[k]:
            log.warning("SKU-110K %s has %d images, the brief lists %d (the 'fixed' release may differ slightly)", k, v["images"], expected[k])

    # ---------------------------------------------------------------- gallery
    gp_root = resolve(cfg, "gp_root")
    try:
        gal = scan_gallery(gp_root / "Training", cfg.gallery.skip_regex, tuple(cfg.gallery.image_extensions))
        rep["gallery"] = {"images": len(gal), "expected_by_brief": 3235, "example_ids": [g.sku_id for g in gal[:3]],
                          "top_folders": dict(Counter(g.sku_id.split("/")[0] for g in gal).most_common(12))}
        if len(gal) != 3235:
            log.warning("gallery has %d images, the brief says 3,235: check 'gallery.skip_regex' (folders such as Background/ or Originals/)", len(gal))
    except FileNotFoundError as e:
        gal = []
        problems.append(str(e))

    # ---------------------------------------------------------------- GP-180
    try:
        items = scan_gp180(gp_root, resolve(cfg, "gp180_root"))
    except FileNotFoundError as e:
        items = []
        problems.append(str(e))
    if items:
        ids = {g.sku_id for g in gal}
        boxes_n, rows_n, slots_n, missing_ids, missing_img, order_ok = [], [], [], Counter(), [], {True: 0, False: 0}
        for it in items:
            if not it.image_path.exists():
                missing_img.append(it.image_id)
                continue
            skus, boxes = load_gt(it.ann_path)
            boxes_n.append(len(skus))
            for s in skus:
                if s not in ids:
                    missing_ids[s] += 1
            for north in (True, False):
                try:
                    plan = load_planogram(it, north)
                except Exception as e:                                                  # noqa: BLE001
                    problems.append(f"{it.image_id}: planogram unreadable ({e})")
                    break
                if north:
                    rows_n.append(len(plan.rows))
                    slots_n.append(plan.n_slots)
                img_shape = read_image(it.image_path).shape if len(boxes_n) <= 12 else None
                if img_shape is not None:
                    orep, mapping = P.oracle_alignment(cfg, plan, skus, boxes, img_shape[1], img_shape[0])
                    order_ok[north] += len(mapping)
        rep["gp180"] = {"annotated_images": len(items), "images_missing_on_disk": missing_img,
                        "boxes_per_image": {"mean": float(np.mean(boxes_n)), "min": int(np.min(boxes_n)), "max": int(np.max(boxes_n))} if boxes_n else None,
                        "planogram_rows_mean": float(np.mean(rows_n)) if rows_n else None,
                        "planogram_slots_mean": float(np.mean(slots_n)) if slots_n else None,
                        "annotation_ids_not_in_gallery": {"distinct": len(missing_ids), "occurrences": int(sum(missing_ids.values())), "examples": list(missing_ids)[:8]},
                        "slots_verified_by_oracle_alignment_first12": {"north_is_up_true": order_ok[True], "north_is_up_false": order_ok[False]}}
        if len(items) != 70:
            log.warning("GP-180 has %d annotated images, the brief says 70", len(items))
        better = max(order_ok, key=order_ok.get)
        rep["gp180"]["recommended_north_is_up"] = bool(better)
        if bool(better) != bool(cfg.planogram.north_is_up) and order_ok[better] > order_ok[not better]:
            problems.append(f"planogram.north_is_up should probably be {better} ({order_ok[better]} vs {order_ok[not better]} slots verified)")
        if missing_ids:
            log.warning("%d annotation ids are not in the gallery: they will be 'unmatched' crops, excluded from A3/A4 (see README, protocol)", len(missing_ids))

    # ---------------------------------------------------------------- decode check
    bad = []
    for it in items[:a.decode]:
        try:
            read_image(it.image_path)
        except Exception as e:                                                          # noqa: BLE001
            bad.append(f"{it.image_path}: {e}")
    for g in gal[:a.decode]:
        try:
            read_image(g.path)
        except Exception as e:                                                          # noqa: BLE001
            bad.append(f"{g.path}: {e}")
    rep["decode_failures"] = bad
    rep["problems"] = problems
    out = resolve(cfg, "results_dir") / "data_report.json"
    write_json(out, rep)
    print(f"SKU-110K: {', '.join(f'{k} {v['images']}' for k, v in sku.items()) or 'not found'}")
    print(f"Gallery: {rep.get('gallery', {}).get('images', 'not found')} images (brief: 3,235)")
    print(f"GP-180: {rep.get('gp180', {}).get('annotated_images', 'not found')} annotated images (brief: 70)")
    if "gp180" in rep:
        print("planogram direction check (slots verified by oracle alignment, first 12 images):", rep["gp180"]["slots_verified_by_oracle_alignment_first12"],
              "-> north_is_up:", rep["gp180"]["recommended_north_is_up"])
    print("PROBLEMS:" if problems or bad else "No blocking problems found.", *(problems + bad), sep="\n  " if problems or bad else "")
    print("report:", out)
    sys.exit(1 if (problems or bad) else 0)


if __name__ == "__main__":
    main()
