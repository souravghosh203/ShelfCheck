"""GP-180 (Tonioni & Di Stefano, 2017): instance-level product boxes and reference planograms for Grocery Products
in-store images.

Expected layout (as used by the reference implementation by Laitala, 2021):
  <gp_root>/Testing/store{S}/images/store{S}_{I}.jpg
  <gp180_root>/annotations/s{S}_{I}.csv        rows: <product>.jpg, x1, y1, x2, y2
  <gp180_root>/planograms/s{S}_{I}.json        planogram graph (see shelfcheck.planogram)
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..planogram import Planogram
from .common import normalize_sku_id

_ANN_RE = re.compile(r"^s(\d+)_(\d+)\.csv$")


@dataclass
class GP180Item:
    image_id: str            # e.g. "s1_15"
    image_path: Path
    ann_path: Path
    planogram_path: Path


def scan_gp180(gp_root: str | Path, gp180_root: str | Path) -> list[GP180Item]:
    gp_root, gp180_root = Path(gp_root), Path(gp180_root)
    ann_dir = gp180_root / "annotations"
    if not ann_dir.is_dir():
        raise FileNotFoundError(f"GP-180 annotation folder not found: {ann_dir}")
    items = []
    for p in sorted(ann_dir.iterdir()):
        m = _ANN_RE.match(p.name)
        if not m:
            continue
        s, i = m.groups()
        items.append(GP180Item(
            image_id=f"s{s}_{i}",
            image_path=gp_root / "Testing" / f"store{s}" / "images" / f"{i}.jpg",
            ann_path=p,
            planogram_path=gp180_root / "planograms" / f"s{s}_{i}.json"))
    return items


def load_gt(ann_path: str | Path) -> tuple[list[str], np.ndarray]:
    """Return (product ids, boxes (N, 4) xyxy) of one GP-180 annotation file."""
    skus, boxes = [], []
    with open(ann_path, newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 5:
                continue
            try:
                box = [float(v) for v in row[1:]]
            except ValueError:
                continue                                    # header line
            skus.append(normalize_sku_id(row[0]))
            boxes.append(box)
    return skus, np.asarray(boxes, dtype=np.float32).reshape(-1, 4)


def load_planogram(item: GP180Item, north_is_up: bool = True) -> Planogram:
    return Planogram.load(item.planogram_path, north_is_up=north_is_up)
