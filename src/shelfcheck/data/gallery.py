"""Grocery Products (GroZi-3.2k) studio gallery: one front-view reference image per product."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import normalize_sku_id


@dataclass(frozen=True)
class GalleryItem:
    sku_id: str
    path: str


def scan_gallery(training_root: str | os.PathLike, skip_regex: list[str] | None = None,
                 extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> list[GalleryItem]:
    """Walk ``Training/`` and return one item per product image, sorted by SKU id.

    The SKU id is the image path relative to ``Training/`` without extension (this is also how GP-180 names products).
    Folders matching ``skip_regex`` (e.g. ``Background*``, ``Originals``) are not products and are ignored.
    """
    root = Path(training_root)
    if not root.is_dir():
        raise FileNotFoundError(f"gallery folder not found: {root}")
    skips = [re.compile(r) for r in (skip_regex or [])]
    items: dict[str, GalleryItem] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root).replace("\\", "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        if rel_dir and any(s.match(rel_dir) for s in skips):
            dirnames[:] = []
            continue
        for fn in filenames:
            if not fn.lower().endswith(extensions):
                continue
            rel = f"{rel_dir}/{fn}" if rel_dir else fn
            if any(s.match(rel) for s in skips):
                continue
            sid = normalize_sku_id(rel)
            items[sid] = GalleryItem(sku_id=sid, path=str(Path(dirpath) / fn))
    return [items[k] for k in sorted(items)]


def split_open_set(sku_ids: list[str], unknown_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Seeded split of the gallery products into (known, unknown). Unknown products are removed from the gallery."""
    ids = sorted(set(sku_ids))
    rng = np.random.default_rng(seed)
    n_unknown = int(round(len(ids) * unknown_fraction))
    unknown_idx = set(rng.choice(len(ids), size=n_unknown, replace=False).tolist()) if n_unknown else set()
    known = [s for i, s in enumerate(ids) if i not in unknown_idx]
    unknown = [s for i, s in enumerate(ids) if i in unknown_idx]
    return known, unknown
