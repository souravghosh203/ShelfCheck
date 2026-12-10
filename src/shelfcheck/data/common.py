"""Shared data helpers: SKU-id normalisation, image I/O, list hashing."""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import numpy as np

UNKNOWN = "__unknown__"
_EXT = re.compile(r"\.(jpe?g|png|bmp)$", re.IGNORECASE)


def normalize_sku_id(s: str) -> str:
    """Canonical SKU id: forward slashes, no leading 'Training/' or './', no image extension.

    The Grocery Products gallery, the GP-180 annotation CSVs and the planogram JSONs all refer to a product by
    its relative path inside the Training folder; this makes the three spellings comparable.
    """
    s = str(s).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    if s.lower().startswith("training/"):
        s = s[len("training/"):]
    s = _EXT.sub("", s)
    return s.lstrip("/")


def read_image(path: str | os.PathLike) -> np.ndarray:
    """Read an image as RGB uint8 (H, W, 3). Raises OSError when unreadable."""
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise OSError(f"cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_image(path: str | os.PathLike, rgb: np.ndarray, quality: int = 92) -> None:
    import cv2
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality] if Path(path).suffix.lower() in (".jpg", ".jpeg") else []
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), params)


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_list(path: str | os.PathLike) -> list[str]:
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def write_list(path: str | os.PathLike, items: list[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(items) + "\n")
