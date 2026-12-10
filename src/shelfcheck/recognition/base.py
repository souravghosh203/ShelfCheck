"""Common interface of every SKU recogniser (retrieval against a gallery of one studio image per product)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Match:
    sku_id: str
    score: float                # similarity: larger = more similar (cosine for embeddings, #RANSAC inliers for SIFT/ORB)


class Recognizer:
    name = "base"

    # --- index management ------------------------------------------------------------------------------------
    def build(self, items, progress: bool = False) -> None:            # items: list[GalleryItem]
        raise NotImplementedError

    def add_sku(self, sku_id: str, img_rgb: np.ndarray) -> float:
        """Add one product from its reference image; returns the indexing time in milliseconds (F6, A6)."""
        raise NotImplementedError

    def remove_sku(self, sku_id: str) -> bool:
        raise NotImplementedError

    def sku_ids(self) -> list[str]:
        raise NotImplementedError

    def save(self, directory: str | Path) -> None:
        raise NotImplementedError

    def memory_bytes(self) -> int:
        raise NotImplementedError

    # --- querying ---------------------------------------------------------------------------------------------
    def top_k(self, crops: list[np.ndarray], k: int = 5) -> list[list[Match]]:
        raise NotImplementedError

    def has_sku(self, sku_id: str) -> bool:
        return sku_id in set(self.sku_ids())
